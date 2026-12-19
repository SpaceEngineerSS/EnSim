"""Behavioural checks of the full-state 6-DOF flight model."""

import copy

import numpy as np
import pytest

from ensim.core.flight_6dof import (
    SimulationCancelled,
    calculate_aerodynamic_moment,
    derivatives_6dof,
    simulate_flight_6dof,
)
from ensim.core.math_utils import q_conjugate, q_derivative, q_normalize, q_rotate_vector
from ensim.core.rocket import create_default_rocket


def _flight(**overrides):
    kwargs = {
        "thrust_vac": 1500.0,
        "isp_vac": 220.0,
        "burn_time": 3.0,
        "max_time": 60.0,
        "launch_angle_deg": 90.0,
        "rail_length": 2.0,
    }
    kwargs.update(overrides)
    return simulate_flight_6dof(create_default_rocket(), **kwargs)


def test_restoring_moment_turns_nose_into_relative_wind():
    """CP aft of CG must reduce the crossflow, not amplify it."""
    velocity = np.array([50.0, 0.0, 5.0])
    normal_force = np.array([0.0, 0.0, -velocity[2] / np.linalg.norm(velocity)])
    moment = calculate_aerodynamic_moment(
        cp_position=1.0, cg_position=0.5, force_aero_body=normal_force
    )

    q = np.array([1.0, 0.0, 0.0, 0.0])
    q_next = q_normalize(q + 0.01 * q_derivative(q, moment))
    velocity_body = q_rotate_vector(q_conjugate(q_next), velocity)
    assert abs(velocity_body[2]) < abs(velocity[2])


def test_stable_rocket_weathercocks_upwind():
    """With wind from the north, a stable rocket tilts north and lands upwind of a ballistic body."""
    result = _flight(wind_speed=6.0, wind_direction_deg=0.0, max_time=25.0)
    assert result.stability_margin[0] > 1.0
    burnout = np.searchsorted(result.time, result.burnout_time)
    assert result.position_y[burnout] > 0.0
    # Weathercocking has damped the rail-exit angle of attack by burnout
    assert abs(result.angle_of_attack[burnout]) < 10.0


def test_max_acceleration_is_sensed_specific_force():
    result = _flight()
    burning = (result.thrust > 0.0) & (result.time > result.liftoff_time)
    expected = np.max(
        np.sqrt((result.thrust[burning] - result.drag[burning]) ** 2)
        / result.mass[burning]
        / 9.80665
    )
    assert result.max_acceleration == pytest.approx(expected, rel=0.02)
    # Weight is not part of the sensed acceleration in flight
    assert result.max_acceleration < np.max(result.thrust / result.mass / 9.80665) + 1e-9


def test_rocket_is_not_modified():
    rocket = create_default_rocket()
    snapshot = copy.deepcopy(rocket)
    simulate_flight_6dof(rocket, thrust_vac=1500.0, isp_vac=220.0, burn_time=3.0, max_time=5.0)
    assert rocket == snapshot


def test_cancel_callback_stops_run():
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 10

    with pytest.raises(SimulationCancelled):
        _flight(cancel=cancel)


def test_landing_point_reported_only_after_ground_impact():
    landed = _flight(max_time=120.0)
    assert landed.ground_impact
    assert landed.landing_x is not None and landed.landing_y is not None
    assert landed.position_z[-1] == pytest.approx(0.0, abs=1e-9)

    airborne = _flight(max_time=5.0)
    assert not airborne.ground_impact
    assert airborne.landing_x is None


def test_parachute_slows_descent():
    ballistic = _flight(max_time=200.0)
    chute = _flight(max_time=200.0, chute_diameter=1.0)
    assert chute.parachute_deploy_time == pytest.approx(chute.apogee_time, abs=0.05)
    assert abs(chute.velocity_z[-1]) < 0.5 * abs(ballistic.velocity_z[-1])
    assert chute.flight_time > ballistic.flight_time


def test_delayed_deployment_waits_for_altitude():
    result = _flight(
        max_time=200.0, chute_diameter=1.0, deploy_at_apogee=False, main_deploy_altitude_m=100.0
    )
    index = np.searchsorted(result.time, result.parachute_deploy_time)
    assert result.position_z[index] <= 101.0


def test_adaptive_run_records_requested_output_grid():
    result = _flight(use_adaptive=True, max_time=10.0, output_dt=0.05)
    spacing = np.diff(result.time)
    assert np.allclose(spacing, 0.05, atol=1e-9)
    assert result.forced_min_steps == 0


def test_derivative_has_full_state_length_for_zero_mass():
    state = np.zeros(14)
    state[6] = 1.0
    zero = np.zeros(3)
    deriv = derivatives_6dof(state, 0.0, np.ones(3), zero, zero, zero, zero, 0.0)
    assert deriv.shape == (14,)
    assert np.all(deriv == 0.0)


def test_fin_misalignment_produces_trim_moment_not_initial_tilt():
    aligned = _flight(max_time=4.0)
    canted = _flight(max_time=4.0, fin_misalignment_deg=1.0)
    assert aligned.quaternion_w[0] == pytest.approx(canted.quaternion_w[0])
    lateral = np.hypot(canted.position_x[-1], canted.position_y[-1])
    assert lateral > np.hypot(aligned.position_x[-1], aligned.position_y[-1]) + 0.01


def test_dual_deploy_opens_drogue_at_apogee_and_main_low():
    result = _flight(
        max_time=300.0,
        drogue_diameter=0.4,
        chute_diameter=1.2,
        deploy_at_apogee=False,
        main_deploy_altitude_m=80.0,
    )
    assert result.drogue_deploy_time == pytest.approx(result.apogee_time, abs=0.05)
    assert result.parachute_deploy_time > result.drogue_deploy_time
    index = np.searchsorted(result.time, result.parachute_deploy_time)
    assert result.position_z[index] <= 81.0
    # Under the drogue alone the descent is faster than under both canopies
    drogue_phase = (result.time > result.drogue_deploy_time + 3.0) & (
        result.time < result.parachute_deploy_time
    )
    assert abs(result.velocity_z[drogue_phase][-1]) > abs(result.velocity_z[-1])


def test_canopy_fill_time_limits_opening_load():
    common = {"max_time": 200.0, "chute_diameter": 1.5, "deploy_at_apogee": False}
    instant = _flight(**common, main_deploy_altitude_m=150.0, parachute_fill_time=0.0)
    gradual = _flight(**common, main_deploy_altitude_m=150.0, parachute_fill_time=1.5)
    assert gradual.max_acceleration < instant.max_acceleration


def test_site_altitude_thins_the_air_in_the_flat_earth_model():
    # 3000 m pad: about 26 % less density, so less drag and a higher apogee
    sea = _flight(max_time=120.0)
    high = _flight(max_time=120.0, launch_altitude_m=3000.0)
    assert high.apogee_altitude > 1.02 * sea.apogee_altitude
    # One second in, the speeds are nearly equal, so q follows the density ratio
    assert high.dynamic_pressure[100] < 0.85 * sea.dynamic_pressure[100]
    assert high.launch_altitude_m == 3000.0
    assert high.position_z[0] == pytest.approx(0.0)  # heights stay relative to the pad


def test_back_pressure_loss_uses_the_local_pressure_at_the_pad():
    from ensim.core.mission import atmosphere_properties

    area = 2e-3
    for altitude in (0.0, 2000.0):
        flight = _flight(exit_area=area, launch_altitude_m=altitude, max_time=1.0)
        expected = 1500.0 - atmosphere_properties(altitude)[1] * area
        assert flight.thrust[1] == pytest.approx(expected, rel=2e-3)


def test_invalid_site_altitude_is_rejected():
    with pytest.raises(Exception, match="Launch altitude"):
        _flight(launch_altitude_m=float("nan"))


@pytest.mark.parametrize(
    "name", ["thrust_vac", "isp_vac", "burn_time", "wind_speed", "launch_angle_deg", "exit_area"]
)
def test_non_finite_inputs_are_rejected_by_name(name):
    from ensim.core.flight_6dof import PhysicsViolationError

    arguments = {"thrust_vac": 2000.0, "isp_vac": 250.0, "burn_time": 3.0, name: float("nan")}
    with pytest.raises(PhysicsViolationError, match=name):
        simulate_flight_6dof(create_default_rocket(), **arguments, max_time=5.0)


@pytest.mark.parametrize("latitude", [90.0, -90.0])
def test_a_launch_from_the_pole_flies_like_one_next_to_it(latitude):
    def apogee(lat: float) -> float:
        flight = simulate_flight_6dof(
            create_default_rocket(),
            thrust_vac=2000.0,
            isp_vac=250.0,
            burn_time=3.0,
            launch_angle_deg=88.0,
            use_wgs84=True,
            launch_latitude_deg=lat,
            max_time=60.0,
        )
        assert flight.apogee_reached
        return flight.apogee_altitude

    at_pole = apogee(latitude)
    assert at_pole > 500.0
    assert at_pole == pytest.approx(apogee(latitude * 89.99 / 90.0), rel=1e-4)


def _kernel_pitch_acceleration(burning: bool, damping: bool, rate: float = 0.3):
    """Pitch acceleration of the default rocket flying straight at 150 m/s, 1 km up."""
    from ensim.core.aero import calculate_total_cp
    from ensim.core.flight_6dof import (
        _P_DAMPING,
        _P_POWERED,
        _flight_evaluate,
        _pack_parameters,
        calculate_inertia_principal,
    )
    from ensim.core.mission import atmosphere_properties

    rocket = create_default_rocket()
    mdot = 0.4
    p = _pack_parameters(
        rocket,
        thrust_vac=1500.0,
        throttle=1.0,
        exit_area=0.0,
        burn_time=10.0,
        mdot=mdot,
        cd_factor=1.0,
        wind_speed=0.0,
        wind_direction_deg=0.0,
        wind_profile_top_m=1000.0,
        use_wgs84=False,
        launch_altitude_m=0.0,
        fin_misalignment_deg=0.0,
        nozzle_exit_pressure=None,
        pitch_damping=damping,
    )
    assert p[_P_DAMPING] == (1.0 if damping else 0.0)
    speed, propellant = 150.0, 2.0
    y = np.zeros(14)
    y[2] = 1000.0
    y[3] = speed  # along the body axis: no angle of attack, no restoring moment
    y[6] = 1.0
    y[11] = rate
    y[13] = propellant
    p[_P_POWERED] = 1.0 if burning else 0.0
    deriv, _ = _flight_evaluate(1.0, y, p, np.zeros(3), np.eye(3))

    # The same coefficient written out from the Barrowman components
    cp_total, cn_total, parts = calculate_total_cp(rocket)
    mass = rocket.dry_mass + propellant
    cg = (
        rocket.dry_mass * rocket.get_cg_from_propellant(0.0) + propellant * rocket.engine.position
    ) / mass
    cn_fins, cp_fins = parts["cn_fins"], parts["cp_fins"]
    cn_body = cn_total - cn_fins
    cp_body = (cn_total * cp_total - cn_fins * cp_fins) / cn_body
    density = atmosphere_properties(1000.0)[2]
    aerodynamic = (
        0.5
        * density
        * speed
        * rocket.reference_area
        * (cn_body * (cp_body - cg) ** 2 + cn_fins * (cp_fins - cg) ** 2)
    )
    jet = mdot * (rocket.total_length - cg) ** 2 if burning else 0.0
    inertia = calculate_inertia_principal(
        mass, rocket.total_length, 0.5 * rocket.reference_diameter
    )
    return deriv[11], -(aerodynamic + jet) * rate / inertia[1], aerodynamic, jet


@pytest.mark.parametrize("burning", [False, True])
def test_pitch_damping_is_the_barrowman_sum_plus_jet_damping(burning):
    actual, expected, aerodynamic, jet = _kernel_pitch_acceleration(burning, damping=True)
    assert actual == pytest.approx(expected, rel=1e-9)
    assert actual < 0.0 and aerodynamic > 0.0
    assert (jet > 0.0) == burning
    # Without the switch a pure pitch rate at zero angle of attack is left alone
    assert _kernel_pitch_acceleration(burning, damping=False)[0] == pytest.approx(0.0, abs=1e-12)


def test_damping_leaves_a_vertical_flight_alone_and_calms_a_windy_one():
    def fly(damping: bool, **options):
        return simulate_flight_6dof(
            create_default_rocket(),
            thrust_vac=1500.0,
            isp_vac=250.0,
            burn_time=4.0,
            pitch_damping=damping,
            max_time=40.0,
            **options,
        )

    # No rotation, nothing to damp
    still = [fly(d, launch_angle_deg=90.0).apogee_altitude for d in (False, True)]
    assert still[1] == pytest.approx(still[0], rel=1e-9)

    windy = [
        fly(d, launch_angle_deg=88.0, wind_speed=6.0, wind_direction_deg=90.0)
        for d in (False, True)
    ]

    def swing(flight) -> float:
        """Mean absolute pitch and yaw rate during the first seconds off the rail."""
        window = (flight.time > 0.5) & (flight.time < 4.0)
        rates = np.hypot(flight.omega_y[window], flight.omega_z[window])
        return float(np.mean(rates))

    assert swing(windy[1]) < 0.9 * swing(windy[0])


def test_fixed_steps_deliver_the_whole_impulse_up_to_burnout():
    """The last powered step used to lose a sixth of its impulse.

    The burn ends inside a step of the coarse run, far from a multiple of dt.
    """

    def fly(dt: float):
        return simulate_flight_6dof(
            create_default_rocket(),
            thrust_vac=1500.0,
            isp_vac=220.0,
            burn_time=2.013,
            launch_angle_deg=90.0,
            dt=dt,
            output_dt=0.02,
            max_time=4.0,
        )

    coarse, fine = fly(0.02), fly(0.0005)
    assert coarse.burnout_time == pytest.approx(2.013, abs=1e-9)
    # All the propellant the burn should use is gone, and no more
    burned = 1500.0 / (220.0 * 9.80665) * 2.013
    assert coarse.mass[0] - coarse.mass[-1] == pytest.approx(burned, rel=1e-9)
    # 0.5 m/s before the fix; what remains is ordinary truncation error
    assert np.max(np.abs(coarse.velocity_z - fine.velocity_z)) < 0.02


def test_the_engine_stops_when_the_tanks_run_dry():
    rocket = create_default_rocket()
    flow = 1500.0 / (220.0 * 9.80665)
    dry_at = rocket.initial_propellant_mass / flow
    flight = simulate_flight_6dof(
        rocket, thrust_vac=1500.0, isp_vac=220.0, burn_time=2.0 * dry_at, max_time=dry_at + 2.0
    )
    assert flight.burnout_time == pytest.approx(dry_at, abs=1e-9)
    assert flight.mass[-1] == pytest.approx(rocket.dry_mass, rel=1e-9)
    after = flight.time > dry_at + 0.02
    assert np.all(flight.thrust[after] == 0.0)
