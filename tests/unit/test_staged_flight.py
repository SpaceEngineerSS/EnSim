"""Staged flights: boosters below the vehicle, dropped when spent."""

from __future__ import annotations

import numpy as np
import pytest

from ensim.core.aero import calculate_stack_cp, calculate_total_cp, stack_stability_margin
from ensim.core.constants import G0
from ensim.core.drag import DragBuildup
from ensim.core.flight_6dof import PhysicsViolationError, simulate_flight_6dof
from ensim.core.mission import atmosphere_properties
from ensim.core.rocket import (
    BodyTube,
    Booster,
    EngineMount,
    Fin,
    FinSet,
    create_default_rocket,
    stack_cg,
    stack_mass,
    stack_stations,
)

MAIN = {"thrust_vac": 600.0, "isp_vac": 250.0, "burn_time": 12.0, "exit_area": 0.002}


def make_booster(**changes) -> Booster:
    values = {
        "name": "Booster",
        "body": BodyTube(length=1.2, diameter=0.12, mass=1.8),
        "fins": FinSet(
            fin=Fin(root_chord=0.30, tip_chord=0.12, span=0.20, sweep_angle=35.0), count=4, mass=0.8
        ),
        "engine": EngineMount(
            engine_mass_dry=2.5, fuel_mass=6.0, oxidizer_mass=0.0, tank_length=0.8
        ),
        "thrust_vac": 1500.0,
        "isp_vac": 240.0,
        "exit_area": 0.003,
        "separation_delay": 0.5,
        "ignition_delay": 1.0,
    }
    values.update(changes)
    return Booster(**values)


@pytest.fixture(scope="module")
def staged():
    rocket = create_default_rocket()
    booster = make_booster()
    flight = simulate_flight_6dof(
        rocket,
        boosters=[booster],
        max_time=500.0,
        chute_diameter=1.2,
        deploy_at_apogee=False,
        **MAIN,
    )
    return rocket, booster, flight


def test_stack_geometry_and_mass():
    rocket = create_default_rocket()
    lower, upper = make_booster(name="First"), make_booster(name="Second")
    upper.body = BodyTube(length=0.7, diameter=0.12, mass=1.0)
    upper.engine = EngineMount(
        engine_mass_dry=1.0, fuel_mass=2.0, oxidizer_mass=0.0, tank_length=0.4
    )
    stations = stack_stations(rocket, [lower, upper])
    # Firing order: the first booster is at the bottom, below the second
    assert stations == pytest.approx([rocket.total_length + 0.7, rocket.total_length])
    mass, moment, tank, length = stack_mass(rocket, [lower, upper])
    assert mass == pytest.approx(rocket.wet_mass + upper.wet_mass + lower.dry_mass)
    assert length == pytest.approx(rocket.total_length + 0.7 + 1.2)
    assert tank == pytest.approx(length - 0.4)
    # Centre of gravity moves aft when the bottom tanks are full
    assert stack_cg(rocket, [lower, upper], full=True) > moment / mass
    assert stack_cg(rocket, []) == pytest.approx(rocket.get_cg_at_time(0.0))


def test_stack_aerodynamics_add_the_booster_fins():
    rocket = create_default_rocket()
    booster = make_booster()
    cp_alone, cn_alone, alone = calculate_total_cp(rocket)
    cp, cn, parts = calculate_stack_cp(rocket, [booster])
    assert cn > cn_alone and cp > cp_alone
    # The sets are lumped at their centroid; the spread is what lumping loses
    first = (alone["cn_fins"], alone["cp_fins"])
    second_cn = parts["cn_fins"] - first[0]
    second_cp = (parts["cn_fins"] * parts["cp_fins"] - first[0] * first[1]) / second_cn
    exact = first[0] * first[1] ** 2 + second_cn * second_cp**2
    lumped = parts["cn_fins"] * parts["cp_fins"] ** 2
    assert parts["fin_spread"] == pytest.approx(exact - lumped, rel=1e-9)
    assert parts["fin_spread"] > 0.0
    # Without fins the booster only moves the centre of gravity aft
    finless = make_booster(fins=FinSet(count=0, mass=0.0))
    assert calculate_stack_cp(rocket, [finless])[0] == pytest.approx(cp_alone)
    assert stack_stability_margin(rocket, [finless]) < stack_stability_margin(rocket, [booster])
    assert calculate_stack_cp(rocket)[2]["fin_spread"] == 0.0


def test_stack_drag_has_more_friction_and_fin_drag():
    rocket = create_default_rocket()
    alone = DragBuildup.from_rocket(rocket)
    stack = DragBuildup.from_rocket(rocket, [make_booster()])
    assert stack.length == pytest.approx(alone.length + 1.2)
    assert stack.friction_area_ratio > alone.friction_area_ratio
    assert np.all(stack.fins >= alone.fins) and stack.fins[10] > alone.fins[10]
    assert np.array_equal(stack.nose, alone.nose)
    assert stack.coefficient(0.5) > alone.coefficient(0.5)


def test_events_follow_the_schedule(staged):
    _, booster, flight = staged
    burn = booster.engine.propellant_mass / (booster.thrust_vac / (booster.isp_vac * G0))
    names = [event.name for event in flight.stage_events]
    assert names == ["Booster burnout", "Booster separation", "Main engine ignition"]
    times = [event.time for event in flight.stage_events]
    assert times == pytest.approx([burn, burn + 0.5, burn + 1.5], abs=1e-9)
    assert flight.burnout_time == pytest.approx(burn + 1.5 + 12.0, abs=1e-6)
    assert all(event.altitude > 0.0 and event.speed > 0.0 for event in flight.stage_events)
    assert flight.success and flight.apogee_reached and flight.ground_impact
    assert flight.parachute_deploy_time > flight.burnout_time


def test_mass_history_drops_the_booster(staged):
    rocket, booster, flight = staged
    assert flight.mass[0] == pytest.approx(rocket.wet_mass + booster.wet_mass)
    separation = flight.stage_events[1].time
    before = flight.mass[np.searchsorted(flight.time, separation) - 2]
    after = flight.mass[np.searchsorted(flight.time, separation) + 2]
    assert before == pytest.approx(rocket.wet_mass + booster.dry_mass, abs=1e-6)
    assert after == pytest.approx(rocket.wet_mass, abs=1e-6)
    burned = 12.0 * 600.0 / (250.0 * G0)
    assert flight.mass[-1] == pytest.approx(rocket.wet_mass - burned, abs=1e-6)
    # Thrust is zero in the coast between the stages
    coast = (flight.time > separation - 0.4) & (flight.time < separation + 0.9)
    assert np.all(flight.thrust[coast] == 0.0)


def test_staging_beats_the_vehicle_alone(staged):
    rocket, _, flight = staged
    alone = simulate_flight_6dof(
        rocket, max_time=500.0, chute_diameter=1.2, deploy_at_apogee=False, **MAIN
    )
    assert flight.apogee_altitude > 2.0 * alone.apogee_altitude
    assert flight.max_mach > alone.max_mach


def test_speed_matches_the_rocket_equation_without_drag():
    """Vertical, no drag, vacuum thrust: delta-v of both stages minus gravity loss."""
    rocket = create_default_rocket()
    rocket.axial_drag_coefficient = 0.0
    booster = make_booster(stack_drag_coefficient=0.0, exit_area=0.0)
    flight = simulate_flight_6dof(
        rocket,
        boosters=[booster],
        thrust_vac=600.0,
        isp_vac=250.0,
        burn_time=12.0,
        exit_area=0.0,
        launch_angle_deg=90.0,
        rail_length=0.0,
        max_time=30.0,
    )
    total = rocket.wet_mass + booster.wet_mass
    first = 240.0 * G0 * np.log(total / (total - booster.engine.propellant_mass))
    burned = 12.0 * 600.0 / (250.0 * G0)
    second = 250.0 * G0 * np.log(rocket.wet_mass / (rocket.wet_mass - burned))
    # Gravity falls by 0.2 % over the climb; take it at the mean height
    index = np.searchsorted(flight.time, flight.burnout_time)
    height = 0.5 * flight.position_z[index]
    gravity = G0 * (6_371_000.0 / (6_371_000.0 + height)) ** 2
    expected = first + second - gravity * flight.burnout_time
    assert flight.burnout_velocity == pytest.approx(expected, rel=2e-4)


def test_spent_booster_falls_to_the_ground(staged):
    rocket, booster, flight = staged
    (spent,) = flight.spent_stages
    assert spent.name == "Booster" and spent.ground_impact
    assert spent.separation_time == pytest.approx(flight.stage_events[1].time)
    assert spent.mass == pytest.approx(booster.dry_mass, abs=1e-6)
    assert spent.drag_area == pytest.approx(booster.tumbling_drag_area)
    # It keeps climbing after separation, but stays far below the vehicle
    assert flight.stage_events[1].altitude < spent.apogee_altitude < 0.5 * flight.apogee_altitude
    assert spent.position_z[0] == pytest.approx(flight.stage_events[1].altitude, rel=1e-6)
    assert spent.position_z[-1] == 0.0 and np.all(np.diff(spent.time) > 0.0)
    # Terminal speed of the point mass at the ground
    density = atmosphere_properties(0.0)[2]
    terminal = np.sqrt(2.0 * spent.mass * G0 / (density * spent.drag_area))
    assert spent.impact_speed == pytest.approx(terminal, rel=0.02)


def test_descent_drag_area_slows_the_booster():
    rocket = create_default_rocket()
    slow = make_booster(descent_drag_area=2.0)
    flight = simulate_flight_6dof(rocket, boosters=[slow], max_time=600.0, **MAIN)
    (spent,) = flight.spent_stages
    density = atmosphere_properties(0.0)[2]
    assert spent.impact_speed == pytest.approx(
        np.sqrt(2.0 * spent.mass * G0 / (density * 2.0)), rel=0.01
    )


def test_residual_propellant_leaves_with_the_booster():
    rocket = create_default_rocket()
    booster = make_booster(burn_time=5.0)
    flight = simulate_flight_6dof(rocket, boosters=[booster], max_time=40.0, **MAIN)
    left = booster.engine.propellant_mass - 5.0 * booster.mass_flow_rate
    assert left > 1.0
    assert flight.stage_events[0].time == pytest.approx(5.0)
    assert flight.spent_stages[0].mass == pytest.approx(booster.dry_mass + left, rel=1e-9)


def test_three_stages_fire_in_order():
    rocket = create_default_rocket()
    first = make_booster(name="First", thrust_vac=2500.0)
    second = make_booster(name="Second", fins=FinSet(count=0, mass=0.0))
    second.engine = EngineMount(
        engine_mass_dry=1.5, fuel_mass=3.0, oxidizer_mass=0.0, tank_length=0.5
    )
    second.body = BodyTube(length=0.8, diameter=0.12, mass=1.0)
    flight = simulate_flight_6dof(rocket, boosters=[first, second], max_time=60.0, **MAIN)
    names = [event.name for event in flight.stage_events]
    assert names == [
        "First burnout",
        "First separation",
        "Second ignition",
        "Second burnout",
        "Second separation",
        "Main engine ignition",
    ]
    assert [stage.name for stage in flight.spent_stages] == ["First", "Second"]
    assert flight.mass[0] == pytest.approx(rocket.wet_mass + first.wet_mass + second.wet_mass)
    assert np.all(np.diff([event.time for event in flight.stage_events]) >= 0.0)


def test_fixed_and_adaptive_steps_agree(staged):
    rocket, booster, flight = staged
    adaptive = simulate_flight_6dof(
        rocket,
        boosters=[booster],
        max_time=500.0,
        chute_diameter=1.2,
        deploy_at_apogee=False,
        use_adaptive=True,
        **MAIN,
    )
    assert adaptive.apogee_altitude == pytest.approx(flight.apogee_altitude, rel=1e-4)
    assert adaptive.spent_stages[0].landing_y == pytest.approx(
        flight.spent_stages[0].landing_y, rel=1e-4
    )
    assert [e.time for e in adaptive.stage_events] == pytest.approx(
        [e.time for e in flight.stage_events], abs=1e-9
    )


def test_round_earth_flight_stages_too():
    rocket = create_default_rocket()
    flight = simulate_flight_6dof(
        rocket,
        boosters=[make_booster()],
        max_time=300.0,
        use_wgs84=True,
        launch_latitude_deg=39.0,
        launch_longitude_deg=33.0,
        **MAIN,
    )
    flat = simulate_flight_6dof(rocket, boosters=[make_booster()], max_time=300.0, **MAIN)
    assert flight.apogee_altitude == pytest.approx(flat.apogee_altitude, rel=0.01)
    assert flight.spent_stages[0].ground_impact
    assert flight.spent_stages[0].landing_y == pytest.approx(
        flat.spent_stages[0].landing_y, rel=0.05
    )


def test_a_vehicle_that_stays_on_the_pad_does_not_stage():
    rocket = create_default_rocket()
    weak = make_booster(thrust_vac=50.0, burn_time=5.0)
    flight = simulate_flight_6dof(rocket, boosters=[weak], max_time=40.0, **MAIN)
    assert not flight.success and "did not lift off" in flight.abort_reason
    assert flight.spent_stages == []
    assert [event.name for event in flight.stage_events] == ["Booster burnout"]
    assert flight.position_z.max() == 0.0


def test_apogee_is_the_highest_point_whenever_the_stages_fire():
    rocket = create_default_rocket()
    for delay in (0.0, 16.0, 20.0):
        late = make_booster(burn_time=5.0, ignition_delay=delay)
        flight = simulate_flight_6dof(rocket, boosters=[late], max_time=120.0, **MAIN)
        assert flight.stage_events[-1].name == "Main engine ignition"
        assert flight.apogee_altitude == pytest.approx(flight.position_z.max(), rel=1e-4)


def test_parachute_waits_for_the_last_stage():
    """The vehicle turns over in a long coast before its engine lights."""
    rocket = create_default_rocket()
    late = make_booster(burn_time=5.0, ignition_delay=20.0)
    flight = simulate_flight_6dof(
        rocket, boosters=[late], max_time=120.0, chute_diameter=1.0, **MAIN
    )
    ignition = flight.stage_events[-1]
    assert flight.apogee_time < ignition.time
    assert flight.parachute_deploy_time == pytest.approx(ignition.time, abs=0.02)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"body": BodyTube(length=1.2, diameter=0.2, mass=1.8)}, "diameter"),
        ({"thrust_vac": 0.0}, "thrust"),
        ({"isp_vac": float("nan")}, "thrust"),
        ({"burn_time": 0.0}, "burn time"),
        ({"separation_delay": -1.0}, "delays"),
        ({"descent_drag_area": 0.0}, "descent drag area"),
        (
            {"engine": EngineMount(engine_mass_dry=1.0, fuel_mass=0.0, oxidizer_mass=0.0)},
            "propellant",
        ),
        (
            {
                "engine": EngineMount(
                    engine_mass_dry=1.0, fuel_mass=5.0, oxidizer_mass=0.0, tank_length=3.0
                )
            },
            "tank",
        ),
    ],
)
def test_invalid_boosters_are_refused(changes, message):
    rocket = create_default_rocket()
    with pytest.raises(PhysicsViolationError, match=message):
        simulate_flight_6dof(rocket, boosters=[make_booster(**changes)], max_time=5.0, **MAIN)


def test_single_stage_results_carry_no_staging():
    flight = simulate_flight_6dof(create_default_rocket(), max_time=5.0, **MAIN)
    assert flight.stage_events == [] and flight.spent_stages == []
