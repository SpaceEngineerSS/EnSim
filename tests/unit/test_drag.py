"""Drag build-up from the geometry: components, limits and its use in flight."""

import numpy as np
import pytest

from ensim.core.drag import (
    MACH_GRID,
    DragBuildup,
    air_viscosity,
    base_cd,
    buildup_drag_coefficient,
    drag_curve,
    nose_pressure_cd,
    nose_wetted_area,
    rounded_edge_cd,
    skin_friction_coefficient,
    stagnation_cd,
)
from ensim.core.flight_6dof import PhysicsViolationError, simulate_flight_6dof
from ensim.core.mission import atmosphere_properties
from ensim.core.rocket import NoseShape, create_default_rocket


def _geometry_rocket():
    rocket = create_default_rocket()
    rocket.drag_model = "geometry"
    return rocket


def test_elementary_curves_match_their_formulae_and_join():
    assert base_cd(0.0) == pytest.approx(0.12)
    assert base_cd(1.0) == pytest.approx(0.25)
    assert base_cd(2.5) == pytest.approx(0.1)
    assert stagnation_cd(0.0) == pytest.approx(0.85)
    # Both branches meet at Mach 1 to within the fit: 1.275 and 1.281 times 0.85
    assert stagnation_cd(0.999999) == pytest.approx(stagnation_cd(1.0), rel=6e-3)
    assert rounded_edge_cd(0.0) == pytest.approx(0.0)
    assert rounded_edge_cd(0.9 - 1e-9) == pytest.approx(rounded_edge_cd(0.9), abs=2e-3)
    assert rounded_edge_cd(1.0 - 1e-9) == pytest.approx(rounded_edge_cd(1.0), abs=1e-6)
    assert rounded_edge_cd(1.0) == pytest.approx(1.214 - 0.502 + 0.1095)


def test_skin_friction_limits():
    # Smooth turbulent wall, eq. (3.78)
    assert skin_friction_coefficient(1e7, 0.0, 0.0) == pytest.approx(
        1.0 / (1.5 * np.log(1e7) - 5.6) ** 2
    )
    # Held below a Reynolds number of 1e4
    assert skin_friction_coefficient(10.0, 0.0, 0.0) == pytest.approx(1.48e-2, rel=2e-3)
    # Roughness takes over at high Reynolds number and then no longer depends on it
    rough = skin_friction_coefficient(1e9, 0.0, 1e-4)
    assert rough == pytest.approx(0.032 * 1e-4**0.2)
    assert skin_friction_coefficient(1e10, 0.0, 1e-4) == rough
    # Continuous where roughness takes over, and across the Mach blend
    reynolds = np.geomspace(1e4, 1e9, 400)
    values = [skin_friction_coefficient(r, 0.3, 2e-5) for r in reynolds]
    assert np.max(np.abs(np.diff(values)) / values[1:]) < 0.03
    mach = np.linspace(0.0, 3.0, 601)
    values = [skin_friction_coefficient(3e7, m, 2e-5) for m in mach]
    assert np.max(np.abs(np.diff(values)) / values[1:]) < 0.01
    # Compressibility lowers it
    assert skin_friction_coefficient(3e7, 0.8, 0.0) == pytest.approx(
        skin_friction_coefficient(3e7, 0.0, 0.0) * (1.0 - 0.1 * 0.64)
    )
    assert skin_friction_coefficient(3e7, 2.0, 0.0) == pytest.approx(
        skin_friction_coefficient(3e7, 0.0, 0.0) / (1.0 + 0.15 * 4.0) ** 0.58
    )


def test_cone_follows_the_supersonic_formula_and_the_sonic_value():
    fineness = 3.0
    sin_e = 1.0 / np.sqrt(1.0 + 4.0 * fineness**2)
    for mach in (1.3, 2.0, 4.0):
        expected = 2.1 * sin_e**2 + 0.5 * sin_e / np.sqrt(mach**2 - 1.0)
        assert nose_pressure_cd(NoseShape.CONICAL, fineness, mach)[0] == pytest.approx(
            expected, rel=1e-3
        )
    assert nose_pressure_cd(NoseShape.CONICAL, fineness, 1.0)[0] == pytest.approx(sin_e)
    # Low speed: the cone meets the body at its half-angle, the ogive smoothly
    assert nose_pressure_cd(NoseShape.CONICAL, fineness, 0.0)[0] == pytest.approx(0.8 * sin_e**2)
    assert nose_pressure_cd(NoseShape.OGIVE, fineness, 0.0)[0] == 0.0
    assert nose_pressure_cd(NoseShape.OGIVE, fineness, 2.0)[0] == pytest.approx(
        nose_pressure_cd(NoseShape.CONICAL, fineness, 2.0)[0]
    )


@pytest.mark.parametrize(
    ("shape", "mach", "value"),
    [
        (NoseShape.HAACK, 1.2, 0.081),
        (NoseShape.HAACK, 2.0, 0.091),
        (NoseShape.PARABOLIC, 1.2, 0.119),
        (NoseShape.ELLIPTICAL, 1.6, 0.152),
    ],
)
def test_measured_noses_reproduce_the_data_at_fineness_three(shape, mach, value):
    assert nose_pressure_cd(shape, 3.0, mach)[0] == pytest.approx(value, rel=1e-6)


@pytest.mark.parametrize("shape", list(NoseShape))
def test_nose_drag_is_finite_and_blunter_is_worse(shape):
    curve = nose_pressure_cd(shape, 3.0, MACH_GRID)
    assert np.all(np.isfinite(curve)) and np.all(curve >= 0.0)
    # No jumps: the largest step on the 0.02 grid stays small
    assert np.max(np.abs(np.diff(curve))) < 0.03
    assert (
        nose_pressure_cd(shape, 1.5, 1.6)[0]
        > nose_pressure_cd(shape, 3.0, 1.6)[0]
        > nose_pressure_cd(shape, 6.0, 1.6)[0]
    )
    with pytest.raises(ValueError, match="fineness"):
        nose_pressure_cd(shape, 0.0, 1.0)


def test_wetted_areas_against_closed_forms():
    assert nose_wetted_area(NoseShape.CONICAL, 0.3, 0.1) == pytest.approx(
        np.pi * 0.05 * np.hypot(0.05, 0.3)
    )
    # Half a sphere, as an ellipsoid and as a tangent ogive of the same proportions
    hemisphere = 2.0 * np.pi * 0.05**2
    assert nose_wetted_area(NoseShape.ELLIPTICAL, 0.05, 0.1) == pytest.approx(hemisphere, rel=1e-6)
    assert nose_wetted_area(NoseShape.OGIVE, 0.05, 0.1) == pytest.approx(hemisphere, rel=1e-5)
    # Rounder shapes of the same length and diameter have more surface than the cone
    cone = nose_wetted_area(NoseShape.CONICAL, 0.45, 0.12)
    for shape in (NoseShape.OGIVE, NoseShape.PARABOLIC, NoseShape.HAACK, NoseShape.ELLIPTICAL):
        assert nose_wetted_area(shape, 0.45, 0.12) > cone


def test_buildup_adds_up_and_the_kernel_function_agrees():
    rocket = _geometry_rocket()
    buildup = DragBuildup.from_rocket(rocket)
    table = buildup.packed()
    for mach, altitude in ((0.3, 0.0), (0.97, 2000.0), (1.31, 5000.0), (2.5, 12000.0)):
        parts = buildup.components(mach, altitude)
        assert parts["total"] == pytest.approx(
            parts["friction"] + parts["nose"] + parts["fins"] + parts["base"]
        )
        temperature, _, density, sound = atmosphere_properties(altitude)
        kernel = buildup_drag_coefficient(table, mach, mach * sound, density, temperature, 1.0)
        assert kernel == pytest.approx(parts["total"], rel=1e-12)
    # A typical slender sounding rocket: about 0.4 at low speed, a transonic
    # peak, and a fall beyond it
    low = buildup.coefficient(0.3)
    peak = max(buildup.coefficient(m) for m in np.arange(0.9, 1.3, 0.02))
    assert 0.3 < low < 0.6
    assert 1.3 * low < peak < 2.5 * low
    assert buildup.coefficient(3.0) < buildup.coefficient(1.1)
    # With ordinary paint the wall is roughness-limited and height does not matter;
    # a polished wall has more friction in thinner air, where the Reynolds number is lower
    assert buildup.components(0.8, 10000.0)["friction"] == buildup.components(0.8)["friction"]
    rocket.surface_roughness = 0.0
    polished = DragBuildup.from_rocket(rocket)
    assert polished.components(0.8, 10000.0)["friction"] > polished.components(0.8)["friction"]
    assert air_viscosity(288.15) == pytest.approx(1.789e-5, rel=2e-3)


def test_a_firing_engine_removes_its_share_of_the_base_drag():
    rocket = _geometry_rocket()
    buildup = DragBuildup.from_rocket(rocket)
    coasting = buildup.components(0.6)
    half = buildup.components(0.6, exit_area=0.5 * rocket.reference_area)
    full = buildup.components(0.6, exit_area=2.0 * rocket.reference_area)
    assert half["base"] == pytest.approx(0.5 * coasting["base"])
    assert full["base"] == 0.0
    assert half["friction"] == coasting["friction"]


def test_fin_edges_and_finish_change_the_drag_the_right_way():
    def low_speed(**changes):
        rocket = _geometry_rocket()
        for key, value in changes.items():
            if key == "profile":
                rocket.fins.fin.profile = value
            else:
                setattr(rocket, key, value)
        return DragBuildup.from_rocket(rocket).components(0.5)

    rounded = low_speed()
    assert (
        low_speed(profile="square")["fins"] > rounded["fins"] > low_speed(profile="airfoil")["fins"]
    )
    assert (
        low_speed(surface_roughness=200e-6)["friction"]
        > rounded["friction"]
        >= low_speed(surface_roughness=0.0)["friction"]
    )
    with pytest.raises(ValueError, match="Fin profile"):
        low_speed(profile="diamond")
    with pytest.raises(ValueError, match="roughness"):
        low_speed(surface_roughness=-1e-6)


def test_drag_curve_reports_what_the_flight_uses():
    constant = create_default_rocket()
    assert np.all(drag_curve(constant, [0.2, 1.0, 2.0]) == constant.axial_drag_coefficient)
    curve = drag_curve(_geometry_rocket(), [0.3, 1.05, 2.0])
    assert curve[1] > curve[0] and curve[1] > curve[2]


def _fly(rocket, **options):
    return simulate_flight_6dof(
        rocket,
        thrust_vac=4000.0,
        isp_vac=230.0,
        burn_time=4.0,
        exit_area=0.004,
        launch_angle_deg=90.0,
        max_time=300.0,
        **options,
    )


def test_the_flight_decelerates_with_the_built_up_coefficient():
    rocket = _geometry_rocket()
    flight = _fly(rocket)
    assert flight.max_mach > 1.5
    buildup = DragBuildup.from_rocket(rocket)
    # During the coast, before apogee: drag force over dynamic pressure and area
    index = int(np.argmax(flight.time > flight.burnout_time + 1.0))
    mach = flight.mach[index]
    altitude = flight.position_z[index]
    _, _, density, sound = atmosphere_properties(altitude)
    qbar = 0.5 * density * (mach * sound) ** 2
    measured = flight.drag[index] / (qbar * rocket.reference_area)
    assert measured == pytest.approx(buildup.coefficient(mach, altitude), rel=2e-3)
    # Under power the nozzle fills a third of the base
    index = int(np.argmax(flight.time > 0.5 * flight.burnout_time))
    mach = flight.mach[index]
    altitude = flight.position_z[index]
    _, _, density, sound = atmosphere_properties(altitude)
    qbar = 0.5 * density * (mach * sound) ** 2
    measured = flight.drag[index] / (qbar * rocket.reference_area)
    assert measured == pytest.approx(buildup.coefficient(mach, altitude, 0.004), rel=2e-3)
    assert measured < buildup.coefficient(mach, altitude)


def test_transonic_drag_rise_costs_altitude_and_the_multiplier_still_applies():
    constant = create_default_rocket()
    constant.axial_drag_coefficient = DragBuildup.from_rocket(_geometry_rocket()).coefficient(0.3)
    flat = _fly(constant)
    built = _fly(_geometry_rocket())
    # Same low-speed drag; the build-up adds the transonic and supersonic part
    assert built.apogee_altitude < 0.97 * flat.apogee_altitude
    assert _fly(_geometry_rocket(), cd_factor=1.2).apogee_altitude < built.apogee_altitude
    adaptive = _fly(_geometry_rocket(), use_adaptive=True)
    assert adaptive.apogee_altitude == pytest.approx(built.apogee_altitude, rel=2e-3)


def test_an_unknown_drag_model_is_a_flight_input_error():
    rocket = create_default_rocket()
    rocket.drag_model = "table"
    with pytest.raises(PhysicsViolationError, match="drag model"):
        _fly(rocket)
