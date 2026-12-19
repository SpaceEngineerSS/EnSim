"""Physics checks for trajectory and mass optimization."""

import numpy as np
import pytest

from ensim.core.optimization import (
    TrajectoryConstraints,
    _evaluate_gravity_turn,
    optimize_gravity_turn,
    optimize_propellant_load,
)


def test_vertical_powered_ascent_respects_rocket_equation_upper_bound():
    evaluation = _evaluate_gravity_turn(
        vehicle_mass=1000.0,
        thrust=20_000.0,
        isp=300.0,
        propellant_mass=500.0,
        kickoff_altitude=1e9,
        kickoff_angle_deg=0.0,
        pitch_rate_deg_s=0.0,
        reference_area=0.0,
        drag_coefficient=0.0,
        integration_step=0.05,
    )
    ideal_delta_v = 300.0 * 9.80665 * np.log(2.0)
    assert 0.0 < evaluation.final_vertical_velocity < ideal_delta_v
    assert evaluation.final_horizontal_velocity == pytest.approx(0.0, abs=1e-12)
    assert evaluation.burn_time == pytest.approx(500.0 / (20_000.0 / (300.0 * 9.80665)))


def test_ascent_integration_converges_under_step_refinement():
    common = {
        "vehicle_mass": 1000.0,
        "thrust": 20_000.0,
        "isp": 300.0,
        "propellant_mass": 500.0,
        "kickoff_altitude": 500.0,
        "kickoff_angle_deg": 5.0,
        "pitch_rate_deg_s": 0.5,
        "reference_area": 1.0,
        "drag_coefficient": 0.3,
    }
    coarse = _evaluate_gravity_turn(**common, integration_step=0.25)
    fine = _evaluate_gravity_turn(**common, integration_step=0.125)
    assert coarse.final_altitude == pytest.approx(fine.final_altitude, rel=2e-3)
    assert coarse.final_velocity == pytest.approx(fine.final_velocity, rel=2e-3)
    assert coarse.max_dynamic_pressure == pytest.approx(fine.max_dynamic_pressure, rel=3e-3)


def test_gravity_turn_optimizer_reports_simulated_path_metrics():
    result = optimize_gravity_turn(
        vehicle_mass=1000.0,
        thrust=20_000.0,
        isp=300.0,
        propellant_mass=500.0,
        constraints=TrajectoryConstraints(
            max_dynamic_pressure=100_000.0,
            max_acceleration=5.0,
            target_altitude=20_000.0,
            target_velocity=700.0,
            target_flight_path_angle=np.radians(50.0),
        ),
        reference_area=1.0,
        drag_coefficient=0.3,
        integration_step=0.5,
    )
    assert result.optimal_params["model"] == "planar_3dof_powered_ascent"
    assert result.optimal_params["final_altitude"] > 0.0
    assert result.optimal_params["max_dynamic_pressure"] > 0.0
    assert result.optimal_params["constraints_satisfied"] is True


def test_propellant_load_closed_form_and_infeasible_case():
    feasible = optimize_propellant_load(
        dry_mass=100.0,
        tank_volume=1.0,
        propellant_density=1000.0,
        target_delta_v=1000.0,
        isp=300.0,
    )
    assert feasible.success
    infeasible = optimize_propellant_load(
        dry_mass=100.0,
        tank_volume=0.01,
        propellant_density=1000.0,
        target_delta_v=5000.0,
        isp=300.0,
    )
    assert not infeasible.success
    assert infeasible.optimal_params["delta_v_shortfall"] > 0.0


def test_expansion_ratio_optimum_matches_the_engine_model():
    from dataclasses import replace

    from ensim.core.engine import EngineInputs, analyze_engine
    from ensim.core.optimization import optimize_expansion_ratio

    inputs = EngineInputs("RP-1", "LOX", 2.3, 5e6, 20.0, throat_area=1e-3, eta_cf=0.98)
    result = optimize_expansion_ratio(inputs, 101325.0, weight_vacuum=0.0)
    best = result.optimal_params["area_ratio"]

    def sea_level_cf(area_ratio: float) -> float:
        return analyze_engine(replace(inputs, expansion_ratio=area_ratio)).sea_level.c_f

    # The reported coefficient is the engine's own, and neighbours are no better
    assert result.optimal_params["thrust_coefficient_low"] == pytest.approx(
        sea_level_cf(best), rel=1e-9
    )
    assert sea_level_cf(best) >= sea_level_cf(best * 0.9)
    assert sea_level_cf(best) >= sea_level_cf(best * 1.1)
    # At a sea-level optimum the nozzle is close to matched
    assert result.optimal_params["exit_pressure"] == pytest.approx(101325.0, rel=0.05)
    assert "separate" not in result.message


def test_expansion_ratio_warns_about_separation_and_the_range_edge():
    from ensim.core.engine import EngineInputs
    from ensim.core.optimization import optimize_expansion_ratio

    inputs = EngineInputs("RP-1", "LOX", 2.3, 5e6, 20.0)
    result = optimize_expansion_ratio(inputs, 101325.0, weight_vacuum=1.0)
    assert result.optimal_params["area_ratio"] == pytest.approx(300.0, abs=0.1)
    assert "edge of the search range" in result.message
    assert "separate" in result.message
    with pytest.raises(ValueError):
        optimize_expansion_ratio(inputs, 101325.0, weight_vacuum=1.5)


def test_gravity_turn_reaches_a_reachable_burnout_state():
    from ensim.core.optimization import TrajectoryConstraints, optimize_gravity_turn

    constraints = TrajectoryConstraints(
        target_altitude=95_000.0,
        target_velocity=None,
        target_flight_path_angle=np.radians(20.0),
        max_dynamic_pressure=50_000.0,
        max_acceleration=float("inf"),
    )
    result = optimize_gravity_turn(30_000.0, 500e3, 300.0, 24_000.0, constraints)
    params = result.optimal_params
    assert result.success, result.message
    assert params["final_altitude"] == pytest.approx(95_000.0, rel=0.01)
    assert params["final_flight_path_angle_deg"] == pytest.approx(20.0, abs=0.5)
    assert params["max_dynamic_pressure"] <= 50_000.0 * 1.001
    assert params["targets_met"] and params["constraints_satisfied"]
    assert result.message.startswith("Burnout at 9")


def test_gravity_turn_says_which_limit_is_out_of_reach():
    from ensim.core.optimization import TrajectoryConstraints, optimize_gravity_turn

    # This vehicle sees about 45 kPa even flying straight up, and 8.5 g at burnout
    constraints = TrajectoryConstraints(
        target_altitude=95_000.0,
        target_velocity=None,
        target_flight_path_angle=np.radians(20.0),
        max_dynamic_pressure=20_000.0,
        max_acceleration=6.0,
    )
    result = optimize_gravity_turn(30_000.0, 500e3, 300.0, 24_000.0, constraints)
    assert not result.success
    assert not result.optimal_params["constraints_satisfied"]
    assert "above the 20.0 kPa limit" in result.message
    assert "constant thrust cannot avoid" in result.message


def test_gravity_turn_varies_smoothly_with_the_kick_altitude():
    from ensim.core.optimization import _evaluate_gravity_turn

    def burnout_altitude(kick: float) -> float:
        return _evaluate_gravity_turn(
            vehicle_mass=30_000.0,
            thrust=500e3,
            isp=300.0,
            propellant_mass=24_000.0,
            kickoff_altitude=kick,
            kickoff_angle_deg=5.0,
            pitch_rate_deg_s=0.6,
            reference_area=0.0,
            drag_coefficient=0.5,
            integration_step=0.25,
        ).final_altitude

    values = [burnout_altitude(500.0 + 0.5 * step) for step in range(9)]
    steps = np.diff(values)
    # No jumps from the kick snapping to an integration step
    assert np.all(steps > 0.0)
    assert steps.max() < 3.0 * steps.min()


def test_engine_design_point_reports_whether_the_target_is_met():
    from ensim.core.optimization import optimize_engine_parameters

    reachable = optimize_engine_parameters(
        1e6, 340.0, ("LCH4", "LOX"), (50e5, 250e5), (2.4, 3.8), 40.0
    )
    assert reachable.success
    assert reachable.optimal_params["target_isp_met"]
    assert reachable.optimal_params["estimated_isp"] == pytest.approx(340.0, rel=1e-3)
    assert reachable.message.startswith("Target Isp met")
    out_of_reach = optimize_engine_parameters(
        1e6, 400.0, ("LCH4", "LOX"), (50e5, 250e5), (2.4, 3.8), 40.0
    )
    assert not out_of_reach.optimal_params["target_isp_met"]
    assert "out of reach" in out_of_reach.message


def test_long_optimisers_stop_when_cancelled():
    from ensim.core.optimization import optimize_engine_parameters
    from ensim.core.types import SimulationCancelled

    with pytest.raises(SimulationCancelled):
        optimize_gravity_turn(30_000.0, 500e3, 300.0, 24_000.0, cancel=lambda: True)
    with pytest.raises(SimulationCancelled):
        optimize_engine_parameters(1e6, 340.0, ("LCH4", "LOX"), cancel=lambda: True)
