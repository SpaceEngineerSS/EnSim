"""Checks for the reduced-order engine uncertainty analysis."""

import numpy as np
import pytest

from ensim.core.engine_uq import EngineUQAnalyzer, EngineUQInput


def test_sequential_engine_monte_carlo_is_seed_reproducible():
    analyzer = EngineUQAnalyzer(n_workers=1)
    inputs = EngineUQInput(
        chamber_pressure_sigma=0.03,
        throat_area_sigma=0.02,
        gamma_sigma=0.01,
    )
    first = analyzer.run(inputs, n_samples=40, seed=82)
    second = analyzer.run(inputs, n_samples=40, seed=82)
    assert np.array_equal(first.thrust_distribution, second.thrust_distribution)
    assert np.array_equal(first.isp_distribution, second.isp_distribution)
    assert np.all(first.thrust_distribution > 0.0)


def test_result_identifies_reduced_order_model():
    result = EngineUQAnalyzer(n_workers=1).run(EngineUQInput(), n_samples=10, seed=1)
    assert result.model == "ideal_frozen_calorically_perfect_nozzle"
    assert result.reliability is None


def test_engine_monte_carlo_rejects_invalid_sample_count():
    with pytest.raises(ValueError, match="At least two"):
        EngineUQAnalyzer(n_workers=1).run(EngineUQInput(), n_samples=1)


def _kerolox(**changes):
    from ensim.core.engine import EngineInputs

    values = {
        "fuel": "RP-1",
        "oxidizer": "LOX",
        "of_ratio": 2.3,
        "chamber_pressure": 5e6,
        "expansion_ratio": 20.0,
        "throat_area": 1e-3,
        "ambient_pressure": 101325.0,
        "eta_cstar": 0.97,
        "eta_cf": 0.98,
    }
    values.update(changes)
    return EngineInputs(**values)


def test_no_scatter_returns_the_engine_operating_point():
    from ensim.core.engine import analyze_engine
    from ensim.core.engine_uq import EngineUncertainty, propagate_engine_uncertainty

    inputs = _kerolox()
    engine = analyze_engine(inputs).operating
    result = propagate_engine_uncertainty(
        inputs, EngineUncertainty(0.0, 0.0, 0.0, 0.0, 0.0), n_samples=10, seed=1
    )
    assert result.thrust_mean == pytest.approx(engine.thrust, rel=1e-9)
    assert result.isp_mean == pytest.approx(engine.isp, rel=1e-9)
    assert result.thrust_std == pytest.approx(0.0, abs=1e-6)
    assert result.nominal_thrust == pytest.approx(engine.thrust)
    assert result.model == "equilibrium_frozen_nozzle_response_surface"


def test_samples_agree_with_direct_engine_solutions():
    from dataclasses import replace

    from ensim.core.engine import analyze_engine
    from ensim.core.engine_uq import EngineUncertainty, propagate_engine_uncertainty
    from ensim.core.sampling import lognormal_factor

    inputs = _kerolox()
    sigma = EngineUncertainty(0.03, 0.01, 0.03, 0.005, 0.005)
    result = propagate_engine_uncertainty(inputs, sigma, n_samples=40, seed=11)
    assert result.surface_error < 1e-3
    assert result.n_failed == 0

    # Redraw the inputs in the documented order and solve a few of them outright
    rng = np.random.default_rng(11)
    pressure = inputs.chamber_pressure * lognormal_factor(rng, sigma.chamber_pressure, 40)
    area = inputs.throat_area * lognormal_factor(rng, sigma.throat_area, 40)
    of_ratio = inputs.of_ratio * lognormal_factor(rng, sigma.of_ratio, 40)
    eta_cstar = inputs.eta_cstar * lognormal_factor(rng, sigma.eta_cstar, 40)
    eta_cf = inputs.eta_cf * lognormal_factor(rng, sigma.eta_cf, 40)
    for index in (7, 19, 33):
        direct = analyze_engine(
            replace(
                inputs,
                chamber_pressure=pressure[index],
                throat_area=area[index],
                of_ratio=of_ratio[index],
                eta_cstar=eta_cstar[index],
                eta_cf=eta_cf[index],
            )
        ).operating
        assert result.thrust_distribution[index] == pytest.approx(direct.thrust, rel=1e-3)
        assert result.isp_distribution[index] == pytest.approx(direct.isp, rel=1e-3)
        assert result.cstar_distribution[index] == pytest.approx(direct.c_star, rel=1e-3)


def test_thrust_scatter_follows_pressure_and_area():
    from ensim.core.engine_uq import EngineUncertainty, propagate_engine_uncertainty

    result = propagate_engine_uncertainty(
        _kerolox(ambient_pressure=0.0),
        EngineUncertainty(0.02, 0.01, 0.0, 0.0, 0.0),
        n_samples=4000,
        seed=3,
    )
    # In vacuum thrust is nearly proportional to Pc * At
    expected = np.hypot(0.02, 0.01)
    assert result.thrust_std / result.thrust_mean == pytest.approx(expected, rel=0.08)
    assert result.isp_std / result.isp_mean < 2e-3


def test_full_model_propagation_can_be_cancelled_and_reports_progress():
    from ensim.core.engine_uq import propagate_engine_uncertainty

    seen = []
    propagate_engine_uncertainty(
        _kerolox(), n_samples=20, seed=2, progress=lambda f, text: seen.append(f)
    )
    assert seen and seen[-1] == 1.0 and all(0.0 <= f <= 1.0 for f in seen)
    from ensim.core.types import SimulationCancelled

    with pytest.raises(SimulationCancelled):
        propagate_engine_uncertainty(_kerolox(), n_samples=20, cancelled=lambda: True)


def test_full_model_propagation_validates_its_inputs():
    from ensim.core.engine_uq import EngineUncertainty, propagate_engine_uncertainty

    with pytest.raises(ValueError, match="throat area"):
        propagate_engine_uncertainty(_kerolox(throat_area=None))
    with pytest.raises(ValueError, match="two samples"):
        propagate_engine_uncertainty(_kerolox(), n_samples=1)
    with pytest.raises(ValueError):
        EngineUncertainty(chamber_pressure=-0.1)
