"""Uncertainty propagation for engine performance.

:func:`propagate_engine_uncertainty` works on the same model as
:func:`ensim.core.engine.analyze_engine`: chamber equilibrium, frozen nozzle
and the two efficiencies. :class:`EngineUQAnalyzer` is the older reduced-order
route on the constant-gamma relations, kept for scripts that use it.
"""

import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from numpy.polynomial import chebyshev
from scipy.stats import truncnorm

from ensim.core.constants import G0
from ensim.core.engine import EngineInputs, analyze_engine
from ensim.core.propulsion import NozzleConditions, calculate_performance
from ensim.core.sampling import lognormal_factor
from ensim.core.types import SimulationCancelled


@dataclass(frozen=True)
class EngineUQInput:
    """Nominal ideal-nozzle inputs and fractional one-sigma uncertainties."""

    chamber_pressure: float = 10e6
    throat_area: float = 0.01
    gamma: float = 1.2
    chamber_temperature: float = 3500.0
    mean_molecular_weight: float = 18.0
    expansion_ratio: float = 50.0
    chamber_pressure_sigma: float = 0.02
    throat_area_sigma: float = 0.01
    gamma_sigma: float = 0.01


@dataclass
class EngineUQResult:
    """Samples and descriptive statistics from engine uncertainty propagation."""

    thrust_distribution: np.ndarray
    isp_distribution: np.ndarray
    cstar_distribution: np.ndarray
    n_samples: int
    n_requested: int
    n_failed: int
    runtime_seconds: float
    thrust_mean: float
    thrust_std: float
    thrust_p95: float
    thrust_p99: float
    isp_mean: float
    isp_std: float
    isp_p95: float
    isp_p99: float
    reliability: float | None
    threshold: float | None
    model: str = "ideal_frozen_calorically_perfect_nozzle"
    nominal_thrust: float | None = None
    nominal_isp: float | None = None
    surface_error: float | None = None  # largest relative error of the response surface
    engine_solves: int = 0

    def get_confidence_interval(
        self,
        confidence: float = 0.95,
    ) -> dict[str, tuple[float, float]]:
        """Return central empirical intervals for thrust, Isp, and c*."""
        if not 0.0 < confidence < 1.0:
            raise ValueError("Confidence must lie between zero and one")
        alpha = 50.0 * (1.0 - confidence)
        return {
            "thrust": tuple(np.percentile(self.thrust_distribution, [alpha, 100.0 - alpha])),
            "isp": tuple(np.percentile(self.isp_distribution, [alpha, 100.0 - alpha])),
            "cstar": tuple(np.percentile(self.cstar_distribution, [alpha, 100.0 - alpha])),
        }


def evaluate_ideal_engine_performance(
    chamber_pressure: float,
    throat_area: float,
    gamma: float,
    chamber_temperature: float,
    mean_molecular_weight: float,
    expansion_ratio: float,
    ambient_pressure: float = 0.0,
) -> dict[str, float]:
    """Evaluate the shared one-dimensional frozen-nozzle model."""
    if (
        chamber_pressure <= 0.0
        or throat_area <= 0.0
        or not 1.0 < gamma < 2.0
        or chamber_temperature <= 0.0
        or mean_molecular_weight <= 0.0
        or expansion_ratio <= 1.0
        or ambient_pressure < 0.0
    ):
        raise ValueError("Ideal-engine inputs are outside their physical domain")
    result = calculate_performance(
        T_chamber=chamber_temperature,
        P_chamber=chamber_pressure,
        gamma=gamma,
        mean_molecular_weight=mean_molecular_weight,
        nozzle=NozzleConditions(
            area_ratio=expansion_ratio,
            chamber_pressure=chamber_pressure,
            ambient_pressure=ambient_pressure,
            throat_area=throat_area,
        ),
    )
    return {
        "thrust": result.thrust,
        "isp": result.isp,
        "c_star": result.c_star,
    }


def _evaluate_sample(args: tuple[int, float, float, float, float, float, float, float]):
    index, pressure, area, gamma, temperature, molecular_weight, expansion, ambient = args
    try:
        return index, evaluate_ideal_engine_performance(
            pressure,
            area,
            gamma,
            temperature,
            molecular_weight,
            expansion,
            ambient,
        )
    except (ValueError, FloatingPointError, OverflowError):
        return index, {"thrust": np.nan, "isp": np.nan, "c_star": np.nan}


class EngineUQAnalyzer:
    """Propagate aleatory input uncertainty through the ideal frozen-nozzle model."""

    def __init__(self, n_workers: int | None = None):
        if n_workers is not None and n_workers < 1:
            raise ValueError("Worker count must be positive")
        self.n_workers = n_workers

    def run(
        self,
        inputs: EngineUQInput,
        n_samples: int = 1000,
        ambient_pressure: float = 0.0,
        thrust_threshold: float | None = None,
        seed: int | None = None,
    ) -> EngineUQResult:
        """Draw independent samples and propagate them through the reduced-order model."""
        if n_samples < 2 or ambient_pressure < 0.0:
            raise ValueError("At least two samples and non-negative ambient pressure are required")
        nominal = (
            inputs.chamber_pressure,
            inputs.throat_area,
            inputs.chamber_temperature,
            inputs.mean_molecular_weight,
            inputs.expansion_ratio,
        )
        sigmas = (
            inputs.chamber_pressure_sigma,
            inputs.throat_area_sigma,
            inputs.gamma_sigma,
        )
        if any(value <= 0.0 for value in nominal) or any(value < 0.0 for value in sigmas):
            raise ValueError("Engine UQ nominal values and uncertainties are invalid")
        if not 1.0 < inputs.gamma < 2.0:
            raise ValueError("Nominal gamma must lie between one and two")
        if thrust_threshold is not None and thrust_threshold < 0.0:
            raise ValueError("Thrust threshold cannot be negative")

        rng = np.random.default_rng(seed)

        def positive_samples(value: float, fractional_sigma: float) -> np.ndarray:
            return value * lognormal_factor(rng, fractional_sigma, n_samples)

        pressure = positive_samples(
            inputs.chamber_pressure,
            inputs.chamber_pressure_sigma,
        )
        area = positive_samples(inputs.throat_area, inputs.throat_area_sigma)
        if inputs.gamma_sigma == 0.0:
            gamma = np.full(n_samples, inputs.gamma)
        else:
            scale = inputs.gamma * inputs.gamma_sigma
            gamma = truncnorm.rvs(
                (1.0 - inputs.gamma) / scale,
                (2.0 - inputs.gamma) / scale,
                loc=inputs.gamma,
                scale=scale,
                size=n_samples,
                random_state=rng,
            )

        args = [
            (
                index,
                pressure[index],
                area[index],
                gamma[index],
                inputs.chamber_temperature,
                inputs.mean_molecular_weight,
                inputs.expansion_ratio,
                ambient_pressure,
            )
            for index in range(n_samples)
        ]
        started = time.perf_counter()
        if self.n_workers == 1:
            indexed_results = [_evaluate_sample(sample) for sample in args]
        else:
            with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
                indexed_results = list(executor.map(_evaluate_sample, args))
        runtime = time.perf_counter() - started

        indexed_results.sort(key=lambda item: item[0])
        samples = [sample for _, sample in indexed_results]
        thrust = np.array([sample["thrust"] for sample in samples])
        isp = np.array([sample["isp"] for sample in samples])
        cstar = np.array([sample["c_star"] for sample in samples])
        valid = np.isfinite(thrust) & np.isfinite(isp) & np.isfinite(cstar)
        thrust, isp, cstar = thrust[valid], isp[valid], cstar[valid]
        if thrust.size < 2:
            raise RuntimeError("Fewer than two valid engine UQ samples were produced")

        reliability = (
            float(np.mean(thrust > thrust_threshold)) if thrust_threshold is not None else None
        )
        return EngineUQResult(
            thrust_distribution=thrust,
            isp_distribution=isp,
            cstar_distribution=cstar,
            n_samples=thrust.size,
            n_requested=n_samples,
            n_failed=n_samples - thrust.size,
            runtime_seconds=runtime,
            thrust_mean=float(np.mean(thrust)),
            thrust_std=float(np.std(thrust, ddof=1)),
            thrust_p95=float(np.percentile(thrust, 95)),
            thrust_p99=float(np.percentile(thrust, 99)),
            isp_mean=float(np.mean(isp)),
            isp_std=float(np.std(isp, ddof=1)),
            isp_p95=float(np.percentile(isp, 95)),
            isp_p99=float(np.percentile(isp, 99)),
            reliability=reliability,
            threshold=thrust_threshold,
        )

    def run_sequential(
        self,
        inputs: EngineUQInput,
        n_samples: int = 1000,
        ambient_pressure: float = 0.0,
        seed: int | None = None,
    ) -> EngineUQResult:
        """Run without child processes for GUI and constrained environments."""
        previous_workers = self.n_workers
        self.n_workers = 1
        try:
            return self.run(inputs, n_samples, ambient_pressure, seed=seed)
        finally:
            self.n_workers = previous_workers


@dataclass(frozen=True)
class EngineUncertainty:
    """Fractional one-sigma scatter of the inputs of an engine run."""

    chamber_pressure: float = 0.02
    throat_area: float = 0.01
    of_ratio: float = 0.01
    eta_cstar: float = 0.005
    eta_cf: float = 0.005

    def __post_init__(self) -> None:
        values = (
            self.chamber_pressure,
            self.throat_area,
            self.of_ratio,
            self.eta_cstar,
            self.eta_cf,
        )
        if any(not np.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("Uncertainties must be finite and non-negative")
        if self.chamber_pressure > 0.15 or self.of_ratio > 0.15:
            raise ValueError("Chamber pressure and O/F scatter are limited to 15 %")


_SURFACE_SPAN = 5.0  # half-width of the fitted region in standard deviations
_SURFACE_TOLERANCE = 1e-3
_SURFACE_CHECKS = 6


class _Surface:
    """Ideal c* and vacuum thrust coefficient over O/F and chamber pressure.

    Both are smooth near an operating point, so a tensor Chebyshev polynomial
    through a handful of full engine solutions reproduces them far more
    cheaply than one equilibrium per Monte Carlo sample.
    """

    def __init__(
        self,
        ideal: EngineInputs,
        half_width: tuple[float, float],
        nodes: int,
        solve: Callable[[EngineInputs], tuple[float, float]],
    ):
        self._ideal = ideal
        self._half_width = half_width
        self._solve = solve
        counts = [nodes if width > 0.0 else 1 for width in half_width]
        axes = [
            np.cos(np.pi * (np.arange(count) + 0.5) / count) if count > 1 else np.zeros(1)
            for count in counts
        ]
        u, v = np.meshgrid(*axes, indexing="ij")
        values = np.array([self.exact(a, b) for a, b in zip(u.ravel(), v.ravel(), strict=True)])
        self._degrees = [count - 1 for count in counts]
        vandermonde = chebyshev.chebvander2d(u.ravel(), v.ravel(), self._degrees)
        self._coefficients = np.linalg.solve(vandermonde, values)
        self.solves = values.shape[0]

    def inputs_at(self, u: float, v: float) -> EngineInputs:
        return replace(
            self._ideal,
            of_ratio=self._ideal.of_ratio * float(np.exp(u * self._half_width[0])),
            chamber_pressure=self._ideal.chamber_pressure * float(np.exp(v * self._half_width[1])),
        )

    def exact(self, u: float, v: float) -> tuple[float, float]:
        return self._solve(self.inputs_at(u, v))

    def coordinates(self, of_factor: np.ndarray, pressure_factor: np.ndarray):
        u = np.log(of_factor) / self._half_width[0] if self._half_width[0] > 0.0 else 0 * of_factor
        v = (
            np.log(pressure_factor) / self._half_width[1]
            if self._half_width[1] > 0.0
            else 0 * pressure_factor
        )
        return np.clip(u, -1.0, 1.0), np.clip(v, -1.0, 1.0)

    def __call__(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fitted = chebyshev.chebvander2d(u, v, self._degrees) @ self._coefficients
        return fitted[:, 0], fitted[:, 1]


def propagate_engine_uncertainty(
    inputs: EngineInputs,
    uncertainty: EngineUncertainty | None = None,
    n_samples: int = 5000,
    thrust_threshold: float | None = None,
    seed: int | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    database: dict | None = None,
) -> EngineUQResult:
    """Monte Carlo on the full engine model around ``inputs``.

    Chamber pressure, throat area, mixture ratio and the two efficiencies are
    drawn independently from lognormal distributions with the given fractional
    scatter. Thrust and specific impulse are reported at the ambient pressure
    of ``inputs``, so a run with no scatter returns exactly the operating point
    of :func:`~ensim.core.engine.analyze_engine`.

    The chemistry depends only on mixture ratio and chamber pressure. It is
    solved on a small grid around the nominal point and interpolated; throat
    area and the efficiencies enter in closed form. A few samples are then
    solved directly and the largest disagreement is returned as
    ``surface_error``.

    Args:
        inputs: Nominal operating point; needs a throat area.
        uncertainty: One-sigma scatter; the defaults of
            :class:`EngineUncertainty` if omitted.
        n_samples: Number of Monte Carlo samples.
        thrust_threshold: If given, ``reliability`` is the share of samples
            with more thrust than this, N.
        seed: Seed of the random generator.
        progress: Called with a fraction in [0, 1] and a short text.
        cancelled: Polled between engine solutions; returning True stops the
            run with :class:`~ensim.core.types.SimulationCancelled`.
        database: Species data; the packaged NASA Glenn set by default.

    Raises:
        ValueError: Invalid sample count, threshold or missing throat area.
        SimulationCancelled: ``cancelled`` returned True.
    """
    if n_samples < 2:
        raise ValueError("At least two samples are required")
    if inputs.throat_area is None:
        raise ValueError("Uncertainty propagation needs a throat area")
    if thrust_threshold is not None and thrust_threshold < 0.0:
        raise ValueError("Thrust threshold cannot be negative")
    sigma = uncertainty if uncertainty is not None else EngineUncertainty()
    started = time.perf_counter()
    if database is None:
        from ensim.utils.nasa_parser import load_default_database

        database = load_default_database()

    solves = 0
    planned = 1

    def solve(point: EngineInputs) -> tuple[float, float]:
        nonlocal solves
        if cancelled is not None and cancelled():
            raise SimulationCancelled("Uncertainty propagation cancelled")
        vacuum = analyze_engine(point, database).vacuum
        solves += 1
        if progress is not None:
            progress(min(1.0, solves / planned), f"engine solution {solves} of {planned}")
        return vacuum.c_star, vacuum.c_f

    nominal = analyze_engine(inputs, database).operating
    ideal = replace(inputs, eta_cstar=1.0, eta_cf=1.0, ambient_pressure=0.0)

    rng = np.random.default_rng(seed)
    pressure_factor = lognormal_factor(rng, sigma.chamber_pressure, n_samples)
    area_factor = lognormal_factor(rng, sigma.throat_area, n_samples)
    of_factor = lognormal_factor(rng, sigma.of_ratio, n_samples)
    eta_cstar = inputs.eta_cstar * lognormal_factor(rng, sigma.eta_cstar, n_samples)
    eta_cf = inputs.eta_cf * lognormal_factor(rng, sigma.eta_cf, n_samples)

    half_width = (
        _SURFACE_SPAN * float(np.sqrt(np.log1p(sigma.of_ratio**2))),
        _SURFACE_SPAN * float(np.sqrt(np.log1p(sigma.chamber_pressure**2))),
    )
    varying = sum(width > 0.0 for width in half_width)
    checks = min(_SURFACE_CHECKS, n_samples) if varying else 0
    surface_error = 0.0
    surface = None
    for nodes in (5, 9):
        planned = solves + nodes**varying + checks
        surface = _Surface(ideal, half_width, nodes, solve)
        u, v = surface.coordinates(of_factor, pressure_factor)
        surface_error = 0.0
        for index in range(checks):
            exact = np.array(surface.exact(float(u[index]), float(v[index])))
            fitted = np.array(
                [part[0] for part in surface(u[index : index + 1], v[index : index + 1])]
            )
            surface_error = max(surface_error, float(np.max(np.abs(fitted / exact - 1.0))))
        if surface_error <= _SURFACE_TOLERANCE:
            break

    c_star_ideal, cf_vacuum = surface(u, v)
    pressure = inputs.chamber_pressure * pressure_factor
    area = inputs.throat_area * area_factor
    c_f = eta_cf * (cf_vacuum - inputs.ambient_pressure * inputs.expansion_ratio / pressure)
    cstar = c_star_ideal * eta_cstar
    thrust = c_f * pressure * area
    isp = c_f * cstar / G0

    valid = np.isfinite(thrust) & np.isfinite(isp) & (thrust > 0.0)
    thrust, isp, cstar = thrust[valid], isp[valid], cstar[valid]
    if thrust.size < 2:
        raise RuntimeError("Fewer than two valid engine samples were produced")
    reliability = (
        float(np.mean(thrust > thrust_threshold)) if thrust_threshold is not None else None
    )
    if progress is not None:
        progress(1.0, "done")
    return EngineUQResult(
        thrust_distribution=thrust,
        isp_distribution=isp,
        cstar_distribution=cstar,
        n_samples=int(thrust.size),
        n_requested=n_samples,
        n_failed=n_samples - int(thrust.size),
        runtime_seconds=time.perf_counter() - started,
        thrust_mean=float(np.mean(thrust)),
        thrust_std=float(np.std(thrust, ddof=1)),
        thrust_p95=float(np.percentile(thrust, 95)),
        thrust_p99=float(np.percentile(thrust, 99)),
        isp_mean=float(np.mean(isp)),
        isp_std=float(np.std(isp, ddof=1)),
        isp_p95=float(np.percentile(isp, 95)),
        isp_p99=float(np.percentile(isp, 99)),
        reliability=reliability,
        threshold=thrust_threshold,
        model=f"equilibrium_{inputs.nozzle_flow}_nozzle_response_surface",
        nominal_thrust=nominal.thrust,
        nominal_isp=nominal.isp,
        surface_error=surface_error,
        engine_solves=solves + 1,
    )
