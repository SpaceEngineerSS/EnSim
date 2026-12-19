"""
Nozzle expansion in shifting chemical equilibrium.

The gas stays in equilibrium while it expands: at every station the
composition is the one that minimises the Gibbs energy at the local
temperature and pressure, and the entropy equals that of the chamber. Atoms
recombine as the gas cools and give their heat back to the flow, so this is
the upper bound of nozzle performance, as the frozen expansion of
:mod:`ensim.core.frozen_flow` is the lower one. It is NASA CEA's
"equilibrium" rocket problem.

Each state is found with element potentials: at equilibrium the chemical
potential of species j is ``sum_i lambda_i a_ij``, so the amounts follow from
one multiplier per element and the total amount,

    n_j = N exp(sum_i lambda_i a_ij - g_j/RT - ln(p/p0)),

and Newton's method on the element balances has only as many unknowns as
there are elements plus one. Trace species need no special care. Only gases
are considered, as in the chamber solver: condensed water or carbon at a very
cold exit is not modelled.

References:
    Gordon & McBride, NASA RP-1311 (1994), part I, sections 2 and 6.
    W. C. Reynolds, "The element potential method for chemical equilibrium
    analysis", Stanford University, 1986.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .chemistry import build_stoichiometry_matrix, compute_thermo
from .constants import G0, GAS_CONSTANT, P_REF
from .formula import parse_formula
from .frozen_flow import FrozenStation
from .types import ConvergenceError, EquilibriumResult, SpeciesDatabase

# Stations of the two expansion models carry the same quantities
ShiftingStation = FrozenStation

_MIN_TEMPERATURE = 200.0  # K, lower limit of the NASA polynomials


@dataclass(frozen=True)
class ShiftingNozzle:
    """Ideal (loss-free) expansion in shifting equilibrium to one area ratio."""

    throat: ShiftingStation
    exit: ShiftingStation
    area_ratio: float
    c_star: float  # m/s
    chamber_pressure: float  # Pa
    exit_mole_fractions: dict[str, float]  # species above 1e-6 at the exit

    def thrust_coefficient(self, ambient_pressure: float = 0.0) -> float:
        momentum = self.exit.velocity / self.c_star
        pressure = (self.exit.pressure - ambient_pressure) * self.area_ratio / self.chamber_pressure
        return momentum + pressure

    def isp(self, ambient_pressure: float = 0.0) -> float:
        return self.thrust_coefficient(ambient_pressure) * self.c_star / G0


class _EquilibriumGas:
    """A fixed inventory of atoms as an ideal gas mixture in chemical equilibrium."""

    def __init__(self, equilibrium: EquilibriumResult, database: SpeciesDatabase):
        species = [database[name] for name in equilibrium.species_names]
        self.names = list(equilibrium.species_names)
        elements = sorted({e for s in species for e in parse_formula(s.formula or s.name)})
        self.a = build_stoichiometry_matrix(species, elements)
        moles = np.asarray(equilibrium.moles, dtype=np.float64)
        self.b = self.a @ moles
        self.low = np.array([s.coeffs_low for s in species])
        self.high = np.array([s.coeffs_high for s in species])
        self.t_mid = np.array([s.t_mid for s in species], dtype=np.float64)
        self.molar_mass = np.array([s.molecular_weight for s in species]) / 1000.0
        self.mass = float(self.molar_mass @ moles)  # kg of the inventory
        self.count = len(species)

        # Multipliers that reproduce the chamber composition, from its major species
        total = float(moles.sum())
        g_rt = self._thermo(equilibrium.temperature)[0]
        major = moles / total > 1e-10
        potential = g_rt + np.log(np.maximum(moles, 1e-300) / total)
        potential += np.log(equilibrium.pressure / P_REF)
        multipliers = np.linalg.lstsq(self.a[:, major].T, potential[major], rcond=None)[0]
        self._start = np.append(multipliers, np.log(total))

    def _thermo(self, temperature: float):
        return compute_thermo(temperature, self.count, self.low, self.high, self.t_mid)

    def composition(
        self, temperature: float, pressure: float, start: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Equilibrium amounts at ``temperature`` and ``pressure``.

        Returns the amounts and the solution vector (multipliers and log of
        the total), which is the best ``start`` for a neighbouring state.

        Raises:
            ConvergenceError: Newton's method did not converge.
        """
        g_rt = self._thermo(temperature)[0]
        offset = g_rt + np.log(pressure / P_REF)
        a, b = self.a, self.b
        x = np.array(self._start if start is None else start, dtype=np.float64)
        elements = b.size
        scale = np.append(b, float(b.sum()))

        def amounts(vector: np.ndarray) -> np.ndarray:
            return np.exp(np.clip(vector[elements] + vector[:elements] @ a - offset, -700.0, 700.0))

        def residual(n: np.ndarray, vector: np.ndarray) -> np.ndarray:
            return np.append(a @ n - b, n.sum() - np.exp(vector[elements])) / scale

        n = amounts(x)
        r = residual(n, x)
        norm = float(np.max(np.abs(r)))
        for _ in range(200):
            if norm < 1e-12:
                return n, x
            if not np.isfinite(norm):
                break
            jacobian = np.empty((elements + 1, elements + 1))
            weighted = a * n
            jacobian[:elements, :elements] = weighted @ a.T
            jacobian[:elements, elements] = weighted.sum(axis=1)
            jacobian[elements, :elements] = weighted.sum(axis=1)
            jacobian[elements, elements] = n.sum() - np.exp(x[elements])
            jacobian /= scale[:, None]
            try:
                step = np.linalg.solve(jacobian, -r)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(jacobian, -r, rcond=None)[0]
            # Logarithmic unknowns: no step larger than a factor of e^2
            largest = float(np.max(np.abs(step)))
            if not np.isfinite(largest):
                break
            fraction = 1.0 if largest <= 2.0 else 2.0 / largest
            while True:
                trial = x + fraction * step
                n_trial = amounts(trial)
                r_trial = residual(n_trial, trial)
                norm_trial = float(np.max(np.abs(r_trial)))
                if norm_trial < norm or fraction < 1e-6:
                    break
                fraction *= 0.5
            if not norm_trial < norm:
                break
            x, n, r, norm = trial, n_trial, r_trial, norm_trial
        if norm < 1e-9:
            return n, x
        raise ConvergenceError(
            f"Equilibrium composition did not converge at {temperature:.1f} K and "
            f"{pressure / 1e5:.4g} bar"
        )

    def properties(
        self, temperature: float, pressure: float, n: np.ndarray
    ) -> tuple[float, float, float]:
        """Enthalpy (J), entropy (J/K) and total amount (mol) of the inventory."""
        g_rt, h_rt, _ = self._thermo(temperature)
        total = float(n.sum())
        present = n > 0.0
        mixing = float(np.sum(n[present] * np.log(n[present] / total)))
        entropy = GAS_CONSTANT * (
            float(n @ (h_rt - g_rt)) - mixing - total * np.log(pressure / P_REF)
        )
        return GAS_CONSTANT * temperature * float(n @ h_rt), entropy, total


class _ShiftingIsentrope:
    """The equilibrium isentrope through the chamber state, parametrised by pressure."""

    def __init__(self, equilibrium: EquilibriumResult, database: SpeciesDatabase):
        self.gas = _EquilibriumGas(equilibrium, database)
        self.tc = float(equilibrium.temperature)
        self.pc = float(equilibrium.pressure)
        # The chamber composition re-solved here, so both ends of the
        # expansion come from the same equations
        n, vector = self.gas.composition(self.tc, self.pc)
        self._h_c, self._s_c, total = self.gas.properties(self.tc, self.pc, n)
        self.chamber_density = self.pc * self.gas.mass / (total * GAS_CONSTANT * self.tc)
        # States already solved on the isentrope: (ln p, T, solution vector)
        self._known: list[tuple[float, float, np.ndarray]] = [(np.log(self.pc), self.tc, vector)]

    def _composition(
        self, temperature: float, pressure: float, origin: tuple[float, float, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Composition at a state, started from the solved state ``origin``.

        Newton's method needs a start in the neighbourhood. When the direct
        attempt fails, the state is approached from ``origin`` in steps of
        1/T and ln p, each started from the one before.
        """
        log_p0, t0, vector = origin
        try:
            return self.gas.composition(temperature, pressure, vector)
        except ConvergenceError:
            pass
        for steps in (8, 64):
            try:
                current = vector
                for fraction in np.linspace(0.0, 1.0, steps + 1)[1:]:
                    t = 1.0 / ((1.0 - fraction) / t0 + fraction / temperature)
                    p = float(np.exp((1.0 - fraction) * log_p0 + fraction * np.log(pressure)))
                    n, current = self.gas.composition(t, p, current)
                return n, current
            except ConvergenceError:
                continue
        raise ConvergenceError(
            f"Equilibrium composition did not converge at {temperature:.1f} K and "
            f"{pressure / 1e5:.4g} bar"
        )

    def _solve(self, pressure: float) -> tuple[float, np.ndarray, np.ndarray]:
        """Temperature and composition at ``pressure`` with the chamber entropy."""
        gas = self.gas
        log_p = float(np.log(pressure))
        origin = min(self._known, key=lambda state: abs(state[0] - log_p))
        for state in self._known:
            if state[0] == log_p:
                n, vector = self._composition(state[1], pressure, state)
                return state[1], n, vector
        box = [origin]

        def excess(temperature: float) -> float:
            n, vector = self._composition(temperature, pressure, box[0])
            box[0] = (log_p, temperature, vector)
            return gas.properties(temperature, pressure, n)[1] - self._s_c

        # Along an isentrope T varies about as p^0.2; bracket generously around that
        guess = origin[1] * float(np.exp(0.2 * (log_p - origin[0])))
        low = max(0.9 * guess, _MIN_TEMPERATURE)
        high = min(1.1 * guess, 1.0005 * self.tc)
        f_low, f_high = excess(low), excess(high)
        while f_low > 0.0:
            if low <= _MIN_TEMPERATURE:
                raise ValueError(
                    "The expansion cools the gas below 200 K, the limit of the "
                    "thermodynamic data; reduce the area ratio"
                )
            high, f_high = low, f_low
            low = max(0.85 * low, _MIN_TEMPERATURE)
            f_low = excess(low)
        while f_high < 0.0:
            low, f_low = high, f_high
            high *= 1.1
            f_high = excess(high)
        temperature = brentq(excess, low, high, xtol=1e-9 * self.tc, rtol=1e-13)
        n, vector = self._composition(temperature, pressure, box[0])
        self._known.append((log_p, temperature, vector))
        if len(self._known) > 400:
            del self._known[1:200]  # keep the chamber and the recent states
        return temperature, n, vector

    def _flow(self, pressure: float) -> tuple[float, float, float, np.ndarray]:
        """Temperature, velocity, density and composition at ``pressure``."""
        temperature, n, _ = self._solve(pressure)
        enthalpy, _, total = self.gas.properties(temperature, pressure, n)
        velocity = np.sqrt(max(2.0 * (self._h_c - enthalpy) / self.gas.mass, 0.0))
        density = pressure * self.gas.mass / (total * GAS_CONSTANT * temperature)
        return temperature, float(velocity), float(density), n

    def mass_flux(self, pressure: float) -> float:
        _, velocity, density, _ = self._flow(pressure)
        return velocity * density

    def station(self, pressure: float) -> tuple[ShiftingStation, np.ndarray]:
        """Flow state at ``pressure`` and the composition there.

        The Mach number uses the equilibrium speed of sound,
        a² = (dp/drho) along the isentrope, by a central difference.
        """
        temperature, velocity, density, n = self._flow(pressure)
        step = 1e-3
        upper = min(pressure * (1.0 + step), self.pc)
        lower = pressure * (1.0 - step)
        rho_upper = self.chamber_density if upper >= self.pc else self._flow(upper)[2]
        rho_lower = self._flow(lower)[2]
        sound = np.sqrt((upper - lower) / (rho_upper - rho_lower))
        return (
            ShiftingStation(pressure, temperature, velocity, density, float(velocity / sound)),
            n,
        )

    def throat_pressure(self) -> float:
        best = minimize_scalar(
            lambda x: -self.mass_flux(float(np.exp(x))),
            bounds=(np.log(0.45 * self.pc), np.log(0.70 * self.pc)),
            method="bounded",
            options={"xatol": 1e-7},
        )
        return float(np.exp(best.x))

    def exit_pressure(self, throat_pressure: float, throat_flux: float, area_ratio: float) -> float:
        target = np.log(area_ratio)

        def residual(x: float) -> float:
            return np.log(throat_flux / self.mass_flux(float(np.exp(x)))) - target

        upper = np.log(throat_pressure)
        lower = upper - 1.5 * target - 1.0
        while residual(lower) < 0.0:
            lower -= 2.0
            if lower < np.log(1e-9 * self.pc):
                raise ValueError("Area ratio is beyond the reach of the equilibrium expansion")
        return float(np.exp(brentq(residual, lower, upper, xtol=1e-10)))


def shifting_nozzle(
    equilibrium: EquilibriumResult, database: SpeciesDatabase, area_ratio: float
) -> ShiftingNozzle:
    """Expand the chamber state of ``equilibrium`` to ``area_ratio`` in shifting equilibrium.

    Raises:
        ValueError: The area ratio is not above one, or the exit is colder
            than the thermodynamic data reach.
        ConvergenceError: An equilibrium state along the nozzle did not converge.
    """
    if area_ratio <= 1.0:
        raise ValueError("Area ratio must be greater than one")
    isentrope = _ShiftingIsentrope(equilibrium, database)
    throat, _ = isentrope.station(isentrope.throat_pressure())
    exit_p = isentrope.exit_pressure(throat.pressure, throat.mass_flux, area_ratio)
    exit_station, n = isentrope.station(exit_p)
    fractions = n / n.sum()
    composition = {
        name: float(x)
        for name, x in sorted(
            zip(isentrope.gas.names, fractions, strict=True), key=lambda item: -item[1]
        )
        if x >= 1e-6
    }
    return ShiftingNozzle(
        throat=throat,
        exit=exit_station,
        area_ratio=area_ratio,
        c_star=isentrope.pc / throat.mass_flux,
        chamber_pressure=isentrope.pc,
        exit_mole_fractions=composition,
    )


def shifting_profile(
    equilibrium: EquilibriumResult,
    database: SpeciesDatabase,
    area_ratios: np.ndarray,
    supersonic: np.ndarray,
) -> dict[str, np.ndarray]:
    """Flow state at stations of known A/A*, subsonic or supersonic per station.

    The isentrope is tabulated in pressure and each station interpolated in
    ln(A/A*). Returns arrays ``pressure``, ``temperature``, ``mach`` and
    ``velocity``, as :func:`ensim.core.frozen_flow.frozen_profile` does.
    """
    area_ratios = np.asarray(area_ratios, dtype=float)
    supersonic = np.asarray(supersonic, dtype=bool)
    isentrope = _ShiftingIsentrope(equilibrium, database)
    throat_p = isentrope.throat_pressure()
    throat, _ = isentrope.station(throat_p)
    largest = float(np.max(area_ratios[supersonic], initial=1.0))
    exit_p = (
        isentrope.exit_pressure(throat_p, throat.mass_flux, largest * 1.02)
        if largest > 1.0
        else throat_p
    )

    out = {
        key: np.empty(area_ratios.shape) for key in ("pressure", "temperature", "mach", "velocity")
    }
    for branch, mask in ((False, ~supersonic), (True, supersonic)):
        if not mask.any():
            continue
        if branch:
            pressures = np.geomspace(throat_p, exit_p, 48)
        else:
            pressures = np.geomspace(0.99999 * isentrope.pc, throat_p, 32)
        stations = [isentrope.station(float(p))[0] for p in pressures]
        log_area = np.log(np.maximum([throat.mass_flux / s.mass_flux for s in stations], 1.0))
        order = np.argsort(log_area)
        wanted = np.log(np.maximum(area_ratios[mask], 1.0))
        for key, attribute in (
            ("pressure", "pressure"),
            ("temperature", "temperature"),
            ("mach", "mach"),
            ("velocity", "velocity"),
        ):
            values = np.array([getattr(s, attribute) for s in stations])
            out[key][mask] = np.interp(wanted, log_area[order], values[order])
    return out
