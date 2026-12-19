"""Tabulate coolant properties against temperature and pressure.

Writes ``src/ensim/data/coolants/<coolant>.npz`` from the reference equations
of state and transport correlations in CoolProp, which EnSim does not depend
on at run time. Run it in an environment that has CoolProp:

    pip install CoolProp
    python scripts/generate_coolant_tables.py

Each table has two blocks of isobars, below and above the critical pressure,
on one temperature grid. Below the critical pressure only the liquid is kept:
from the boiling point upward the cells hold the saturated liquid, and the
boiling point itself is stored, because the cooling model stops there.

RP-1 is a mixture without an open reference equation of state. Its table is
n-dodecane, the usual single-component surrogate, with every property scaled
so that it equals EnSim's RP-1 value at 293.15 K and one atmosphere. The
table therefore gives RP-1 the temperature and pressure dependence of
n-dodecane, and n-dodecane's critical point.

The script ends by comparing the tables with CoolProp at random states and
prints the errors of the interpolation.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "src" / "ensim" / "data" / "coolants"
sys.path.insert(0, str(ROOT / "src"))

# Coolant key, CoolProp fluid, lowest and highest temperature of the table in K
FLUIDS = (
    ("LH2", "ParaHydrogen", 14.0, 800.0),
    ("LOX", "Oxygen", 55.0, 700.0),
    ("LCH4", "Methane", 91.0, 620.0),
    ("WATER", "Water", 274.0, 1000.0),
    ("RP1", "n-Dodecane", 264.0, 695.0),
)
PRESSURE_LOW = 0.5e5
PRESSURE_HIGH = 600e5
SUBCRITICAL_ISOBARS = 12
SUPERCRITICAL_ISOBARS = 28
FINE_POINTS = 130  # up to 1.6 times the critical temperature
COARSE_POINTS = 60  # from there to the top, in equal ratios
# Density, cp, conductivity, viscosity, enthalpy and speed of sound
PROPERTIES = ("D", "C", "L", "V", "H", "A")
# EnSim's RP-1 at 293.15 K and 1 atm: density, cp, conductivity, viscosity
RP1_REFERENCE = (820.0, 2010.0, 0.13, 1.5e-3)


def temperature_grid(low: float, high: float, critical: float) -> np.ndarray:
    knee = 1.6 * critical
    if knee >= high:
        return np.linspace(low, high, FINE_POINTS)
    fine = np.linspace(low, knee, FINE_POINTS)
    coarse = np.geomspace(knee, high, COARSE_POINTS + 1)[1:]
    return np.concatenate([fine, coarse])


def tabulate(props, fluid: str, temperatures: np.ndarray, pressures: np.ndarray, liquid: bool):
    """Property blocks of shape (properties, isobars, temperatures) and the boiling points."""
    block = np.full((len(PROPERTIES), pressures.size, temperatures.size), np.nan)
    boiling = np.full(pressures.size, np.nan)
    for j, pressure in enumerate(pressures):
        saturated = None
        if liquid:
            boiling[j] = props("T", "P", pressure, "Q", 0, fluid)
            saturated = [props(name, "P", pressure, "Q", 0, fluid) for name in PROPERTIES]
        for i, temperature in enumerate(temperatures):
            if liquid and temperature >= boiling[j]:
                block[:, j, i] = saturated
                continue
            # Below the melting line CoolProp has no state: the cell stays empty
            with contextlib.suppress(ValueError):
                block[:, j, i] = [
                    props(name, "T", temperature, "P", pressure, fluid) for name in PROPERTIES
                ]
    return block, boiling


def main() -> int:
    import CoolProp
    from CoolProp.CoolProp import PropsSI as props

    from ensim.core.coolant_properties import CoolantTable
    from ensim.core.types import CalculationError

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for key, fluid, low, high in FLUIDS:
        critical_t = props("Tcrit", fluid)
        critical_p = props("pcrit", fluid)
        temperatures = temperature_grid(low, high, critical_t)
        below = np.geomspace(PRESSURE_LOW, 0.999 * critical_p, SUBCRITICAL_ISOBARS)
        above = np.geomspace(1.001 * critical_p, PRESSURE_HIGH, SUPERCRITICAL_ISOBARS)
        liquid, boiling = tabulate(props, fluid, temperatures, below, True)
        dense, _ = tabulate(props, fluid, temperatures, above, False)
        scale = np.ones(len(PROPERTIES))
        source = f"{fluid}, CoolProp {CoolProp.__version__}"
        if key == "RP1":
            at = [props(name, "T", 293.15, "P", 101325.0, fluid) for name in PROPERTIES[:4]]
            scale[:4] = np.array(RP1_REFERENCE) / np.array(at)
            scale[4] = scale[1]  # enthalpy follows the heat capacity; sound speed is kept
            source += ", scaled to RP-1 at 293.15 K"
        liquid *= scale[:, None, None]
        dense *= scale[:, None, None]
        path = OUTPUT / f"{key.lower()}.npz"
        np.savez_compressed(
            path,
            temperatures=temperatures,
            pressures_below=below,
            pressures_above=above,
            below=liquid.astype(np.float32),
            above=dense.astype(np.float32),
            boiling=boiling,
            critical=np.array([critical_t, critical_p]),
            source=np.array(source),
        )

        # Interpolation error at random states, away from the critical point
        table = CoolantTable.load(path)
        errors = []
        while len(errors) < 3000:
            temperature = rng.uniform(low, high)
            pressure = float(np.exp(rng.uniform(np.log(PRESSURE_LOW), np.log(PRESSURE_HIGH))))
            if abs(pressure / critical_p - 1.0) < 0.1 and abs(temperature / critical_t - 1.0) < 0.1:
                continue
            if pressure < critical_p and temperature >= table.saturation_temperature(pressure) - 1:
                continue
            try:
                exact = np.array(
                    [props(name, "T", temperature, "P", pressure, fluid) for name in PROPERTIES[:4]]
                )
                state = table.state(temperature, pressure)
            except (ValueError, CalculationError):
                continue  # below the melting line
            fitted = np.array(
                [
                    state.density,
                    state.specific_heat,
                    state.thermal_conductivity,
                    state.dynamic_viscosity,
                ]
            )
            errors.append(np.abs(fitted / (exact * scale[:4]) - 1.0))
        errors = np.array(errors)
        print(
            f"{key:6s} {path.stat().st_size / 1024:6.0f} KiB  Tc {critical_t:7.2f} K  "
            f"pc {critical_p / 1e5:6.2f} bar  median/99th percentile error, %: "
            + "  ".join(
                f"{name} {100 * np.median(errors[:, k]):.3f}/"
                f"{100 * np.percentile(errors[:, k], 99):.2f}"
                for k, name in enumerate(("rho", "cp", "k", "mu"))
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
