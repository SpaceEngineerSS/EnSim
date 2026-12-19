"""Coolant properties against temperature and pressure, from packaged tables.

The tables come from reference equations of state (see
``scripts/generate_coolant_tables.py``) and cover liquid hydrogen, liquid
oxygen, liquid methane, water and RP-1; RP-1 is n-dodecane scaled to RP-1 at
room temperature. A coolant without a table keeps the constant properties of
:data:`ensim.core.cooling.COOLANT_DATABASE`.

Each table has two blocks of isobars on one temperature grid. Above the
critical pressure the fluid is single-phase at every temperature. Below it the
table holds the liquid only, up to its boiling point, which is stored with it.
Values between grid points are linear in temperature and in the logarithm of
pressure.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .types import CalculationError

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "coolants"


@dataclass(frozen=True)
class CoolantState:
    """Properties of a coolant at one temperature and pressure, SI units."""

    temperature: float  # K
    pressure: float  # Pa
    density: float  # kg/m^3
    specific_heat: float  # J/(kg K), at constant pressure
    thermal_conductivity: float  # W/(m K)
    dynamic_viscosity: float  # Pa s
    enthalpy: float  # J/kg, on the table's own reference
    sound_speed: float  # m/s


class CoolantTable:
    """Properties of one coolant over temperature and pressure.

    Attributes:
        name: Coolant key, as in :class:`~ensim.core.cooling.CoolantType`.
        source: Where the numbers come from.
        critical_temperature: K.
        critical_pressure: Pa.
        temperatures: Temperature grid, K.
    """

    def __init__(
        self,
        name: str,
        source: str,
        temperatures: np.ndarray,
        pressures_below: np.ndarray,
        pressures_above: np.ndarray,
        below: np.ndarray,
        above: np.ndarray,
        boiling: np.ndarray,
        critical: tuple[float, float],
    ):
        self.name = name
        self.source = source
        self.temperatures = np.asarray(temperatures, dtype=np.float64)
        self.critical_temperature = float(critical[0])
        self.critical_pressure = float(critical[1])
        self._blocks = (
            (np.log(pressures_below), np.asarray(below, dtype=np.float64)),
            (np.log(pressures_above), np.asarray(above, dtype=np.float64)),
        )
        self._boiling = np.asarray(boiling, dtype=np.float64)

    @classmethod
    def load(cls, path: Path | str) -> CoolantTable:
        path = Path(path)
        with np.load(path) as data:
            return cls(
                name=path.stem.upper(),
                source=str(data["source"]),
                temperatures=data["temperatures"],
                pressures_below=data["pressures_below"],
                pressures_above=data["pressures_above"],
                below=data["below"],
                above=data["above"],
                boiling=data["boiling"],
                critical=(float(data["critical"][0]), float(data["critical"][1])),
            )

    @property
    def temperature_range(self) -> tuple[float, float]:
        return float(self.temperatures[0]), float(self.temperatures[-1])

    @property
    def pressure_range(self) -> tuple[float, float]:
        return float(np.exp(self._blocks[0][0][0])), float(np.exp(self._blocks[1][0][-1]))

    def _isobar(self, pressure: float) -> np.ndarray:
        """Every property along the temperature grid at ``pressure``."""
        if not pressure > 0.0 or not np.isfinite(pressure):
            raise CalculationError("The coolant pressure must be positive")
        log_p, block = self._blocks[0 if pressure < self.critical_pressure else 1]
        # Outside the tabulated pressures the nearest isobar is used
        x = min(max(np.log(pressure), log_p[0]), log_p[-1])
        j = min(int(np.searchsorted(log_p, x, side="right")) - 1, log_p.size - 2)
        weight = (x - log_p[j]) / (log_p[j + 1] - log_p[j])
        return block[:, j, :] + weight * (block[:, j + 1, :] - block[:, j, :])

    def saturation_temperature(self, pressure: float) -> float | None:
        """Boiling point at ``pressure``, K; ``None`` at or above the critical pressure."""
        if pressure >= self.critical_pressure:
            return None
        log_p = self._blocks[0][0]
        return float(np.interp(np.log(pressure), log_p, self._boiling))

    def state(self, temperature: float, pressure: float) -> CoolantState:
        """Properties at a temperature and pressure.

        Below the critical pressure the liquid is returned, also above its
        boiling point, where it is the saturated liquid.

        Raises:
            CalculationError: The temperature is outside the table, or the
                state is below the melting line.
        """
        grid = self.temperatures
        if not grid[0] <= temperature <= grid[-1]:
            raise CalculationError(
                f"The coolant temperature {temperature:.1f} K is outside the property table "
                f"of {self.name} ({grid[0]:.0f} to {grid[-1]:.0f} K)"
            )
        rows = self._isobar(pressure)
        i = min(int(np.searchsorted(grid, temperature, side="right")) - 1, grid.size - 2)
        weight = (temperature - grid[i]) / (grid[i + 1] - grid[i])
        values = rows[:, i] + weight * (rows[:, i + 1] - rows[:, i])
        if not np.all(np.isfinite(values)):
            raise CalculationError(
                f"{self.name} has no liquid state at {temperature:.1f} K and "
                f"{pressure / 1e5:.1f} bar (below the melting line)"
            )
        return CoolantState(temperature, pressure, *(float(value) for value in values))

    def temperature_at(self, enthalpy: float, pressure: float) -> float:
        """Temperature at which the coolant has ``enthalpy`` at ``pressure``, K.

        Below the critical pressure the boiling point is returned for any
        enthalpy above that of the saturated liquid.

        Raises:
            CalculationError: The enthalpy is outside the table at this pressure.
        """
        row = self._isobar(pressure)[4]
        grid = self.temperatures
        valid = np.isfinite(row)
        boiling = self.saturation_temperature(pressure)
        if boiling is None:
            row, grid = row[valid], grid[valid]
        else:
            # The liquid branch ends at the boiling point, between two grid points
            limit = self.state(boiling, pressure).enthalpy
            if enthalpy >= limit:
                return boiling
            valid &= grid < boiling
            row, grid = np.append(row[valid], limit), np.append(grid[valid], boiling)
        if row.size < 2 or not row[0] <= enthalpy <= row[-1]:
            end = "heats beyond" if row.size >= 2 and enthalpy > row[-1] else "is colder than"
            edge = self.temperatures[-1] if end == "heats beyond" else self.temperatures[0]
            raise CalculationError(
                f"The coolant {end} {edge:.0f} K, the end of the property table of "
                f"{self.name}, at {pressure / 1e5:.1f} bar"
            )
        return float(np.interp(enthalpy, row, grid))


@cache
def coolant_table(name: str) -> CoolantTable | None:
    """The packaged table of a coolant by its key, or ``None`` if it has none."""
    path = _DATA_DIR / f"{name.lower()}.npz"
    return CoolantTable.load(path) if path.is_file() else None
