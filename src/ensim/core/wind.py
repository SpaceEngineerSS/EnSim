"""Measured wind profiles: speed and direction against height above the ground."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_LEVELS = 500


@dataclass(frozen=True)
class WindProfile:
    """Wind at a set of heights, as a sounding or a forecast gives it.

    Between levels the east and north components are interpolated linearly,
    which turns the wind smoothly through a direction change. Below the lowest
    level and above the highest the wind keeps the value of that level.

    Attributes:
        height: Heights above the ground, m, increasing.
        speed: Wind speed at each height, m/s.
        direction: Direction the wind blows from at each height, degrees
            clockwise from north.
    """

    height: np.ndarray
    speed: np.ndarray
    direction: np.ndarray

    def __post_init__(self) -> None:
        arrays = []
        for name in ("height", "speed", "direction"):
            values = np.atleast_1d(np.asarray(getattr(self, name), dtype=np.float64))
            if values.ndim != 1:
                raise ValueError(f"Wind profile {name} must be a list of numbers")
            arrays.append(values)
            object.__setattr__(self, name, values)
        height, speed, direction = arrays
        if not height.size == speed.size == direction.size:
            raise ValueError("Wind profile columns have different lengths")
        if height.size == 0:
            raise ValueError("A wind profile needs at least one level")
        if height.size > MAX_LEVELS:
            raise ValueError(f"A wind profile can have at most {MAX_LEVELS} levels")
        if not (np.isfinite(height).all() and np.isfinite(speed).all()):
            raise ValueError("Wind profile heights and speeds must be finite numbers")
        if not np.isfinite(direction).all():
            raise ValueError("Wind profile directions must be finite numbers")
        if height[0] < 0.0 or np.any(np.diff(height) <= 0.0):
            raise ValueError("Wind profile heights must be non-negative and increasing")
        if np.any(speed < 0.0):
            raise ValueError("Wind speeds cannot be negative")

    @classmethod
    def from_rows(cls, rows: Iterable[Sequence[float]]) -> WindProfile:
        """Build a profile from ``(height, speed, direction)`` rows."""
        data = [tuple(row) for row in rows]
        if any(len(row) != 3 for row in data):
            raise ValueError("Each wind profile row needs height, speed and direction")
        if not data:
            raise ValueError("A wind profile needs at least one level")
        columns = np.asarray(data, dtype=np.float64)
        return cls(columns[:, 0], columns[:, 1], columns[:, 2])

    @classmethod
    def from_text(cls, text: str) -> WindProfile:
        """Parse a table of height (m), speed (m/s) and direction (deg from).

        Columns may be separated by commas, semicolons, tabs or spaces. Empty
        lines and lines starting with ``#`` are skipped, and so is a first
        line of column titles.
        """
        rows: list[tuple[float, float, float]] = []
        seen_data = False
        for number, raw in enumerate(text.splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = [field for field in re.split(r"[,;\s]+", line) if field]
            try:
                values = [float(field) for field in fields]
            except ValueError:
                if not seen_data and not rows:
                    seen_data = True  # column titles
                    continue
                raise ValueError(
                    f"Line {number} of the wind profile is not numeric: {line}"
                ) from None
            seen_data = True
            if len(values) != 3:
                raise ValueError(
                    f"Line {number} of the wind profile has {len(values)} values; "
                    "it needs height, speed and direction"
                )
            rows.append((values[0], values[1], values[2]))
        return cls.from_rows(rows)

    @classmethod
    def from_csv(cls, path: Path | str) -> WindProfile:
        """Read a profile from a text or CSV file; see :meth:`from_text`."""
        return cls.from_text(Path(path).read_text(encoding="utf-8-sig"))

    def rows(self) -> list[list[float]]:
        """``[height, speed, direction]`` rows, for project files."""
        return [
            [float(h), float(s), float(d)]
            for h, s, d in zip(self.height, self.speed, self.direction, strict=True)
        ]

    def scaled(self, speed_factor: float = 1.0, rotation_deg: float = 0.0) -> WindProfile:
        """The same profile with every speed multiplied and every direction turned."""
        if not np.isfinite(speed_factor) or speed_factor < 0.0:
            raise ValueError("The wind speed factor cannot be negative")
        return WindProfile(
            self.height, self.speed * speed_factor, (self.direction + rotation_deg) % 360.0
        )

    def components(self) -> tuple[np.ndarray, np.ndarray]:
        """East and north components of the air's motion at each level, m/s."""
        toward = np.radians(self.direction + 180.0)
        return self.speed * np.sin(toward), self.speed * np.cos(toward)

    def table(self) -> np.ndarray:
        """Height, east and north columns as the flight kernel reads them."""
        east, north = self.components()
        return np.column_stack((self.height, east, north))

    def at(self, height: float) -> tuple[float, float]:
        """Speed (m/s) and direction (deg from) at a height above the ground."""
        east, north = self.components()
        e = float(np.interp(height, self.height, east))
        n = float(np.interp(height, self.height, north))
        return float(np.hypot(e, n)), float(np.degrees(np.arctan2(-e, -n)) % 360.0)
