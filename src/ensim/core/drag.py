"""Zero-lift drag of the vehicle from its geometry, against Mach and Reynolds number.

A component build-up after Barrowman, in the form collected by Niskanen for
OpenRocket ("OpenRocket technical documentation", 2013, section 3.4 and
appendix B; equation numbers below refer to it):

* skin friction of a fully turbulent boundary layer with a roughness limit
  and compressibility corrections, eqs. (3.78)-(3.85);
* nose pressure and wave drag: the conical formulae of Hoerner for cones and
  tangent ogives, eqs. (B.4)-(B.8), and for the elliptical, parabolic and
  LD-Haack shapes the free-flight measurements at fineness ratio 3 of Stoney
  (NASA TR R-100, 1961) carried to other fineness ratios with eq. (B.9);
* fin leading- and trailing-edge drag, eqs. (3.89)-(3.93);
* base drag, eq. (3.94), reduced while the engine fills part of the base.

Launch guides and other protrusions are not included, and neither is the
change of axial force with angle of attack.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numba import njit

from ensim.core.mission import atmosphere_properties
from ensim.core.rocket import FIN_PROFILES, Booster, NoseShape, Rocket

MACH_STEP = 0.02
MACH_MAX = 5.0
MACH_GRID = np.linspace(0.0, MACH_MAX, round(MACH_MAX / MACH_STEP) + 1)

_GAMMA = 1.4
# numpy 2 renamed trapz to trapezoid
_trapezoid = getattr(np, "trapezoid", None) or np.trapz
_HEADER = 3  # friction area ratio, length, relative roughness

# Roughness heights of common finishes, m (Hoerner, Fluid-Dynamic Drag, p. 5-3)
SURFACE_FINISHES = {
    "Polished": 0.5e-6,
    "Smooth paint": 5e-6,
    "Ordinary paint": 20e-6,
    "Rough paint": 200e-6,
    "Unfinished": 500e-6,
}

# Pressure drag coefficient at fineness ratio 3, per nose frontal area, against
# Mach number. Free-flight data of Stoney, NASA TR R-100 (1961), as tabulated
# in OpenRocket. Zero below the first point where that point is zero.
_STONEY = {
    NoseShape.ELLIPTICAL: (
        (1.2, 1.25, 1.3, 1.4, 1.6, 2.0, 2.4),
        (0.110, 0.128, 0.140, 0.148, 0.152, 0.159, 0.162),
    ),
    NoseShape.PARABOLIC: (
        (0.95, 0.975, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7),
        (0.0, 0.016, 0.041, 0.092, 0.109, 0.119, 0.113, 0.108),
    ),
    NoseShape.HAACK: (
        (0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.6, 2.0, 3.0),
        (0.0, 0.010, 0.027, 0.055, 0.070, 0.081, 0.095, 0.097, 0.091, 0.083),
    ),
}


def stagnation_cd(mach: np.ndarray | float) -> np.ndarray:
    """Front pressure drag of a blunt cylinder, eqs. (B.1) and (B.2)."""
    m = np.asarray(mach, dtype=np.float64)
    safe = np.maximum(m, 1.0)
    below = 1.0 + m**2 / 4.0 + m**4 / 40.0
    above = 1.84 - 0.76 / safe**2 + 0.166 / safe**4 + 0.035 / safe**6
    return 0.85 * np.where(m < 1.0, below, above)


def base_cd(mach: np.ndarray | float) -> np.ndarray:
    """Base drag coefficient per base area, eq. (3.94)."""
    m = np.asarray(mach, dtype=np.float64)
    return np.where(m < 1.0, 0.12 + 0.13 * m**2, 0.25 / np.maximum(m, 1.0))


def rounded_edge_cd(mach: np.ndarray | float) -> np.ndarray:
    """Drag of a rounded leading edge square to the flow, eq. (3.89)."""
    m = np.asarray(mach, dtype=np.float64)
    low = (1.0 - np.minimum(m, 0.9) ** 2) ** -0.417 - 1.0
    middle = 1.0 - 1.785 * (m - 0.9)
    safe = np.maximum(m, 1.0)
    high = 1.214 - 0.502 / safe**2 + 0.1095 / safe**4
    return np.where(m < 0.9, low, np.where(m < 1.0, middle, high))


def _cone_curve(fineness: float, mach: np.ndarray) -> np.ndarray:
    """Pressure drag of a cone from Mach 1 up, eqs. (B.4)-(B.6); NaN below Mach 1."""
    sin_e = 1.0 / np.sqrt(1.0 + 4.0 * fineness**2)

    def supersonic(m):
        return 2.1 * sin_e**2 + 0.5 * sin_e / np.sqrt(m**2 - 1.0)

    # Cubic through the sonic value and slope and the supersonic value and slope at 1.3
    m0, m1 = 1.0, 1.3
    y0 = sin_e
    d0 = 4.0 / (_GAMMA + 1.0) * (1.0 - 0.5 * y0)
    y1 = supersonic(m1)
    d1 = -0.5 * sin_e * m1 / (m1**2 - 1.0) ** 1.5
    width = m1 - m0
    s = np.clip((mach - m0) / width, 0.0, 1.0)
    cubic = (
        (2 * s**3 - 3 * s**2 + 1) * y0
        + (s**3 - 2 * s**2 + s) * width * d0
        + (-2 * s**3 + 3 * s**2) * y1
        + (s**3 - s**2) * width * d1
    )
    curve = np.where(mach <= m1, cubic, supersonic(np.maximum(mach, m1)))
    return np.where(mach < m0, np.nan, curve)


def nose_pressure_cd(shape: NoseShape, fineness: float, mach: np.ndarray | float) -> np.ndarray:
    """Pressure and wave drag coefficient of a nose, per its frontal area.

    Args:
        shape: Nose shape.
        fineness: Length over base diameter.
        mach: Mach numbers.
    """
    if fineness <= 0.0:
        raise ValueError("The nose fineness ratio must be positive")
    mach = np.atleast_1d(np.asarray(mach, dtype=np.float64))
    grid = MACH_GRID
    if shape in (NoseShape.CONICAL, NoseShape.OGIVE):
        # A tangent ogive follows the cone of the same length and diameter: the
        # shape factor of eq. (B.8) is one for it
        start = 1.0
        curve = _cone_curve(fineness, grid)
        slope = 4.0 / (_GAMMA + 1.0) * (1.0 - 0.5 * curve[grid >= start][0])
        # Only the cone meets the body at an angle, eq. (3.86)
        low_speed = 0.8 / (1.0 + 4.0 * fineness**2) if shape == NoseShape.CONICAL else 0.0
    else:
        points, values = _STONEY[shape]
        points = np.asarray(points)
        blunt = stagnation_cd(points)
        # Eq. (B.9): from fineness ratio 3 towards the blunt cylinder at zero
        scaled = blunt * (np.asarray(values) / blunt) ** (np.log(fineness + 1.0) / np.log(4.0))
        start = float(points[0])
        curve = np.where(grid < start, np.nan, np.interp(grid, points, scaled))
        slope = (np.interp(start + 0.01, points, scaled) - scaled[0]) / 0.01
        low_speed = 0.0
    first = float(curve[grid >= start - 1e-12][0])
    below = grid < start - 1e-12
    if first - low_speed > 1e-3 and slope > 1e-2:
        # Eq. (3.87): a M^b + c, matching value and slope where the data begin
        exponent = start * slope / (first - low_speed)
        factor = (first - low_speed) / start**exponent
        curve = np.where(below, factor * grid**exponent + low_speed, curve)
    else:
        curve = np.where(below, min(first, low_speed), curve)
    return np.interp(mach, grid, curve)


def nose_profile(shape: NoseShape, xi: np.ndarray) -> np.ndarray:
    """Radius over base radius at the fraction ``xi`` of the nose length from the tip."""
    xi = np.asarray(xi, dtype=np.float64)
    if shape == NoseShape.CONICAL:
        return xi
    if shape == NoseShape.ELLIPTICAL:
        return np.sqrt(np.clip(1.0 - (1.0 - xi) ** 2, 0.0, None))
    if shape == NoseShape.PARABOLIC:
        return 2.0 * xi - xi**2
    if shape == NoseShape.HAACK:
        theta = np.arccos(np.clip(1.0 - 2.0 * xi, -1.0, 1.0))
        return np.sqrt(np.clip((theta - 0.5 * np.sin(2.0 * theta)) / np.pi, 0.0, None))
    raise ValueError(f"No profile for {shape}")


def nose_wetted_area(shape: NoseShape, length: float, diameter: float) -> float:
    """Outer surface area of a nose, m²."""
    radius = 0.5 * diameter
    if shape == NoseShape.CONICAL:
        return float(np.pi * radius * np.hypot(radius, length))
    if shape == NoseShape.OGIVE:
        # Tangent ogive: an arc of radius rho about a centre below the base
        rho = (radius**2 + length**2) / (2.0 * radius)
        x = np.linspace(0.0, length, 2001)
        r = np.sqrt(rho**2 - (length - x) ** 2) + radius - rho
        return float(2.0 * np.pi * rho * _trapezoid(r / np.sqrt(rho**2 - (length - x) ** 2), x))
    # Cosine spacing resolves the blunt tips
    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 4001)))
    x = xi * length
    r = radius * nose_profile(shape, xi)
    return float(np.pi * np.sum((r[1:] + r[:-1]) * np.hypot(np.diff(x), np.diff(r))))


@njit(cache=True)
def skin_friction_coefficient(reynolds: float, mach: float, relative_roughness: float) -> float:
    """Skin friction of a turbulent boundary layer, per wetted area.

    Eqs. (3.78)-(3.84). The surface counts as roughness-limited where the
    rough-wall value exceeds the smooth-wall one, which is the crossing that
    the critical Reynolds number of eq. (3.79) approximates; taking the
    larger of the two keeps the coefficient continuous. The subsonic and
    supersonic compressibility corrections do not meet at Mach 1; they are
    blended between Mach 0.9 and 1.1.

    Args:
        reynolds: Reynolds number on the vehicle length.
        mach: Mach number.
        relative_roughness: Roughness height over vehicle length.
    """
    # Below a Reynolds number of 1e4 the value at 1e4 is kept
    smooth = 1.0 / (1.50 * np.log(max(reynolds, 1.0e4)) - 5.6) ** 2
    rough = 0.0
    if relative_roughness > 0.0:
        rough = 0.032 * relative_roughness**0.2
    limited = rough > smooth
    incompressible = rough if limited else smooth

    subsonic = incompressible * (1.0 - 0.1 * mach * mach)
    if mach <= 0.9:
        return subsonic
    turbulent = smooth / (1.0 + 0.15 * mach * mach) ** 0.58
    supersonic = turbulent
    if limited:
        supersonic = max(rough / (1.0 + 0.18 * mach * mach), turbulent)
    if mach >= 1.1:
        return supersonic
    weight = (mach - 0.9) / 0.2
    return (1.0 - weight) * subsonic + weight * supersonic


@njit(cache=True)
def air_viscosity(temperature: float) -> float:
    """Dynamic viscosity of air by Sutherland's law, Pa s."""
    return 1.458e-6 * temperature**1.5 / (temperature + 110.4)


@njit(cache=True)
def buildup_drag_coefficient(
    table: np.ndarray,
    mach: float,
    speed: float,
    density: float,
    temperature: float,
    base_fraction: float,
) -> float:
    """Drag coefficient from a packed build-up table; see :meth:`DragBuildup.packed`.

    Args:
        table: Friction area ratio, length and relative roughness, then
            (pressure, base) coefficient pairs on the uniform Mach grid.
        mach: Mach number.
        speed: Airspeed, m/s.
        density: Air density, kg/m³.
        temperature: Air temperature, K.
        base_fraction: Part of the base that feels base drag, 0 to 1.
    """
    reynolds = density * speed * table[1] / air_viscosity(temperature)
    friction = table[0] * skin_friction_coefficient(reynolds, mach, table[2])
    points = (table.size - _HEADER) // 2
    position = min(max(mach, 0.0) / MACH_STEP, points - 1.0)
    index = min(int(position), points - 2)
    weight = position - index
    row = _HEADER + 2 * index
    pressure = table[row] + weight * (table[row + 2] - table[row])
    base = table[row + 1] + weight * (table[row + 3] - table[row + 1])
    return friction + pressure + base_fraction * base


@dataclass(frozen=True)
class DragBuildup:
    """Drag components of one vehicle, ready to evaluate at any flight condition.

    All coefficients refer to the body cross-section.

    Attributes:
        friction_area_ratio: Wetted areas with their form factors over the
            reference area, eq. (3.85); multiplies the skin friction coefficient.
        length: Vehicle length for the Reynolds number, m.
        relative_roughness: Surface roughness height over length.
        mach: Mach grid of the tabulated components.
        nose: Nose pressure and wave drag.
        fins: Fin leading- and trailing-edge drag.
        base: Base drag with the engine off.
        reference_area: Body cross-section, m².
    """

    friction_area_ratio: float
    length: float
    relative_roughness: float
    mach: np.ndarray
    nose: np.ndarray
    fins: np.ndarray
    base: np.ndarray
    reference_area: float

    @classmethod
    def from_rocket(cls, rocket: Rocket, boosters: Sequence[Booster] = ()) -> DragBuildup:
        """Build-up of ``rocket``, with ``boosters`` attached below it if any.

        A booster lengthens the body, which adds wetted area and lowers the
        friction coefficient through the Reynolds number, and adds its fins.
        """
        nose, body = rocket.nose, rocket.body
        diameter = rocket.reference_diameter
        area = rocket.reference_area
        length = rocket.total_length + sum(booster.body.length for booster in boosters)
        if diameter <= 0.0 or length <= 0.0 or nose.length <= 0.0:
            raise ValueError("The drag build-up needs a nose, a length and a diameter")
        if rocket.surface_roughness < 0.0:
            raise ValueError("Surface roughness cannot be negative")
        fin_sets = [rocket.fins] + [booster.fins for booster in boosters if booster.fins.count > 0]
        for fins in fin_sets:
            if fins.fin.profile not in FIN_PROFILES:
                raise ValueError(f"Fin profile must be one of {', '.join(FIN_PROFILES)}")

        wetted_body = nose_wetted_area(nose.shape, nose.length, nose.diameter) + body.wetted_area
        for booster in boosters:
            wetted_body += booster.body.wetted_area
        wetted_fins = 0.0
        for fins in fin_sets:
            chord = fins.fin.mac
            thickness_factor = 1.0 + 2.0 * fins.fin.thickness / chord if chord > 0.0 else 1.0
            wetted_fins += thickness_factor * (2.0 * fins.total_area)
        friction_area_ratio = ((1.0 + diameter / (2.0 * length)) * wetted_body + wetted_fins) / area

        mach = MACH_GRID
        nose_cd = nose_pressure_cd(nose.shape, nose.fineness_ratio, mach) * (
            (nose.diameter / diameter) ** 2
        )
        base = base_cd(mach)
        fins_cd = np.zeros(mach.size)
        for fins in fin_sets:
            if fins.fin.profile == "square":
                leading, trailing = stagnation_cd(mach), base
            elif fins.fin.profile == "rounded":
                leading, trailing = rounded_edge_cd(mach), 0.5 * base
            else:
                leading, trailing = rounded_edge_cd(mach), 0.0 * base
            # Cross-flow principle for a swept leading edge, eq. (3.91)
            leading = leading * np.cos(np.radians(fins.fin.sweep_angle)) ** 2
            frontal = fins.count * fins.fin.thickness * fins.fin.span
            fins_cd = fins_cd + (leading + trailing) * frontal / area

        return cls(
            friction_area_ratio=float(friction_area_ratio),
            length=float(length),
            relative_roughness=float(rocket.surface_roughness / length),
            mach=mach,
            nose=nose_cd,
            fins=fins_cd,
            base=base,
            reference_area=float(area),
        )

    def packed(self) -> np.ndarray:
        """The build-up as one vector for :func:`buildup_drag_coefficient`."""
        table = np.empty(_HEADER + 2 * self.mach.size)
        table[0] = self.friction_area_ratio
        table[1] = self.length
        table[2] = self.relative_roughness
        table[_HEADER::2] = self.nose + self.fins
        table[_HEADER + 1 :: 2] = self.base
        return table

    def base_fraction(self, exit_area: float) -> float:
        """Part of the base left for base drag while a nozzle of ``exit_area`` fires."""
        return float(min(1.0, max(0.0, 1.0 - exit_area / self.reference_area)))

    def components(
        self, mach: float, altitude: float = 0.0, exit_area: float | None = None
    ) -> dict[str, float]:
        """Drag coefficient by source at a Mach number and altitude.

        Args:
            mach: Mach number.
            altitude: Altitude above sea level, m, for the Reynolds number.
            exit_area: Nozzle exit area, m², for a burning engine; ``None``
                for coasting flight.
        """
        temperature, _, density, sound_speed = atmosphere_properties(altitude)
        reynolds = density * mach * sound_speed * self.length / air_viscosity(temperature)
        friction = self.friction_area_ratio * skin_friction_coefficient(
            reynolds, mach, self.relative_roughness
        )
        fraction = 1.0 if exit_area is None else self.base_fraction(exit_area)
        parts = {
            "friction": float(friction),
            "nose": float(np.interp(mach, self.mach, self.nose)),
            "fins": float(np.interp(mach, self.mach, self.fins)),
            "base": fraction * float(np.interp(mach, self.mach, self.base)),
        }
        parts["total"] = sum(parts.values())
        return parts

    def coefficient(
        self, mach: float, altitude: float = 0.0, exit_area: float | None = None
    ) -> float:
        """Total zero-lift drag coefficient; see :meth:`components`."""
        return self.components(mach, altitude, exit_area)["total"]


def drag_curve(
    rocket: Rocket,
    mach: np.ndarray,
    altitude: float = 0.0,
    exit_area: float | None = None,
) -> np.ndarray:
    """Drag coefficient of ``rocket`` at each Mach number, as the flight would use it.

    For ``rocket.drag_model == "constant"`` this is the vehicle's own
    coefficient at every Mach number.
    """
    mach = np.atleast_1d(np.asarray(mach, dtype=np.float64))
    if rocket.drag_model == "constant":
        return np.full(mach.shape, rocket.axial_drag_coefficient)
    buildup = DragBuildup.from_rocket(rocket)
    return np.array([buildup.coefficient(float(m), altitude, exit_area) for m in mach])
