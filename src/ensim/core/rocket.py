"""
Rocket Component Definitions.

Defines the structural components of a rocket vehicle for
flight simulation and stability analysis.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ensim.core.constants import G0

DRAG_MODELS = ("constant", "geometry")
FIN_PROFILES = ("rounded", "square", "airfoil")


class NoseShape(Enum):
    """Nose cone shape types."""

    CONICAL = "conical"
    OGIVE = "ogive"
    ELLIPTICAL = "elliptical"
    PARABOLIC = "parabolic"
    HAACK = "haack"


# Volume of a solid nose divided by base area times length
_NOSE_VOLUME_FACTOR = {
    NoseShape.CONICAL: 1.0 / 3.0,
    NoseShape.OGIVE: 0.5,
    NoseShape.ELLIPTICAL: 2.0 / 3.0,
    NoseShape.PARABOLIC: 0.5,
    NoseShape.HAACK: 0.5,
}


@dataclass
class NoseCone:
    """
    Nose cone component.

    Attributes:
        shape: Aerodynamic shape type
        length: Total length (m)
        diameter: Base diameter (m)
        mass: Component mass (kg)
        material: Material name for reference
    """

    shape: NoseShape = NoseShape.OGIVE
    length: float = 0.3  # m
    diameter: float = 0.1  # m
    mass: float = 0.5  # kg
    material: str = "Fiberglass"

    @property
    def fineness_ratio(self) -> float:
        """Length to diameter ratio."""
        return self.length / self.diameter if self.diameter > 0 else 0

    @property
    def volume(self) -> float:
        """Enclosed volume, m³ (tangent ogive approximated by the paraboloid value)."""
        return _NOSE_VOLUME_FACTOR[self.shape] * np.pi * (self.diameter / 2) ** 2 * self.length

    @property
    def position_cg(self) -> float:
        """CG distance from the tip, m, for a thin shell of uniform thickness.

        Laid-up and printed noses are shells, so the surface centroid is the
        better estimate: 2/3 L for a cone, about 0.6 L for the rounder shapes.
        """
        if self.shape == NoseShape.CONICAL:
            return 2.0 / 3.0 * self.length
        return 0.6 * self.length


@dataclass
class BodyTube:
    """
    Cylindrical body tube component.

    Attributes:
        length: Tube length (m)
        diameter: Outer diameter (m)
        wall_thickness: Wall thickness (m)
        mass: Component mass (kg)
    """

    length: float = 1.0  # m
    diameter: float = 0.1  # m
    wall_thickness: float = 0.002  # m
    mass: float = 1.0  # kg
    material: str = "Fiberglass"

    @property
    def inner_diameter(self) -> float:
        """Inner diameter (m)."""
        return self.diameter - 2 * self.wall_thickness

    @property
    def cross_section_area(self) -> float:
        """Reference cross-section area (m²)."""
        return np.pi * (self.diameter / 2) ** 2

    @property
    def wetted_area(self) -> float:
        """External surface area (m²)."""
        return np.pi * self.diameter * self.length


@dataclass
class Fin:
    r"""
    Single fin definition (trapezoidal planform).

              Tip Chord
            ┌─────────┐
           /           \
          /             \  Span
         /               \
        └─────────────────┘
           Root Chord
    """

    root_chord: float = 0.15  # m
    tip_chord: float = 0.05  # m
    span: float = 0.08  # m (semi-span from body)
    sweep_angle: float = 30.0  # degrees (leading edge sweep)
    thickness: float = 0.003  # m
    profile: str = "rounded"  # edge shape for drag: rounded, square or airfoil

    @property
    def area(self) -> float:
        """Planform area of single fin (m²)."""
        return 0.5 * (self.root_chord + self.tip_chord) * self.span

    @property
    def mac(self) -> float:
        """Mean aerodynamic chord (m)."""
        cr, ct = self.root_chord, self.tip_chord
        return (2 / 3) * cr * (1 + ct / cr + (ct / cr) ** 2) / (1 + ct / cr)

    @property
    def aspect_ratio(self) -> float:
        """Fin aspect ratio."""
        return self.span**2 / self.area if self.area > 0 else 0


@dataclass
class FinSet:
    """
    Set of fins around the body.

    Attributes:
        fin: Single fin geometry
        count: Number of fins (typically 3 or 4)
        position: Distance from nose tip to fin root leading edge (m)
        mass: Total mass of all fins (kg)
    """

    fin: Fin = field(default_factory=Fin)
    count: int = 4
    position: float = 0.0  # Set dynamically
    mass: float = 0.3  # kg total
    material: str = "Plywood"

    @property
    def total_area(self) -> float:
        """Total planform area of all fins (m²)."""
        return self.fin.area * self.count


@dataclass
class EngineMount:
    """
    Engine mount and propellant configuration.

    Links the engine simulation results to the vehicle.
    """

    engine_mass_dry: float = 5.0  # kg (engine hardware)
    fuel_mass: float = 10.0  # kg
    oxidizer_mass: float = 50.0  # kg (at O/F ~ 5)
    tank_length: float = 0.5  # m (combined tank length)
    position: float = 0.0  # Distance from nose to engine CG

    # Engine performance (filled from simulation)
    thrust_vac: float = 0.0  # N
    isp_vac: float = 0.0  # s
    mass_flow_rate: float = 0.0  # kg/s
    burn_time: float = 0.0  # s

    @property
    def propellant_mass(self) -> float:
        """Total propellant mass (kg)."""
        return self.fuel_mass + self.oxidizer_mass

    @property
    def total_mass(self) -> float:
        """Total mass including propellant (kg)."""
        return self.engine_mass_dry + self.propellant_mass


@dataclass
class Rocket:
    """
    Complete rocket vehicle definition.

    Combines all components and provides aggregate properties.
    """

    name: str = "EnSim Rocket"
    nose: NoseCone = field(default_factory=NoseCone)
    body: BodyTube = field(default_factory=BodyTube)
    fins: FinSet = field(default_factory=FinSet)
    engine: EngineMount = field(default_factory=EngineMount)
    axial_drag_coefficient: float = 0.45
    # "constant" uses the coefficient above at every speed; "geometry" builds
    # the drag up from the shape against Mach and Reynolds number
    drag_model: str = "constant"
    surface_roughness: float = 20e-6  # m, roughness height for the geometry model

    def __post_init__(self):
        """Calculate component positions after init."""
        self._update_positions()

    def _update_positions(self):
        """Update component positions based on geometry."""
        # Fins at bottom of body tube
        body_end = self.nose.length + self.body.length
        self.fins.position = body_end - self.fins.fin.root_chord

        # Engine at very bottom
        self.engine.position = body_end - self.engine.tank_length / 2

    @property
    def total_length(self) -> float:
        """Total rocket length (m)."""
        return self.nose.length + self.body.length

    @property
    def reference_diameter(self) -> float:
        """Reference diameter for aerodynamics (m)."""
        return self.body.diameter

    @property
    def reference_area(self) -> float:
        """Reference area for aerodynamics (m²)."""
        return np.pi * (self.reference_diameter / 2) ** 2

    @property
    def dry_mass(self) -> float:
        """Total dry mass without propellant (kg)."""
        return self.nose.mass + self.body.mass + self.fins.mass + self.engine.engine_mass_dry

    @property
    def wet_mass(self) -> float:
        """Total mass with full propellant (kg)."""
        return self.dry_mass + self.engine.propellant_mass

    def propellant_at_time(self, t: float) -> float:
        """Propellant left at time t after ignition, kg.

        Uses ``engine.mass_flow_rate`` and ``engine.burn_time`` when they are
        set. Without a burn definition the tanks are reported full, which is
        the liftoff configuration stability checks need.
        """
        full = self.engine.propellant_mass
        if t <= 0.0 or self.engine.mass_flow_rate <= 0.0:
            return full
        if self.engine.burn_time > 0.0 and t >= self.engine.burn_time:
            return max(0.0, full - self.engine.mass_flow_rate * self.engine.burn_time)
        return max(0.0, full - self.engine.mass_flow_rate * t)

    def get_mass_at_time(self, t: float) -> float:
        """Total mass at time t after ignition, kg."""
        return self.get_mass_from_propellant(self.propellant_at_time(t))

    def get_cg_at_time(self, t: float) -> float:
        """CG position from the nose tip at time t after ignition, m."""
        return self.get_cg_from_propellant(self.propellant_at_time(t))

    @property
    def initial_propellant_mass(self) -> float:
        """Propellant loaded at liftoff, kg (initial value of state[13])."""
        return self.engine.propellant_mass

    def get_mass_from_propellant(self, m_prop: float) -> float:
        """Total mass for a given remaining propellant mass, kg."""
        return self.dry_mass + max(0.0, m_prop)

    def get_cg_from_propellant(self, m_prop: float) -> float:
        """CG position from the nose tip for a given remaining propellant mass, m.

        The propellant is lumped at ``engine.position`` (the tank centre).
        """
        m_prop = max(0.0, m_prop)
        x_body = self.nose.length + self.body.length / 2
        x_fins = self.fins.position + self.fins.fin.root_chord / 2
        moment = (
            self.nose.mass * self.nose.position_cg
            + self.body.mass * x_body
            + self.fins.mass * x_fins
            + (self.engine.engine_mass_dry + m_prop) * self.engine.position
        )
        total_mass = self.dry_mass + m_prop
        if total_mass <= 0.0:
            raise ValueError("Rocket mass must be positive")
        return moment / total_mass


@dataclass
class Booster:
    """A stage that fires before the vehicle above it and is dropped when spent.

    A booster is a cylinder of the vehicle's own diameter that continues the
    airframe downward, with its own fins, tanks and engine. Several boosters
    are stacked in firing order: the first one listed is at the bottom.

    Attributes:
        name: Used in the event names of a flight.
        body: Airframe section. Its diameter must equal the vehicle's.
        fins: Fin set at the aft end; ``count`` 0 for none.
        engine: Engine mass, tank length and propellant load.
        thrust_vac: Vacuum thrust, N.
        isp_vac: Vacuum specific impulse, s.
        burn_time: Burn duration, s. ``None`` burns until the tanks are empty;
            the engine also stops when they are.
        exit_area: Nozzle exit area, m^2, for the back-pressure loss.
        nozzle_exit_pressure: Nozzle exit pressure, Pa, for the regime label.
        separation_delay: Coast between this booster's burnout and its
            separation, s.
        ignition_delay: Coast between the separation and the ignition of the
            stage above, s.
        stack_drag_coefficient: Drag coefficient of the whole vehicle while
            this booster is attached, for the constant drag model.
        descent_drag_area: Drag area Cd*A of the dropped booster, m^2.
            ``None`` uses :attr:`tumbling_drag_area`.
    """

    name: str = "Booster"
    body: BodyTube = field(default_factory=BodyTube)
    fins: FinSet = field(default_factory=FinSet)
    engine: EngineMount = field(default_factory=EngineMount)
    thrust_vac: float = 0.0
    isp_vac: float = 0.0
    burn_time: float | None = None
    exit_area: float = 0.0
    nozzle_exit_pressure: float | None = None
    separation_delay: float = 0.0
    ignition_delay: float = 0.0
    stack_drag_coefficient: float = 0.5
    descent_drag_area: float | None = None

    @property
    def dry_mass(self) -> float:
        """Mass without propellant, kg. Fins count only when there are any."""
        fins = self.fins.mass if self.fins.count > 0 else 0.0
        return self.body.mass + fins + self.engine.engine_mass_dry

    @property
    def wet_mass(self) -> float:
        """Mass with full tanks, kg."""
        return self.dry_mass + self.engine.propellant_mass

    @property
    def mass_flow_rate(self) -> float:
        """Propellant flow at full thrust, kg/s."""
        return self.thrust_vac / (self.isp_vac * G0)

    @property
    def burn_duration(self) -> float:
        """Time the engine actually runs, s: the commanded time or until the tanks are empty."""
        until_empty = self.engine.propellant_mass / self.mass_flow_rate
        return until_empty if self.burn_time is None else min(self.burn_time, until_empty)

    @property
    def tumbling_drag_area(self) -> float:
        """Estimated drag area Cd*A of the dropped booster, m^2.

        A cylinder tumbling end over end: the cross-flow drag coefficient of a
        circular cylinder, 1.2, on the side area averaged over a turn, 2/pi of
        length times diameter. The end faces are left out.
        """
        return 1.2 * (2.0 / np.pi) * self.body.length * self.body.diameter

    def moment(self, station: float, propellant: float) -> float:
        """First moment of mass about the nose tip, kg m.

        Args:
            station: Distance from the nose tip to the forward end of the booster, m.
            propellant: Propellant in its tanks, kg.
        """
        end = station + self.body.length
        moment = self.body.mass * (station + 0.5 * self.body.length)
        if self.fins.count > 0:
            moment += self.fins.mass * (end - 0.5 * self.fins.fin.root_chord)
        return moment + (self.engine.engine_mass_dry + propellant) * (
            end - 0.5 * self.engine.tank_length
        )


def stack_stations(rocket: Rocket, boosters: Sequence[Booster]) -> list[float]:
    """Distance from the nose tip to the forward end of each booster, m.

    ``boosters`` are in firing order, so the last one sits directly below the
    vehicle and the first one is at the bottom.
    """
    stations = []
    station = rocket.total_length
    for booster in reversed(boosters):
        stations.append(station)
        station += booster.body.length
    return stations[::-1]


def check_stack(rocket: Rocket, boosters: Sequence[Booster]) -> None:
    """Raise ``ValueError`` when the boosters cannot fly below ``rocket``."""
    for booster in boosters:
        name = booster.name
        if (
            abs(booster.body.diameter - rocket.reference_diameter)
            > 1e-9 * rocket.reference_diameter
        ):
            raise ValueError(
                f"{name} must have the vehicle's diameter of {rocket.reference_diameter:g} m; "
                "stages of different diameter are not modelled"
            )
        if booster.body.length <= 0.0 or booster.body.mass < 0.0:
            raise ValueError(f"{name} needs a positive length and a mass that is not negative")
        if booster.fins.count < 0 or booster.fins.mass < 0.0:
            raise ValueError(f"{name} has an invalid fin count or fin mass")
        if booster.engine.engine_mass_dry < 0.0 or booster.dry_mass <= 0.0:
            raise ValueError(f"{name} needs a positive dry mass")
        if not booster.engine.propellant_mass > 0.0:
            raise ValueError(f"{name} carries no propellant")
        if not 0.0 < booster.engine.tank_length <= booster.body.length:
            raise ValueError(f"The tank of {name} must be shorter than its body")
        if not (booster.thrust_vac > 0.0 and booster.isp_vac > 0.0):
            raise ValueError(f"{name} needs a thrust and a specific impulse above zero")
        if not (np.isfinite(booster.thrust_vac) and np.isfinite(booster.isp_vac)):
            raise ValueError(f"{name} has a thrust or specific impulse that is not finite")
        if booster.burn_time is not None and not booster.burn_time > 0.0:
            raise ValueError(f"The burn time of {name} must be above zero")
        if booster.exit_area < 0.0 or booster.exit_area > rocket.reference_area * 4.0:
            raise ValueError(f"The nozzle exit area of {name} is out of range")
        if not (booster.separation_delay >= 0.0 and booster.ignition_delay >= 0.0):
            raise ValueError(f"The delays of {name} cannot be negative")
        if not (np.isfinite(booster.separation_delay) and np.isfinite(booster.ignition_delay)):
            raise ValueError(f"The delays of {name} must be finite")
        if not booster.stack_drag_coefficient >= 0.0:
            raise ValueError(f"The drag coefficient with {name} attached cannot be negative")
        if booster.descent_drag_area is not None and not booster.descent_drag_area > 0.0:
            raise ValueError(f"The descent drag area of {name} must be above zero")


def stack_mass(rocket: Rocket, boosters: Sequence[Booster]) -> tuple[float, float, float, float]:
    """Mass properties of the vehicle with ``boosters`` attached and the first one firing.

    Returns:
        The mass without the firing booster's propellant (kg), its first
        moment about the nose tip (kg m), the station of the firing booster's
        tank centre (m) and the total length (m). The vehicle above and the
        boosters that have not fired yet are full.
    """
    mass = rocket.wet_mass
    moment = rocket.wet_mass * rocket.get_cg_from_propellant(rocket.initial_propellant_mass)
    stations = stack_stations(rocket, boosters)
    for index, (booster, station) in enumerate(zip(boosters, stations, strict=True)):
        propellant = 0.0 if index == 0 else booster.engine.propellant_mass
        mass += booster.dry_mass + propellant
        moment += booster.moment(station, propellant)
    firing = boosters[0]
    length = stations[0] + firing.body.length
    return mass, moment, length - 0.5 * firing.engine.tank_length, length


def stack_cg(rocket: Rocket, boosters: Sequence[Booster], full: bool = True) -> float:
    """Centre of gravity from the nose tip, m, with the firing booster full or empty."""
    if not boosters:
        return rocket.get_cg_from_propellant(rocket.initial_propellant_mass if full else 0.0)
    mass, moment, tank, _ = stack_mass(rocket, boosters)
    propellant = boosters[0].engine.propellant_mass if full else 0.0
    return (moment + propellant * tank) / (mass + propellant)


def create_default_rocket() -> Rocket:
    """A small liquid-propellant sounding rocket, 9 kg at liftoff.

    The tank holds 3.2 kg of LOX/kerosene at O/F 3 in 0.45 m of a 0.12 m
    airframe, and the static margin is about 1.4 calibers with full tanks.
    """
    return Rocket(
        name="Default Rocket",
        nose=NoseCone(shape=NoseShape.OGIVE, length=0.45, diameter=0.12, mass=0.7),
        body=BodyTube(length=1.8, diameter=0.12, mass=2.5),
        fins=FinSet(
            fin=Fin(root_chord=0.26, tip_chord=0.10, span=0.16, sweep_angle=35.0), count=4, mass=0.6
        ),
        engine=EngineMount(engine_mass_dry=2.0, fuel_mass=0.8, oxidizer_mass=2.4, tank_length=0.45),
    )
