"""
Reading and writing ``.ensim`` project files.

A project is JSON with five sections: ``meta``, ``engine``, ``rocket``,
``recovery``, ``environment`` and an optional ``results`` cache. A staged
vehicle adds a ``boosters`` list. Files written
by EnSim 1.x (flat engine keys) and 3.x load unchanged; missing fields take
their defaults and unknown fields are ignored with a log message, so newer
files still open in older versions.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from ensim.core.propellants import (
    BUILTIN,
    LEGACY_NAMES,
    PROPELLANTS,
    propellant_from_record,
    propellant_record,
    register_propellant,
)
from ensim.core.recovery import DeployTrigger, Parachute
from ensim.core.rocket import (
    DRAG_MODELS,
    FIN_PROFILES,
    BodyTube,
    Booster,
    EngineMount,
    Fin,
    FinSet,
    NoseCone,
    NoseShape,
    Rocket,
)
from ensim.core.types import NOZZLE_FLOWS
from ensim.core.wind import WindProfile

logger = logging.getLogger(__name__)

FORMAT_VERSION = "4.0"
FILE_EXTENSION = ".ensim"


class ProjectFileError(Exception):
    """A project file could not be read or written. The message is user-facing."""


@dataclass
class EngineData:
    """Engine inputs."""

    fuel: str = "LH2"
    oxidizer: str = "LOX"
    of_ratio: float = 6.0
    chamber_pressure_bar: float = 68.0
    throat_area_cm2: float = 100.0
    expansion_ratio: float = 50.0
    ambient_pressure_bar: float = 0.0
    eta_cstar: float = 0.97
    eta_cf: float = 0.98
    alpha_deg: float = 15.0
    nozzle_flow: str = "frozen"  # or "shifting": equilibrium down the nozzle
    contraction_ratio: float = 4.0  # chamber to throat area
    characteristic_length: float = 1.0  # L*, m


@dataclass
class RocketData:
    """Airframe and propellant load. Defaults match :func:`create_default_rocket`."""

    name: str = "My Rocket"
    nose_shape: str = "ogive"
    nose_length: float = 0.45
    nose_diameter: float = 0.12
    nose_mass: float = 0.7
    nose_material: str = "fiberglass"
    body_length: float = 1.8
    body_diameter: float = 0.12
    body_mass: float = 2.5
    body_material: str = "fiberglass"
    axial_drag_coefficient: float = 0.45
    drag_model: str = "constant"  # or "geometry": built up from the shape against Mach
    surface_roughness_um: float = 20.0  # roughness height for the geometry drag model
    fin_count: int = 4
    fin_root_chord: float = 0.26
    fin_tip_chord: float = 0.10
    fin_span: float = 0.16
    fin_sweep_angle: float = 35.0
    fin_thickness: float = 0.003
    fin_profile: str = "rounded"  # edges, for drag: rounded, square or airfoil
    fin_mass: float = 0.6
    fin_material: str = "plywood"
    engine_mass_dry: float = 2.0
    tank_length: float = 0.45
    fuel_mass: float = 0.8
    oxidizer_mass: float = 2.4


@dataclass
class BoosterData:
    """One stage below the vehicle, of the vehicle's diameter. See :class:`Booster`."""

    name: str = "Booster"
    body_length: float = 1.2
    body_mass: float = 1.8
    fin_count: int = 4  # 0 for none
    fin_root_chord: float = 0.30
    fin_tip_chord: float = 0.12
    fin_span: float = 0.20
    fin_sweep_angle: float = 35.0
    fin_thickness: float = 0.003
    fin_profile: str = "rounded"
    fin_mass: float = 0.8
    engine_mass_dry: float = 2.5
    tank_length: float = 0.8
    propellant_mass: float = 6.0
    thrust_vac: float = 1500.0  # N
    isp_vac: float = 240.0  # s
    burn_time: float = 0.0  # s; 0 burns until the tanks are empty
    exit_diameter: float = 0.06  # m, nozzle exit
    separation_delay: float = 0.5  # s from burnout to separation
    ignition_delay: float = 1.0  # s from separation to ignition of the stage above
    stack_drag_coefficient: float = 0.5  # whole vehicle with this booster, constant model
    descent_drag_area: float = 0.0  # m2, Cd*A of the dropped booster; 0 estimates it


MAX_BOOSTERS = 6


@dataclass
class RecoveryData:
    """Parachutes."""

    dual_deploy: bool = False
    main_diameter: float = 1.0
    main_cd: float = 1.5
    main_deploy_altitude: float = 200.0
    drogue_diameter: float = 0.3
    drogue_cd: float = 1.2


@dataclass
class EnvironmentData:
    """Launch site and weather."""

    wind_speed: float = 0.0
    wind_direction: float = 0.0
    # Measured profile as [height m, speed m/s, direction deg] rows; when it is
    # not empty it replaces the surface wind above
    wind_profile: list[list[float]] = field(default_factory=list)
    rail_length: float = 1.5
    launch_altitude: float = 0.0
    launch_angle: float = 85.0  # elevation above the horizon, deg
    launch_azimuth: float = 0.0  # deg clockwise from north
    use_wgs84: bool = False
    latitude: float = 0.0  # deg
    longitude: float = 0.0  # deg


@dataclass
class ProjectData:
    """Everything stored in one project file."""

    version: str = FORMAT_VERSION
    created: str = ""
    modified: str = ""
    engine: EngineData = field(default_factory=EngineData)
    rocket: RocketData = field(default_factory=RocketData)
    # Stages below the vehicle in firing order: the first one is at the bottom
    boosters: list[BoosterData] = field(default_factory=list)
    recovery: RecoveryData = field(default_factory=RecoveryData)
    environment: EnvironmentData = field(default_factory=EnvironmentData)
    last_isp_vacuum: float | None = None
    last_thrust: float | None = None
    last_apogee: float | None = None


T = TypeVar("T")


def _ambient_from_label(label: str) -> float:
    """3.x stored the ambient choice as text such as 'Sea Level (1.01 bar)'."""
    match = re.search(r"\(([\d.]+)\s*bar\)", label)
    return float(match.group(1)) if match else 0.0


def _major_version(text: str) -> int:
    match = re.match(r"\s*(\d+)", text)
    return int(match.group(1)) if match else 1


# Physical limits of the numbers in a project file: (lowest, highest, lowest itself allowed).
# Anything not listed only has to be a finite number.
_POSITIVE = (0.0, math.inf, False)
_NOT_NEGATIVE = (0.0, math.inf, True)
_LIMITS: dict[str, tuple[float, float, bool]] = {
    "engine.of_ratio": _POSITIVE,
    "engine.chamber_pressure_bar": _POSITIVE,
    "engine.throat_area_cm2": _POSITIVE,
    "engine.expansion_ratio": (1.0, math.inf, False),
    "engine.ambient_pressure_bar": _NOT_NEGATIVE,
    "engine.eta_cstar": (0.0, 1.0, False),
    "engine.eta_cf": (0.0, 1.0, False),
    "engine.alpha_deg": (0.0, 89.0, True),
    "engine.contraction_ratio": (1.0, math.inf, False),
    "engine.characteristic_length": _POSITIVE,
    "rocket.nose_length": _POSITIVE,
    "rocket.nose_diameter": _POSITIVE,
    "rocket.nose_mass": _NOT_NEGATIVE,
    "rocket.body_length": _POSITIVE,
    "rocket.body_diameter": _POSITIVE,
    "rocket.body_mass": _NOT_NEGATIVE,
    "rocket.axial_drag_coefficient": _NOT_NEGATIVE,
    "rocket.fin_count": (0.0, 64.0, True),
    "rocket.fin_root_chord": _POSITIVE,
    "rocket.fin_tip_chord": _NOT_NEGATIVE,
    "rocket.fin_span": _POSITIVE,
    "rocket.fin_sweep_angle": (-89.0, 89.0, True),
    "rocket.fin_thickness": _POSITIVE,
    "rocket.surface_roughness_um": (0.0, 5000.0, True),
    "rocket.fin_mass": _NOT_NEGATIVE,
    "rocket.engine_mass_dry": _NOT_NEGATIVE,
    "rocket.tank_length": _POSITIVE,
    "rocket.fuel_mass": _NOT_NEGATIVE,
    "rocket.oxidizer_mass": _NOT_NEGATIVE,
    "boosters.body_length": _POSITIVE,
    "boosters.body_mass": _NOT_NEGATIVE,
    "boosters.fin_count": (0.0, 64.0, True),
    "boosters.fin_root_chord": _POSITIVE,
    "boosters.fin_tip_chord": _NOT_NEGATIVE,
    "boosters.fin_span": _POSITIVE,
    "boosters.fin_sweep_angle": (-89.0, 89.0, True),
    "boosters.fin_thickness": _POSITIVE,
    "boosters.fin_mass": _NOT_NEGATIVE,
    "boosters.engine_mass_dry": _NOT_NEGATIVE,
    "boosters.tank_length": _POSITIVE,
    "boosters.propellant_mass": _POSITIVE,
    "boosters.thrust_vac": _POSITIVE,
    "boosters.isp_vac": _POSITIVE,
    "boosters.burn_time": _NOT_NEGATIVE,
    "boosters.exit_diameter": _NOT_NEGATIVE,
    "boosters.separation_delay": _NOT_NEGATIVE,
    "boosters.ignition_delay": _NOT_NEGATIVE,
    "boosters.stack_drag_coefficient": _NOT_NEGATIVE,
    "boosters.descent_drag_area": _NOT_NEGATIVE,
    "recovery.main_diameter": _NOT_NEGATIVE,
    "recovery.main_cd": _NOT_NEGATIVE,
    "recovery.main_deploy_altitude": _NOT_NEGATIVE,
    "recovery.drogue_diameter": _NOT_NEGATIVE,
    "recovery.drogue_cd": _NOT_NEGATIVE,
    "environment.wind_speed": _NOT_NEGATIVE,
    "environment.rail_length": _NOT_NEGATIVE,
    "environment.launch_altitude": (-500.0, math.inf, True),
    "environment.launch_angle": (0.0, 90.0, False),
    "environment.latitude": (-90.0, 90.0, True),
    "environment.longitude": (-180.0, 180.0, True),
}


def _checked(section: str, key: str, value: Any, default: Any, limits: str = "") -> Any:
    """``value`` as the type of ``default``, or a :class:`ProjectFileError` that names the field.

    ``limits`` names the section whose limits apply when it is not ``section``
    itself, as for the entries of a list.
    """
    where = f"{section}.{key}"
    if isinstance(default, list):
        return _wind_rows(where, value)
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ProjectFileError(f"{where} must be true or false, not {value!r}")
        return value
    if isinstance(default, str):
        if not isinstance(value, str) or not value.strip():
            raise ProjectFileError(f"{where} must be a non-empty text, not {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProjectFileError(f"{where} must be a number, not {value!r}")
    if not math.isfinite(value):
        raise ProjectFileError(f"{where} must be a finite number")
    low, high, low_allowed = _LIMITS.get(f"{limits or section}.{key}", (-math.inf, math.inf, True))
    if value < low or value > high or (value == low and not low_allowed):
        if high == math.inf:
            wanted = f"{'at least' if low_allowed else 'greater than'} {low:g}"
        else:
            wanted = f"between {low:g} and {high:g}" + ("" if low_allowed else f", above {low:g}")
        raise ProjectFileError(f"{where} must be {wanted}; the file has {value:g}")
    if isinstance(default, int):
        if float(value) != int(value):
            raise ProjectFileError(f"{where} must be a whole number; the file has {value:g}")
        return int(value)
    return float(value)


def _wind_rows(where: str, value: Any) -> list[list[float]]:
    """A wind table from a project file, checked as a whole."""
    if not isinstance(value, list):
        raise ProjectFileError(f"{where} must be a list of [height, speed, direction] rows")
    if not value:
        return []
    for row in value:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in row)
        ):
            raise ProjectFileError(
                f"{where} rows must be three numbers: height, speed and direction; "
                f"the file has {row!r}"
            )
    try:
        return WindProfile.from_rows(value).rows()
    except ValueError as error:
        raise ProjectFileError(f"{where}: {error}") from None


def _optional_number(value: Any) -> float | None:
    """Cached results are a convenience: anything that is not a finite number is dropped."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _section(cls: type[T], values: Any, name: str, limits: str = "") -> T:
    """Build a section dataclass, ignoring unknown keys and keeping defaults for missing ones.

    Every value is checked for its type and physical range, so a damaged or
    hand-edited file is refused when it is opened and not somewhere inside a
    calculation.
    """
    if values is None:
        return cls()
    if not isinstance(values, dict):
        raise ProjectFileError(f"Section '{name}' must be an object")
    defaults = cls()
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        logger.info("Ignoring unknown %s fields: %s", name, ", ".join(unknown))
    return cls(
        **{
            key: _checked(name, key, values[key], getattr(defaults, key), limits)
            for key in values
            if key in known
        }
    )


class ProjectManager:
    """Holds the open project and its file path."""

    FILE_EXTENSION = FILE_EXTENSION

    def __init__(self) -> None:
        self.current_path: Path | None = None
        self.data = ProjectData()
        self._modified = False

    @property
    def is_modified(self) -> bool:
        return self._modified

    @property
    def project_name(self) -> str:
        return self.current_path.stem if self.current_path else "Untitled"

    def mark_modified(self) -> None:
        self._modified = True

    def new_project(self) -> ProjectData:
        now = datetime.now().isoformat(timespec="seconds")
        self.current_path = None
        self.data = ProjectData(created=now, modified=now)
        self._modified = False
        return self.data

    def to_dict(self) -> dict[str, Any]:
        # A project carries the definitions of the custom propellants it burns
        custom = [
            propellant_record(PROPELLANTS[key])
            for key in dict.fromkeys(
                (self.data.engine.fuel.upper(), self.data.engine.oxidizer.upper())
            )
            if key in PROPELLANTS and key not in BUILTIN
        ]
        return {
            **({"propellants": custom} if custom else {}),
            "meta": {
                "version": FORMAT_VERSION,
                "created": self.data.created,
                "modified": self.data.modified,
            },
            "engine": asdict(self.data.engine),
            "rocket": asdict(self.data.rocket),
            # Written only for a staged vehicle, so other files stay as they were
            **(
                {"boosters": [asdict(booster) for booster in self.data.boosters]}
                if self.data.boosters
                else {}
            ),
            "recovery": asdict(self.data.recovery),
            "environment": asdict(self.data.environment),
            "results": {
                "isp_vacuum": self.data.last_isp_vacuum,
                "thrust": self.data.last_thrust,
                "apogee": self.data.last_apogee,
            },
        }

    def save(self, path: Path | str | None = None) -> Path:
        """Write the project and return the path written.

        Raises:
            ProjectFileError: No path is known or the file cannot be written.
        """
        target = Path(path) if path is not None else self.current_path
        if target is None:
            raise ProjectFileError("Choose a file name before saving")
        if not target.suffix:
            target = target.with_suffix(FILE_EXTENSION)

        self.data.modified = datetime.now().isoformat(timespec="seconds")
        if not self.data.created:
            self.data.created = self.data.modified
        try:
            # Written beside the target and moved over it, so a crash or a full
            # disk in the middle leaves the previous file whole
            temporary = target.with_name(target.name + ".tmp")
            temporary.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
            os.replace(temporary, target)
        except OSError as error:
            raise ProjectFileError(
                f"Could not write {target}: {error.strerror or error}"
            ) from error
        self.current_path = target
        self.data.version = FORMAT_VERSION
        self._modified = False
        return target

    def load(self, path: Path | str) -> ProjectData:
        """Read a project file.

        Raises:
            ProjectFileError: The file cannot be read or is not a valid project.
        """
        path = Path(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ProjectFileError(f"Could not read {path}: {error.strerror or error}") from error
        except json.JSONDecodeError as error:
            raise ProjectFileError(f"{path.name} is not a valid project file") from error
        if not isinstance(raw, dict):
            raise ProjectFileError(f"{path.name} is not a valid project file")

        meta = raw.get("meta") or {}
        if not isinstance(meta, dict):
            raise ProjectFileError("Section 'meta' must be an object")
        data = ProjectData(
            version=str(meta.get("version", "1.0")),
            created=str(meta.get("created", "")),
            modified=str(meta.get("modified", "")),
        )
        if "engine" not in raw and "fuel" in raw:
            # EnSim 1.x wrote the engine inputs at the top level
            data.engine = _section(EngineData, raw, "engine")
            data.last_isp_vacuum = _optional_number(raw.get("isp_vacuum"))
            data.last_thrust = _optional_number(raw.get("thrust"))
        else:
            if not isinstance(raw.get("engine") or {}, dict):
                raise ProjectFileError("Section 'engine' must be an object")
            engine = dict(raw.get("engine") or {})
            if "ambient" in engine and "ambient_pressure_bar" not in engine:
                engine["ambient_pressure_bar"] = _ambient_from_label(str(engine.pop("ambient")))
            data.engine = _section(EngineData, engine, "engine")
            data.rocket = _section(RocketData, raw.get("rocket"), "rocket")
            data.recovery = _section(RecoveryData, raw.get("recovery"), "recovery")
            boosters = raw.get("boosters") or []
            if not isinstance(boosters, list) or len(boosters) > MAX_BOOSTERS:
                raise ProjectFileError(
                    f"Section 'boosters' must be a list of at most {MAX_BOOSTERS} stages"
                )
            for index, values in enumerate(boosters):
                if not isinstance(values, dict):
                    raise ProjectFileError(f"boosters[{index}] must be an object")
                booster = _section(BoosterData, values, f"boosters[{index}]", "boosters")
                if booster.fin_profile not in FIN_PROFILES:
                    raise ProjectFileError(
                        f"boosters[{index}].fin_profile must be one of "
                        f"{', '.join(FIN_PROFILES)}; the file has '{booster.fin_profile}'"
                    )
                if booster.tank_length > booster.body_length:
                    raise ProjectFileError(
                        f"boosters[{index}].tank_length must not exceed its body_length"
                    )
                data.boosters.append(booster)
            data.environment = _section(EnvironmentData, raw.get("environment"), "environment")
            results = raw.get("results") or {}
            if not isinstance(results, dict):
                results = {}
            data.last_isp_vacuum = _optional_number(results.get("isp_vacuum"))
            data.last_thrust = _optional_number(results.get("thrust"))
            data.last_apogee = _optional_number(results.get("apogee"))

        records = raw.get("propellants") or []
        if not isinstance(records, list):
            raise ProjectFileError("Section 'propellants' must be a list")
        for record in records:
            try:
                register_propellant(propellant_from_record(record))
            except ValueError as error:
                raise ProjectFileError(f"propellants: {error}") from None

        try:
            NoseShape(data.rocket.nose_shape.lower())
        except ValueError:
            choices = ", ".join(shape.value for shape in NoseShape)
            raise ProjectFileError(
                f"rocket.nose_shape must be one of {choices}; the file has "
                f"'{data.rocket.nose_shape}'"
            ) from None
        for section, key, allowed in (
            ("engine", "nozzle_flow", NOZZLE_FLOWS),
            ("rocket", "drag_model", DRAG_MODELS),
            ("rocket", "fin_profile", FIN_PROFILES),
        ):
            value = getattr(getattr(data, section), key)
            if value not in allowed:
                raise ProjectFileError(
                    f"{section}.{key} must be one of {', '.join(allowed)}; the file has '{value}'"
                )

        if _major_version(data.version) < 4:
            # 3.x and older treated every reactant as a 298 K gas under these names
            data.engine.fuel = LEGACY_NAMES.get(data.engine.fuel, data.engine.fuel)
            data.engine.oxidizer = LEGACY_NAMES.get(data.engine.oxidizer, data.engine.oxidizer)

        self.data = data
        self.current_path = path
        self._modified = False
        return data

    def update_inputs(
        self,
        fuel: str,
        oxidizer: str,
        of_ratio: float,
        chamber_pressure_bar: float,
        throat_area_cm2: float,
        expansion_ratio: float,
        ambient_pressure_bar: float,
    ) -> None:
        """Set the main engine inputs."""
        engine = self.data.engine
        engine.fuel = fuel
        engine.oxidizer = oxidizer
        engine.of_ratio = of_ratio
        engine.chamber_pressure_bar = chamber_pressure_bar
        engine.throat_area_cm2 = throat_area_cm2
        engine.expansion_ratio = expansion_ratio
        engine.ambient_pressure_bar = ambient_pressure_bar
        self._modified = True

    def update_from_ui(
        self,
        engine_params: dict,
        rocket_params: dict,
        recovery_params: dict,
        environment_params: dict,
    ) -> None:
        """Copy matching keys from the UI dictionaries into the project."""
        for section, values in (
            (self.data.engine, engine_params),
            (self.data.rocket, rocket_params),
            (self.data.recovery, recovery_params),
            (self.data.environment, environment_params),
        ):
            names = {f.name for f in fields(section)}
            for key, value in values.items():
                if key in names:
                    setattr(section, key, value)
        self._modified = True

    def build_rocket(self) -> Rocket:
        """Rocket described by the project."""
        rd = self.data.rocket
        try:
            nose_shape = NoseShape(rd.nose_shape.lower())
        except ValueError as error:
            choices = ", ".join(shape.value for shape in NoseShape)
            raise ProjectFileError(
                f"Unknown nose shape '{rd.nose_shape}'. Use one of: {choices}"
            ) from error
        return Rocket(
            name=rd.name,
            axial_drag_coefficient=rd.axial_drag_coefficient,
            drag_model=rd.drag_model,
            surface_roughness=rd.surface_roughness_um * 1e-6,
            nose=NoseCone(
                shape=nose_shape,
                length=rd.nose_length,
                diameter=rd.nose_diameter,
                mass=rd.nose_mass,
                material=rd.nose_material,
            ),
            body=BodyTube(
                length=rd.body_length,
                diameter=rd.body_diameter,
                mass=rd.body_mass,
                material=rd.body_material,
            ),
            fins=FinSet(
                fin=Fin(
                    root_chord=rd.fin_root_chord,
                    tip_chord=rd.fin_tip_chord,
                    span=rd.fin_span,
                    sweep_angle=rd.fin_sweep_angle,
                    thickness=rd.fin_thickness,
                    profile=rd.fin_profile,
                ),
                count=rd.fin_count,
                mass=rd.fin_mass,
                material=rd.fin_material,
            ),
            engine=EngineMount(
                engine_mass_dry=rd.engine_mass_dry,
                fuel_mass=rd.fuel_mass,
                oxidizer_mass=rd.oxidizer_mass,
                tank_length=rd.tank_length,
            ),
        )

    def build_boosters(self) -> list[Booster]:
        """Stages below the vehicle, in firing order."""
        return build_boosters(self.data)

    def build_recovery(self) -> tuple[Parachute, Parachute | None]:
        """Main parachute and, with dual deployment, the drogue."""
        rec = self.data.recovery
        main = Parachute(
            name="Main",
            diameter=rec.main_diameter,
            cd=rec.main_cd,
            deploy_trigger=DeployTrigger.AT_ALTITUDE
            if rec.dual_deploy
            else DeployTrigger.AT_APOGEE,
            deploy_altitude=rec.main_deploy_altitude,
        )
        drogue = None
        if rec.dual_deploy:
            drogue = Parachute(
                name="Drogue",
                diameter=rec.drogue_diameter,
                cd=rec.drogue_cd,
                deploy_trigger=DeployTrigger.AT_APOGEE,
            )
        return main, drogue


def build_boosters(data: ProjectData) -> list[Booster]:
    """The boosters of a project as flight objects, with the vehicle's diameter."""
    diameter = data.rocket.body_diameter
    boosters = []
    for bd in data.boosters:
        boosters.append(
            Booster(
                name=bd.name,
                body=BodyTube(length=bd.body_length, diameter=diameter, mass=bd.body_mass),
                fins=FinSet(
                    fin=Fin(
                        root_chord=bd.fin_root_chord,
                        tip_chord=bd.fin_tip_chord,
                        span=bd.fin_span,
                        sweep_angle=bd.fin_sweep_angle,
                        thickness=bd.fin_thickness,
                        profile=bd.fin_profile,
                    ),
                    count=bd.fin_count,
                    mass=bd.fin_mass,
                ),
                engine=EngineMount(
                    engine_mass_dry=bd.engine_mass_dry,
                    fuel_mass=bd.propellant_mass,
                    oxidizer_mass=0.0,
                    tank_length=bd.tank_length,
                ),
                thrust_vac=bd.thrust_vac,
                isp_vac=bd.isp_vac,
                burn_time=bd.burn_time if bd.burn_time > 0.0 else None,
                exit_area=math.pi * (0.5 * bd.exit_diameter) ** 2,
                separation_delay=bd.separation_delay,
                ignition_delay=bd.ignition_delay,
                stack_drag_coefficient=bd.stack_drag_coefficient,
                descent_drag_area=bd.descent_drag_area if bd.descent_drag_area > 0.0 else None,
            )
        )
    return boosters


def flight_arguments(data: ProjectData, rocket: Rocket, result: Any) -> dict[str, Any]:
    """Keyword arguments for ``simulate_flight_6dof`` from a project and its engine result.

    The desktop application and ``ensim run --flight`` both fly a project
    through this function, so they cannot drift apart. ``result`` is an
    :class:`~ensim.core.engine.EngineResult` computed with a throat area.
    """
    vacuum = result.vacuum
    if vacuum.mass_flow_rate is None or result.effective_exit_area is None:
        raise ValueError("A flight needs an engine result with a throat area")
    environment = data.environment
    recovery = data.recovery
    return {
        "rocket": rocket,
        "thrust_vac": vacuum.thrust,
        "isp_vac": vacuum.isp,
        "burn_time": rocket.engine.propellant_mass / vacuum.mass_flow_rate,
        "exit_area": result.effective_exit_area,
        "nozzle_exit_pressure": vacuum.exit_pressure,
        "launch_angle_deg": environment.launch_angle,
        "launch_azimuth_deg": environment.launch_azimuth,
        "rail_length": environment.rail_length,
        "wind_speed": environment.wind_speed,
        "wind_direction_deg": environment.wind_direction,
        "wind_profile": environment.wind_profile or None,
        "use_wgs84": environment.use_wgs84,
        "launch_latitude_deg": environment.latitude,
        "launch_longitude_deg": environment.longitude,
        "launch_altitude_m": environment.launch_altitude,
        "chute_diameter": recovery.main_diameter,
        "chute_cd": recovery.main_cd,
        "deploy_at_apogee": not recovery.dual_deploy,
        "main_deploy_altitude_m": recovery.main_deploy_altitude,
        "drogue_diameter": recovery.drogue_diameter if recovery.dual_deploy else 0.0,
        "drogue_cd": recovery.drogue_cd,
        "boosters": build_boosters(data),
    }
