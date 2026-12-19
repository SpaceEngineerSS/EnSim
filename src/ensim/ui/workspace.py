"""State shared by the sections: the open project and the latest results."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QObject, pyqtSignal

from ensim.core.project_manager import BoosterData, ProjectData, ProjectManager

if TYPE_CHECKING:
    import numpy as np

    from ensim.core.engine import EngineInputs, EngineResult
    from ensim.core.geometry import ChamberContour
    from ensim.core.rocket import Booster, Rocket

from .i18n import tr
from .tasks import TaskRunner


@dataclass(frozen=True)
class EngineRun:
    """Everything the Engine section shows for one operating point."""

    result: EngineResult
    contour: ChamberContour
    profile: dict[str, np.ndarray]  # flow state at every contour station
    elapsed: float  # s


def compute_engine(
    inputs: EngineInputs, contraction_ratio: float, characteristic_length: float, ctx=None
) -> EngineRun:
    """Equilibrium, nozzle, contour and wall profile; runs on a worker thread."""
    from ensim.core.engine import analyze_engine
    from ensim.core.frozen_flow import frozen_profile
    from ensim.core.geometry import chamber_contour
    from ensim.core.shifting_flow import shifting_profile
    from ensim.utils.nasa_parser import load_default_database

    start = time.perf_counter()
    result = analyze_engine(inputs)
    if ctx is not None:
        ctx.check()
    contour = chamber_contour(
        inputs.throat_area,
        inputs.expansion_ratio,
        contraction_ratio=contraction_ratio,
        characteristic_length=characteristic_length,
        n_points=80,
    )
    profile_of = shifting_profile if inputs.nozzle_flow == "shifting" else frozen_profile
    profile = profile_of(
        result.equilibrium, load_default_database(), contour.area_ratio, contour.supersonic
    )
    return EngineRun(result, contour, profile, time.perf_counter() - start)


class Workspace(QObject):
    """One open project plus everything computed from it.

    Sections read inputs from :attr:`data`, write them back with
    :meth:`update`, and listen to the signals to refresh.
    """

    project_loaded = pyqtSignal()
    modified_changed = pyqtSignal(bool)
    engine_started = pyqtSignal()
    engine_result = pyqtSignal(object)  # EngineResult
    engine_failed = pyqtSignal(str)
    engine_outdated = pyqtSignal(bool)  # True while the inputs differ from the last run
    rocket_changed = pyqtSignal()
    message = pyqtSignal(str)  # short status line text
    history_changed = pyqtSignal(bool, bool)  # undo available, redo available
    inputs_restored = pyqtSignal(str)  # section whose inputs an undo or redo put back

    HISTORY_LIMIT = 200
    MERGE_WINDOW = 0.8  # s; quick successive edits of the same fields are one step

    def __init__(self, tasks: TaskRunner):
        super().__init__()
        self.tasks = tasks
        self.project = ProjectManager()
        self.project.new_project()
        self.result: EngineResult | None = None
        self.run: EngineRun | None = None
        self.results: dict[str, Any] = {}  # latest result per analysis, for reports
        self.engine_elapsed = 0.0
        self._run_key: tuple | None = None
        # Each step: section, values before, values after, time of the last edit in it
        self._undo: list[tuple[str, dict[str, Any], dict[str, Any], float]] = []
        self._redo: list[tuple[str, dict[str, Any], dict[str, Any], float]] = []

    @property
    def data(self) -> ProjectData:
        return self.project.data

    # project

    def new(self) -> None:
        self.project.new_project()
        self._reset()

    def load(self, path: Path) -> None:
        self.project.load(path)
        self._reset()

    def save(self, path: Path | None = None) -> Path:
        written = self.project.save(path)
        self.modified_changed.emit(False)
        return written

    def _reset(self) -> None:
        self.result = None
        self.run = None
        self._run_key = None
        self.results.clear()
        self._undo.clear()
        self._redo.clear()
        self.history_changed.emit(False, False)
        self.project_loaded.emit()
        self.modified_changed.emit(False)

    def update(self, section: str, **values: Any) -> None:
        """Set fields of ``engine``, ``rocket``, ``recovery`` or ``environment``.

        ``boosters.0``, ``boosters.1`` and so on name one booster of a staged vehicle.
        """
        before, after = self._set(section, values)
        if before:
            self._record(section, before, after)

    def set_boosters(self, boosters: list[BoosterData]) -> None:
        """Replace the list of boosters, as when one is added or removed."""
        before, after = self._set("boosters", {"all": boosters})
        if before:
            self._record("boosters", before, after, merge=False)

    def _set(self, section: str, values: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Write the values that differ; returns what they were and what they are now."""
        before: dict[str, Any] = {}
        after: dict[str, Any] = {}
        if section == "boosters":
            # The whole list is one value; copies keep the history from aliasing it
            if self.data.boosters != values["all"]:
                before["all"] = [replace(booster) for booster in self.data.boosters]
                after["all"] = [replace(booster) for booster in values["all"]]
                self.data.boosters = [replace(booster) for booster in values["all"]]
            values = {}
            target = None
        elif section.startswith("boosters."):
            target = self.data.boosters[int(section.partition(".")[2])]
        else:
            target = getattr(self.data, section)
        for key, value in values.items():
            old = getattr(target, key)
            if old != value:
                before[key] = old
                after[key] = value
                setattr(target, key, value)
        if before:
            was = self.project.is_modified
            self.project.mark_modified()
            if not was:
                self.modified_changed.emit(True)
            if section in ("rocket", "recovery") or section.startswith("boosters"):
                self.rocket_changed.emit()
            if section == "engine" and self.result is not None:
                self.engine_outdated.emit(not self.engine_is_current())
        return before, after

    # undo and redo

    def _record(
        self, section: str, before: dict[str, Any], after: dict[str, Any], merge: bool = True
    ) -> None:
        now = time.monotonic() if merge else -1.0
        last = self._undo[-1] if self._undo else None
        if (
            merge
            and last is not None
            and last[0] == section
            and set(last[2]) == set(after)
            and now - last[3] < self.MERGE_WINDOW
        ):
            # Stepping a field with the arrow keys or the wheel: keep the first
            # "before" and the newest "after"
            self._undo[-1] = (section, last[1], after, now)
        else:
            self._undo.append((section, before, after, now))
            del self._undo[: -self.HISTORY_LIMIT]
        self._redo.clear()
        self.history_changed.emit(True, False)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> str | None:
        """Take back the last input change; returns the section it was in."""
        return self._step(self._undo, self._redo, 1)

    def redo(self) -> str | None:
        """Apply again the change the last undo took back."""
        return self._step(self._redo, self._undo, 2)

    def _step(self, source: list, target: list, which: int) -> str | None:
        if not source:
            return None
        entry = source.pop()
        section = entry[0]
        self._set(section, entry[which])
        # Never merge a later edit into a step that was undone or redone
        target.append((section, entry[1], entry[2], -1.0))
        self.history_changed.emit(self.can_undo, self.can_redo)
        self.inputs_restored.emit(section)
        return section

    # engine

    def engine_inputs(self) -> EngineInputs:
        from ensim.core.engine import EngineInputs

        e = self.data.engine
        return EngineInputs(
            fuel=e.fuel,
            oxidizer=e.oxidizer,
            of_ratio=e.of_ratio,
            chamber_pressure=e.chamber_pressure_bar * 1e5,
            expansion_ratio=e.expansion_ratio,
            throat_area=e.throat_area_cm2 * 1e-4,
            ambient_pressure=e.ambient_pressure_bar * 1e5,
            eta_cstar=e.eta_cstar,
            eta_cf=e.eta_cf,
            nozzle_half_angle_deg=e.alpha_deg,
            nozzle_flow=e.nozzle_flow,
        )

    def _engine_key(self) -> tuple:
        from ensim.core.propellants import PROPELLANTS

        engine = self.data.engine
        # The definitions too: a custom propellant can be redefined under its key
        definitions = (
            PROPELLANTS.get(engine.fuel.upper()),
            PROPELLANTS.get(engine.oxidizer.upper()),
        )
        return (
            self.engine_inputs(),
            engine.contraction_ratio,
            engine.characteristic_length,
            definitions,
        )

    def propellant_redefined(self) -> None:
        """A custom propellant in use changed: the project and the result are affected."""
        was = self.project.is_modified
        self.project.mark_modified()
        if not was:
            self.modified_changed.emit(True)
        if self.result is not None:
            self.engine_outdated.emit(not self.engine_is_current())

    def engine_is_current(self) -> bool:
        """True if the engine result belongs to the inputs now in the project."""
        if self.result is None:
            return False
        try:
            return self._run_key == self._engine_key()
        except ValueError:
            return False

    def current_result(self) -> EngineResult | None:
        """The engine result, or None with a status message if it is missing or outdated.

        Everything computed from the engine goes through here, so no study can
        silently run on a result that no longer matches the inputs on screen.
        """
        if self.result is None:
            self.message.emit(tr("Run the engine first"))
            return None
        if not self.engine_is_current():
            self.message.emit(tr("The engine inputs changed since the last run; run it again (F5)"))
            return None
        return self.result

    def run_engine(self) -> None:
        try:
            inputs = self.engine_inputs()
            key = self._engine_key()
        except ValueError as error:
            self.engine_failed.emit(str(error))
            return
        geometry = key[1:3]
        self.engine_started.emit()
        self.tasks.submit(
            "engine",
            lambda ctx: compute_engine(inputs, *geometry, ctx),
            on_result=lambda run: self._engine_done(run, key),
            on_error=self.engine_failed.emit,
        )

    def _engine_done(self, run: EngineRun, key: tuple | None = None) -> None:
        self.run = run
        self._run_key = key
        self.result = run.result
        self.engine_elapsed = run.elapsed
        self.results["engine"] = run.result
        self.data.last_isp_vacuum = run.result.vacuum.isp
        self.data.last_thrust = run.result.vacuum.thrust
        self.engine_result.emit(run.result)

    # vehicle

    def rocket(self) -> Rocket:
        return self.project.build_rocket()

    def boosters(self) -> list[Booster]:
        """Stages below the vehicle, in firing order; empty for a single stage."""
        return self.project.build_boosters()

    def snapshot(self) -> dict[str, Any]:
        """Engine inputs and headline results, for the comparison table."""
        if self.result is None:
            raise ValueError(tr("Run the engine first"))
        r = self.result
        return {
            "inputs": asdict(r.inputs),
            "chamber_temperature": r.chamber_temperature,
            "isp_vacuum": r.vacuum.isp,
            "isp_sea_level": r.sea_level.isp if r.sea_level else None,
            "thrust_vacuum": r.vacuum.thrust,
            "c_star": r.vacuum.c_star,
            "gamma": r.gamma,
            "molecular_weight": r.molecular_weight,
        }
