"""Boosters view of the Vehicle section: the stages below the vehicle."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ensim.core.aero import stack_stability_margin
from ensim.core.constants import G0, P_ATM
from ensim.core.project_manager import MAX_BOOSTERS, BoosterData
from ensim.core.rocket import Booster, Rocket, check_stack
from ensim.utils.units import Quantity, UnitSystem

from ..widgets.controls import Choice, Form, Metric, NumberField, connect_all, hint, quiet_button
from .base import metric_row


class BoostersView(QWidget):
    """Add, remove and edit the boosters of a staged vehicle.

    The view writes straight to the project, one booster at a time, and says
    :attr:`edited` so the diagram and the metrics of the section follow.
    """

    edited = pyqtSignal()

    def __init__(self, workspace):
        super().__init__()
        self.workspace = workspace
        self._loading = False
        length = Quantity.LENGTH
        mass = Quantity.MASS
        # Small vehicles: newtons and square metres read better than kN and cm²
        force = {UnitSystem.SI: "N", UnitSystem.IMPERIAL: "lbf"}
        area = {UnitSystem.SI: "m²", UnitSystem.IMPERIAL: "ft²"}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(18, 12, 18, 6)
        self.which = QComboBox()
        self.which.setMinimumWidth(190)
        self.which.setToolTip("Boosters fire in this order; the first one is at the bottom")
        self.add_button = QPushButton("Add booster")
        self.add_button.clicked.connect(self.add)
        self.remove_button = quiet_button("Remove", tooltip="Remove the booster shown")
        self.remove_button.clicked.connect(self.remove)
        self.engine_button = quiet_button(
            "Use the engine result",
            tooltip="Copy thrust, specific impulse and nozzle exit from the last engine run",
        )
        self.engine_button.clicked.connect(self.take_engine)
        top.addWidget(self.which)
        top.addWidget(self.add_button)
        top.addWidget(self.remove_button)
        top.addStretch()
        top.addWidget(self.engine_button)
        layout.addLayout(top)

        self.m_mass = Metric("Liftoff mass", mass)
        self.m_tw = Metric("Thrust / weight", unit="", digits=3)
        self.m_burn = Metric("First burn", unit="s", digits=3)
        self.m_margin = Metric("Margin at liftoff", unit="cal", digits=3)
        self.m_margin_dry = Metric("Margin, booster empty", unit="cal", digits=3)
        self.m_descent = Metric("Descent drag area", Quantity.AREA, digits=3, units=area)
        self.metrics = metric_row(
            self.m_mass, self.m_tw, self.m_burn, self.m_margin, self.m_margin_dry, self.m_descent
        )
        layout.addWidget(self.metrics)

        airframe = Form()
        airframe.heading("Airframe")
        self.name = airframe.add("Name", QLineEdit())
        self.body_length = airframe.add(
            "Length", NumberField(1.2, 0.05, 30.0, length, decimals=3, step=0.05)
        )
        self.body_mass = airframe.add(
            "Mass", NumberField(1.8, 0.0, 5000.0, mass, decimals=3, step=0.1)
        )
        airframe.heading("Fins")
        self.fin_count = airframe.add(
            "Count", Choice([("None", 0)] + [(str(n), n) for n in (3, 4, 5, 6, 8)])
        )
        self.fin_root = airframe.add(
            "Root chord", NumberField(0.30, 0.01, 3.0, length, decimals=3, step=0.01)
        )
        self.fin_tip = airframe.add(
            "Tip chord", NumberField(0.12, 0.0, 3.0, length, decimals=3, step=0.01)
        )
        self.fin_span = airframe.add(
            "Span", NumberField(0.20, 0.01, 3.0, length, decimals=3, step=0.01)
        )
        self.fin_sweep = airframe.add(
            "Leading-edge sweep", NumberField(35.0, 0.0, 70.0, decimals=1, step=1.0, suffix="deg")
        )
        self.fin_thickness = airframe.add(
            "Thickness", NumberField(0.003, 0.0005, 0.2, length, decimals=4, step=0.0005)
        )
        self.fin_profile = airframe.add(
            "Edges",
            Choice(
                [
                    ("Rounded", "rounded"),
                    ("Square", "square"),
                    ("Airfoil", "airfoil", "Rounded leading edge, tapered trailing edge"),
                ]
            ),
        )
        self.fin_mass = airframe.add(
            "Mass (all fins)", NumberField(0.8, 0.0, 500.0, mass, decimals=3, step=0.05)
        )

        engine = Form()
        engine.heading("Engine")
        self.engine_mass = engine.add(
            "Engine and tanks, dry", NumberField(2.5, 0.0, 50_000.0, mass, decimals=3, step=0.1)
        )
        self.tank_length = engine.add(
            "Tank length", NumberField(0.8, 0.05, 30.0, length, decimals=3, step=0.01)
        )
        self.propellant = engine.add(
            "Propellant", NumberField(6.0, 0.01, 500_000.0, mass, decimals=3, step=0.1)
        )
        self.thrust = engine.add(
            "Thrust, vacuum",
            NumberField(1500.0, 1.0, 5e7, Quantity.FORCE, decimals=1, step=50.0, units=force),
        )
        self.isp = engine.add(
            "Isp, vacuum", NumberField(240.0, 50.0, 500.0, decimals=1, step=1.0, suffix="s")
        )
        self.burn_time = engine.add(
            "Burn time",
            NumberField(0.0, 0.0, 2000.0, decimals=2, step=0.5, suffix="s"),
            "0 burns until the tanks are empty; the engine stops then in any case",
        )
        self.exit_diameter = engine.add(
            "Nozzle exit diameter",
            NumberField(0.06, 0.0, 5.0, length, decimals=4, step=0.005),
            "For the thrust lost to ambient pressure and the base drag while burning",
        )
        engine.heading("Sequence")
        self.separation_delay = engine.add(
            "Separation after burnout",
            NumberField(0.5, 0.0, 600.0, decimals=2, step=0.1, suffix="s"),
        )
        self.ignition_delay = engine.add(
            "Next ignition after separation",
            NumberField(1.0, 0.0, 600.0, decimals=2, step=0.1, suffix="s"),
        )
        engine.heading("Drag")
        self.stack_cd = engine.add(
            "Cd with this booster",
            NumberField(0.5, 0.0, 3.0, decimals=3, step=0.01),
            "Drag coefficient of the whole vehicle while this booster is attached; "
            "used by the constant drag model only",
        )
        self.descent_area = engine.add(
            "Descent drag area",
            NumberField(0.0, 0.0, 500.0, Quantity.AREA, decimals=3, step=0.01, units=area),
            "Cd times area of the dropped booster; 0 estimates it for a tumbling cylinder",
        )

        self._fields = [
            self.body_length, self.body_mass, self.fin_count, self.fin_root, self.fin_tip,
            self.fin_span, self.fin_sweep, self.fin_thickness, self.fin_profile, self.fin_mass,
            self.engine_mass, self.tank_length, self.propellant, self.thrust, self.isp,
            self.burn_time, self.exit_diameter, self.separation_delay, self.ignition_delay,
            self.stack_cd, self.descent_area,
        ]  # fmt: skip
        connect_all(self._fields, self._store)
        self.name.editingFinished.connect(self._store)
        self.fin_count.currentIndexChanged.connect(lambda _i: self._toggle_fins())
        self.which.currentIndexChanged.connect(lambda _i: self._show())

        self.editor = QWidget()
        columns = QHBoxLayout(self.editor)
        columns.setContentsMargins(18, 4, 18, 12)
        columns.setSpacing(28)
        for form in (airframe, engine):
            holder = QVBoxLayout()
            holder.addWidget(form)
            holder.addStretch()
            columns.addLayout(holder, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self.editor)
        layout.addWidget(scroll, 1)
        self.note = hint("")
        self.note.setContentsMargins(18, 6, 18, 10)
        layout.addWidget(self.note)
        self.load()

    # the list

    def _boosters(self) -> list[BoosterData]:
        return self.workspace.data.boosters

    def index(self) -> int:
        return self.which.currentIndex()

    def add(self) -> None:
        boosters = [replace(booster) for booster in self._boosters()]
        if len(boosters) >= MAX_BOOSTERS:
            return
        taken = {booster.name for booster in boosters}
        name = "Booster"
        number = 1
        while name in taken:
            number += 1
            name = f"Booster {number}"
        # A new booster fires first, so it goes to the bottom of the stack
        boosters.insert(0, BoosterData(name=name))
        self.workspace.set_boosters(boosters)
        self.load(0)
        self.edited.emit()

    def remove(self) -> None:
        index = self.index()
        boosters = [replace(booster) for booster in self._boosters()]
        if not 0 <= index < len(boosters):
            return
        del boosters[index]
        self.workspace.set_boosters(boosters)
        self.load(min(index, len(boosters) - 1))
        self.edited.emit()

    def take_engine(self) -> None:
        result = self.workspace.current_result()
        index = self.index()
        if result is None or index < 0:
            return
        if result.vacuum.thrust is None or result.effective_exit_area is None:
            self.workspace.message.emit("The engine result has no throat area, so no thrust")
            return
        self.workspace.update(
            f"boosters.{index}",
            thrust_vac=float(result.vacuum.thrust),
            isp_vac=float(result.vacuum.isp),
            exit_diameter=float(np.sqrt(4.0 * result.effective_exit_area / np.pi)),
        )
        self.load(index)
        self.edited.emit()

    # project

    def load(self, select: int | None = None) -> None:
        """Show the boosters of the project; ``select`` picks the one to edit."""
        boosters = self._boosters()
        index = self.index() if select is None else select
        index = min(max(index, 0), len(boosters) - 1)
        self._loading = True
        try:
            self.which.clear()
            for position, booster in enumerate(boosters):
                order = "fires first" if position == 0 else f"fires {position + 1}."
                self.which.addItem(f"{booster.name}  ({order})")
            self.which.setCurrentIndex(index)
        finally:
            self._loading = False
        self._show()

    def _show(self) -> None:
        if self._loading:
            return
        boosters = self._boosters()
        index = self.index()
        present = 0 <= index < len(boosters)
        self.which.setEnabled(bool(boosters))
        self.editor.setEnabled(present)
        self.remove_button.setEnabled(present)
        self.engine_button.setEnabled(present)
        self.add_button.setEnabled(len(boosters) < MAX_BOOSTERS)
        self.metrics.setVisible(present)
        if not present:
            self.note.setText(
                "The vehicle flies as a single stage. A booster is a stage of the same "
                "diameter below it, with its own fins, tanks and engine; it fires first and "
                "is dropped when spent."
            )
            return
        bd = boosters[index]
        self._loading = True
        try:
            self.name.setText(bd.name)
            self.name.setCursorPosition(0)
            for field, value in (
                (self.body_length, bd.body_length), (self.body_mass, bd.body_mass),
                (self.fin_root, bd.fin_root_chord), (self.fin_tip, bd.fin_tip_chord),
                (self.fin_span, bd.fin_span), (self.fin_sweep, bd.fin_sweep_angle),
                (self.fin_thickness, bd.fin_thickness), (self.fin_mass, bd.fin_mass),
                (self.engine_mass, bd.engine_mass_dry), (self.tank_length, bd.tank_length),
                (self.propellant, bd.propellant_mass), (self.thrust, bd.thrust_vac),
                (self.isp, bd.isp_vac), (self.burn_time, bd.burn_time),
                (self.exit_diameter, bd.exit_diameter),
                (self.separation_delay, bd.separation_delay),
                (self.ignition_delay, bd.ignition_delay),
                (self.stack_cd, bd.stack_drag_coefficient),
                (self.descent_area, bd.descent_drag_area),
            ):  # fmt: skip
                field.set_value_si(value)
            if not self.fin_count.set_value(bd.fin_count):
                # A count written by hand into the file keeps its own entry
                self.fin_count.addItem(str(bd.fin_count), bd.fin_count)
                self.fin_count.set_value(bd.fin_count)
            self.fin_profile.set_value(bd.fin_profile)
        finally:
            self._loading = False
        self._toggle_fins()

    def _toggle_fins(self) -> None:
        fins = self.fin_count.value() != 0
        for field in (
            self.fin_root, self.fin_tip, self.fin_span, self.fin_sweep,
            self.fin_thickness, self.fin_profile, self.fin_mass,
        ):  # fmt: skip
            field.setEnabled(fins)
        self.stack_cd.setEnabled(self.workspace.data.rocket.drag_model == "constant")

    def _store(self) -> None:
        index = self.index()
        if self._loading or not 0 <= index < len(self._boosters()):
            return
        name = self.name.text().strip() or "Booster"
        renamed = name != self._boosters()[index].name
        self.workspace.update(
            f"boosters.{index}",
            name=name,
            body_length=self.body_length.value_si(),
            body_mass=self.body_mass.value_si(),
            fin_count=self.fin_count.value(),
            fin_root_chord=self.fin_root.value_si(),
            fin_tip_chord=self.fin_tip.value_si(),
            fin_span=self.fin_span.value_si(),
            fin_sweep_angle=self.fin_sweep.value_si(),
            fin_thickness=self.fin_thickness.value_si(),
            fin_profile=self.fin_profile.value(),
            fin_mass=self.fin_mass.value_si(),
            engine_mass_dry=self.engine_mass.value_si(),
            tank_length=self.tank_length.value_si(),
            propellant_mass=self.propellant.value_si(),
            thrust_vac=self.thrust.value_si(),
            isp_vac=self.isp.value_si(),
            burn_time=self.burn_time.value_si(),
            exit_diameter=self.exit_diameter.value_si(),
            separation_delay=self.separation_delay.value_si(),
            ignition_delay=self.ignition_delay.value_si(),
            stack_drag_coefficient=self.stack_cd.value_si(),
            descent_drag_area=self.descent_area.value_si(),
        )
        if renamed:
            self.load(index)
        self.edited.emit()

    # summary

    def summarise(self, rocket: Rocket, boosters: list[Booster]) -> str | None:
        """Fill the metrics for the vehicle on the pad; returns what is wrong, if anything."""
        self.stack_cd.setEnabled(rocket.drag_model == "constant")
        index = self.index()
        if not boosters or not 0 <= index < len(boosters):
            return None
        try:
            check_stack(rocket, boosters)
            full = stack_stability_margin(rocket, boosters, full=True)
            empty = stack_stability_margin(rocket, boosters, full=False)
        except ValueError as error:
            for metric in (self.m_mass, self.m_tw, self.m_burn, self.m_margin, self.m_margin_dry):
                metric.set_value(None)
            self.note.setText(str(error))
            return str(error)
        first = boosters[0]
        liftoff = rocket.wet_mass + sum(booster.wet_mass for booster in boosters)
        thrust = max(0.0, first.thrust_vac - P_ATM * first.exit_area)
        self.m_mass.set_value(liftoff)
        self.m_tw.set_value(thrust / (liftoff * G0))
        self.m_burn.set_value(first.burn_duration)
        self.m_margin.set_value(full)
        self.m_margin_dry.set_value(empty)
        shown = boosters[index]
        area = shown.descent_drag_area
        self.m_descent.set_value(shown.tumbling_drag_area if area is None else area)
        notes = []
        if thrust < liftoff * G0:
            notes.append("Sea-level thrust of the first booster is below the liftoff weight.")
        if full < 1.0:
            notes.append("Margin below 1 caliber at liftoff: enlarge the booster fins.")
        if shown.descent_drag_area is None:
            notes.append(
                "The dropped booster falls as a tumbling cylinder; set a descent drag area "
                "for a parachute or a stable fall."
            )
        self.note.setText("  ".join(notes) or "Boosters fall as point masses after separation.")
        return None
