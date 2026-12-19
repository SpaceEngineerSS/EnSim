"""Vehicle section: airframe, mass, stability and multi-stage delta-v."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ensim.core.aero import analyze_rocket, calculate_stack_cp
from ensim.core.constants import G0
from ensim.core.drag import SURFACE_FINISHES, DragBuildup, drag_curve
from ensim.core.rocket import NoseShape, stack_cg, stack_stations
from ensim.core.staging import (
    create_custom_vehicle,
    create_heavy_lift_reference,
    create_medium_lift_reference,
)
from ensim.utils.units import Quantity, UnitSystem, to_si

from .. import theme
from ..i18n import core_text, tr
from ..units import UNITS, fmt
from ..widgets.controls import Choice, Form, Metric, NumberField, ResultTable, connect_all, hint
from ..widgets.plot import PlotCanvas
from .base import Section, caption, metric_row, tabs
from .boosters import BoostersView


def nose_profile(
    shape: NoseShape, length: float, radius: float, n: int = 60
) -> tuple[np.ndarray, np.ndarray]:
    """Radius along a nose cone, x from the tip."""
    x = np.linspace(0.0, length, n)
    if shape is NoseShape.CONICAL:
        r = radius * x / length
    elif shape is NoseShape.OGIVE:
        rho = (radius**2 + length**2) / (2.0 * radius)
        r = np.sqrt(np.maximum(rho**2 - (length - x) ** 2, 0.0)) + radius - rho
    elif shape is NoseShape.ELLIPTICAL:
        r = radius * np.sqrt(np.maximum(1.0 - ((length - x) / length) ** 2, 0.0))
    elif shape is NoseShape.PARABOLIC:
        u = x / length
        r = radius * (2.0 * u - u * u)
    else:  # LD-Haack (Von Karman)
        theta = np.arccos(1.0 - 2.0 * x / length)
        r = radius / np.sqrt(np.pi) * np.sqrt(theta - np.sin(2.0 * theta) / 2.0)
    return x, np.maximum(r, 0.0)


class VehicleSection(Section):
    title = tr("Vehicle")
    icon_name = "vehicle"

    def build(self) -> None:
        self._loading = False
        self._drag = None
        self._stack = []  # (booster, station of its forward end) on the pad, firing order
        self._marks = (0.0, 0.0, 0.0)  # CG full, CG empty and CP shown in the diagram
        self._redraw = QTimer(self)
        self._redraw.setSingleShot(True)
        self._redraw.setInterval(150)
        self._redraw.timeout.connect(self._update_design)
        length = Quantity.LENGTH
        mass = Quantity.MASS

        form = Form()
        self.name = form.add(tr("Name"), QLineEdit())
        form.heading(tr("Nose"))
        self.nose_shape = form.add(
            tr("Shape"),
            Choice(
                [
                    (tr("Conical"), NoseShape.CONICAL),
                    (tr("Ogive"), NoseShape.OGIVE),
                    (tr("Elliptical"), NoseShape.ELLIPTICAL),
                    (tr("Parabolic"), NoseShape.PARABOLIC),
                    ("LD-Haack", NoseShape.HAACK),
                ]
            ),
        )
        self.nose_length = form.add(
            tr("Length"), NumberField(0.45, 0.05, 5.0, length, decimals=3, step=0.01)
        )
        self.nose_mass = form.add(
            tr("Mass"), NumberField(0.7, 0.01, 500.0, mass, decimals=3, step=0.05)
        )
        form.heading(tr("Body"))
        self.body_length = form.add(
            tr("Length"), NumberField(1.8, 0.1, 30.0, length, decimals=3, step=0.05)
        )
        self.body_diameter = form.add(
            tr("Diameter"), NumberField(0.12, 0.02, 5.0, length, decimals=4, step=0.005)
        )
        self.body_mass = form.add(
            tr("Mass"), NumberField(2.5, 0.05, 5000.0, mass, decimals=3, step=0.1)
        )
        form.heading(tr("Drag"))
        self.drag_model = form.add(
            tr("Model"),
            Choice(
                [
                    (tr("Constant"), "constant", tr("One coefficient at every speed")),
                    (
                        tr("From geometry"),
                        "geometry",
                        tr(
                            "Skin friction, nose, fin and base drag against Mach and Reynolds number"
                        ),
                    ),
                ]
            ),
        )
        self.cd = form.add(
            tr("Axial drag coefficient"), NumberField(0.45, 0.05, 2.0, decimals=3, step=0.01)
        )
        self.finish = form.add(
            tr("Surface finish"),
            Choice(
                [
                    (
                        core_text(name),
                        height * 1e6,
                        tr("Roughness height {height:g} µm", height=height * 1e6),
                    )
                    for name, height in SURFACE_FINISHES.items()
                ]
            ),
            tr("Roughness height, which limits how far skin friction falls with Reynolds number"),
        )
        form.heading(tr("Fins"))
        self.fin_count = QSpinBox()
        self.fin_count.setRange(3, 8)
        form.add(tr("Count"), self.fin_count)
        self.fin_root = form.add(
            tr("Root chord"), NumberField(0.26, 0.01, 3.0, length, decimals=3, step=0.01)
        )
        self.fin_tip = form.add(
            tr("Tip chord"), NumberField(0.10, 0.0, 3.0, length, decimals=3, step=0.01)
        )
        self.fin_span = form.add(
            tr("Span"), NumberField(0.16, 0.01, 3.0, length, decimals=3, step=0.01)
        )
        self.fin_sweep = form.add(
            tr("Leading-edge sweep"),
            NumberField(35.0, 0.0, 70.0, decimals=1, step=1.0, suffix="deg"),
        )
        self.fin_thickness = form.add(
            tr("Thickness"), NumberField(0.003, 0.0005, 0.2, length, decimals=4, step=0.0005)
        )
        self.fin_profile = form.add(
            tr("Edges"),
            Choice(
                [
                    (tr("Rounded"), "rounded"),
                    (tr("Square"), "square"),
                    (tr("Airfoil"), "airfoil", tr("Rounded leading edge, tapered trailing edge")),
                ]
            ),
            tr("Edge shape of the fin section; it sets the fin pressure drag"),
        )
        self.fin_mass = form.add(
            tr("Mass (all fins)"), NumberField(0.6, 0.01, 500.0, mass, decimals=3, step=0.05)
        )
        form.heading(tr("Propulsion"))
        self.engine_mass = form.add(
            tr("Engine and tanks, dry"),
            NumberField(2.0, 0.01, 50_000.0, mass, decimals=3, step=0.1),
        )
        self.tank_length = form.add(
            tr("Tank length"), NumberField(0.45, 0.05, 30.0, length, decimals=3, step=0.01)
        )
        self.propellant = form.add(
            tr("Propellant"),
            NumberField(3.2, 0.01, 500_000.0, mass, decimals=3, step=0.1),
            tr("Split into fuel and oxidizer at the engine's O/F"),
        )
        form.heading(tr("Recovery"))
        self.dual = form.span(QCheckBox(tr("Dual deployment (drogue at apogee)")))
        self.drogue_d = form.add(
            tr("Drogue diameter"), NumberField(0.45, 0.05, 20.0, length, decimals=3, step=0.05)
        )
        self.drogue_cd = form.add(
            tr("Drogue Cd"), NumberField(1.2, 0.3, 2.5, decimals=2, step=0.05)
        )
        self.main_d = form.add(
            tr("Main diameter"), NumberField(1.5, 0.1, 60.0, length, decimals=3, step=0.05)
        )
        self.main_cd = form.add(tr("Main Cd"), NumberField(1.5, 0.3, 2.5, decimals=2, step=0.05))
        self.main_alt = form.add(
            tr("Main deploys at"), NumberField(300.0, 30.0, 10_000.0, length, decimals=0, step=50.0)
        )

        self._fields = [
            self.nose_shape, self.nose_length, self.nose_mass, self.body_length, self.body_diameter,
            self.body_mass, self.cd, self.fin_count, self.fin_root, self.fin_tip, self.fin_span,
            self.drag_model, self.finish, self.fin_thickness, self.fin_profile,
            self.fin_sweep, self.fin_mass, self.engine_mass, self.tank_length, self.propellant,
            self.dual, self.drogue_d, self.drogue_cd, self.main_d, self.main_cd, self.main_alt,
        ]  # fmt: skip
        connect_all(self._fields, self._store)
        self.fin_count.valueChanged.connect(lambda _v: self._store())
        self.name.editingFinished.connect(self._store)
        self.dual.toggled.connect(self._toggle_drogue)
        self.drag_model.currentIndexChanged.connect(lambda _i: self._toggle_drag())

        self.stages = StagesView()
        self.boosters = BoostersView(self.workspace)
        self.boosters.edited.connect(self._redraw.start)
        self.split(
            form,
            tabs(
                (tr("Design"), self._design_view()),
                (tr("Drag"), self._drag_view()),
                (tr("Boosters"), self.boosters),
                (tr("Delta-v"), self.stages),
            ),
        )
        self.workspace.project_loaded.connect(self.load_from_project)
        self.workspace.engine_result.connect(lambda _r: self._redraw.start())
        self.workspace.engine_outdated.connect(lambda _o: self._redraw.start())

    def _design_view(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.m_margin = Metric(tr("Static margin, full"), unit="cal", digits=3)
        self.m_margin_dry = Metric(tr("Static margin, empty"), unit="cal", digits=3)
        self.m_wet = Metric(tr("Liftoff mass"), Quantity.MASS)
        self.m_tw = Metric(tr("Thrust / weight"), unit="", digits=3)
        self.m_burn = Metric(tr("Burn time"), unit="s", digits=3)
        layout.addWidget(
            metric_row(self.m_margin, self.m_margin_dry, self.m_wet, self.m_tw, self.m_burn)
        )
        self.diagram = PlotCanvas(self._render, self._diagram_data, "")
        layout.addWidget(self.diagram, 1)
        self.design_note = hint("")
        self.design_note.setContentsMargins(18, 0, 18, 10)
        layout.addWidget(self.design_note)
        return page

    def _drag_view(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.m_cd_low = Metric(tr("Cd at Mach 0.3"), unit="", digits=3)
        self.m_cd_peak = Metric(tr("Cd peak"), unit="", digits=3)
        self.m_cd_peak_mach = Metric(tr("Peak at Mach"), unit="", digits=3)
        self.m_cd_two = Metric(tr("Cd at Mach 2"), unit="", digits=3)
        layout.addWidget(
            metric_row(self.m_cd_low, self.m_cd_peak, self.m_cd_peak_mach, self.m_cd_two)
        )
        self.drag_plot = PlotCanvas(self._render_drag, self._drag_data, "")
        layout.addWidget(self.drag_plot, 1)
        self.drag_note = hint("")
        self.drag_note.setContentsMargins(18, 0, 18, 10)
        layout.addWidget(self.drag_note)
        return page

    def _toggle_drag(self) -> None:
        geometry = self.drag_model.value() == "geometry"
        self.cd.setEnabled(not geometry)
        self.finish.setEnabled(geometry)

    def _toggle_drogue(self, on: bool) -> None:
        self.drogue_d.setEnabled(on)
        self.drogue_cd.setEnabled(on)

    # project

    def load_from_project(self) -> None:
        if not self.built:
            return
        rd = self.workspace.data.rocket
        rec = self.workspace.data.recovery
        self._loading = True
        try:
            self.name.setText(rd.name)
            self.name.setCursorPosition(0)
            try:
                self.nose_shape.set_value(NoseShape(rd.nose_shape))
            except ValueError:
                self.nose_shape.set_value(NoseShape.OGIVE)
            for field, value in (
                (self.nose_length, rd.nose_length), (self.nose_mass, rd.nose_mass),
                (self.body_length, rd.body_length), (self.body_diameter, rd.body_diameter),
                (self.body_mass, rd.body_mass), (self.cd, rd.axial_drag_coefficient),
                (self.fin_root, rd.fin_root_chord), (self.fin_tip, rd.fin_tip_chord),
                (self.fin_span, rd.fin_span), (self.fin_sweep, rd.fin_sweep_angle),
                (self.fin_thickness, rd.fin_thickness),
                (self.fin_mass, rd.fin_mass), (self.engine_mass, rd.engine_mass_dry),
                (self.tank_length, rd.tank_length), (self.propellant, rd.fuel_mass + rd.oxidizer_mass),
                (self.drogue_d, rec.drogue_diameter), (self.drogue_cd, rec.drogue_cd),
                (self.main_d, rec.main_diameter), (self.main_cd, rec.main_cd),
                (self.main_alt, rec.main_deploy_altitude),
            ):  # fmt: skip
                field.set_value_si(value)
            self.fin_count.setValue(rd.fin_count)
            self.drag_model.set_value(rd.drag_model)
            self.fin_profile.set_value(rd.fin_profile)
            if not self.finish.set_value(rd.surface_roughness_um):
                # A roughness written by hand into the file keeps its own entry
                self.finish.addItem(
                    tr("Custom ({height:g} µm)", height=rd.surface_roughness_um),
                    rd.surface_roughness_um,
                )
                self.finish.set_value(rd.surface_roughness_um)
            self._toggle_drag()
            self.dual.setChecked(rec.dual_deploy)
            self._toggle_drogue(rec.dual_deploy)
        finally:
            self._loading = False
        self.boosters.load()
        self._redraw.stop()
        self._update_design()

    def _store(self) -> None:
        if self._loading:
            return
        of = max(self.workspace.data.engine.of_ratio, 1e-6)
        propellant = self.propellant.value_si()
        self.workspace.update(
            "rocket",
            name=self.name.text() or "Rocket",
            nose_shape=self.nose_shape.value().value,
            nose_length=self.nose_length.value_si(),
            nose_diameter=self.body_diameter.value_si(),
            nose_mass=self.nose_mass.value_si(),
            body_length=self.body_length.value_si(),
            body_diameter=self.body_diameter.value_si(),
            body_mass=self.body_mass.value_si(),
            axial_drag_coefficient=self.cd.value_si(),
            drag_model=self.drag_model.value(),
            surface_roughness_um=self.finish.value(),
            fin_thickness=self.fin_thickness.value_si(),
            fin_profile=self.fin_profile.value(),
            fin_count=self.fin_count.value(),
            fin_root_chord=self.fin_root.value_si(),
            fin_tip_chord=self.fin_tip.value_si(),
            fin_span=self.fin_span.value_si(),
            fin_sweep_angle=self.fin_sweep.value_si(),
            fin_mass=self.fin_mass.value_si(),
            engine_mass_dry=self.engine_mass.value_si(),
            tank_length=self.tank_length.value_si(),
            fuel_mass=propellant / (1.0 + of),
            oxidizer_mass=propellant * of / (1.0 + of),
        )
        self.workspace.update(
            "recovery",
            dual_deploy=self.dual.isChecked(),
            drogue_diameter=self.drogue_d.value_si(),
            drogue_cd=self.drogue_cd.value_si(),
            main_diameter=self.main_d.value_si(),
            main_cd=self.main_cd.value_si(),
            main_deploy_altitude=self.main_alt.value_si(),
        )
        self._redraw.start()

    # design view

    def _update_design(self) -> None:
        try:
            self._rocket = self.workspace.rocket()
            self._aero = analyze_rocket(self._rocket)
            boosters = self.workspace.boosters()
        except ValueError as error:
            self.design_note.setText(str(error))
            return
        rocket = self._rocket
        cp = self._aero.cp_total
        dry_margin = (cp - rocket.get_cg_from_propellant(0.0)) / rocket.reference_diameter
        self.m_margin.set_value(self._aero.stability_margin)
        self.m_margin_dry.set_value(dry_margin)
        self.m_wet.set_value(rocket.wet_mass)
        result = self.workspace.result if self.workspace.engine_is_current() else None
        notes = []
        # The diagram shows the vehicle as it stands on the pad
        self._stack = []
        self._marks = (
            rocket.get_cg_from_propellant(rocket.engine.propellant_mass),
            rocket.get_cg_from_propellant(0.0),
            cp,
        )
        if boosters and self.boosters.summarise(rocket, boosters) is None:
            self._stack = list(zip(boosters, stack_stations(rocket, boosters), strict=True))
            self._marks = (
                stack_cg(rocket, boosters, full=True),
                stack_cg(rocket, boosters, full=False),
                calculate_stack_cp(rocket, boosters)[0],
            )
            notes.append(
                tr(
                    "The figures above are for {name} alone, after the last separation; "
                    "the Boosters tab has the vehicle on the pad.",
                    name=rocket.name,
                )
            )
        elif boosters:
            notes.append(tr("A booster is not valid yet; see the Boosters tab."))
        if result is None or result.vacuum.mass_flow_rate is None:
            self.m_tw.set_value(None)
            self.m_burn.set_value(None)
            notes.append(tr("Run the engine for thrust-to-weight and burn time."))
        else:
            self.m_burn.set_value(rocket.engine.propellant_mass / result.vacuum.mass_flow_rate)
            if result.sea_level is None:
                self.m_tw.set_value(None)
                notes.append(
                    tr(
                        "The chamber pressure is too low for choked flow at sea level, "
                        "so there is no liftoff thrust to compare with the weight."
                    )
                )
            else:
                thrust = result.sea_level.thrust
                self.m_tw.set_value(thrust / (rocket.wet_mass * G0))
                if thrust < rocket.wet_mass * G0:
                    notes.append(tr("Sea-level thrust is below the liftoff weight."))
        if self._aero.stability_margin < 1.0:
            notes.append(
                tr("Margin below 1 caliber at liftoff: move mass forward or enlarge the fins.")
            )
        elif self._aero.stability_margin > 4.0:
            notes.append(
                tr("Margin above 4 calibers: the vehicle will weathercock strongly in wind.")
            )
        self.design_note.setText(
            "  ".join(notes) or tr("Barrowman static stability at Mach < 0.5.")
        )
        self.diagram.refresh()
        self._update_drag(result)

    def _update_drag(self, result) -> None:
        """Drag curves at sea level: coasting, and burning when the engine is known."""
        rocket = self._rocket
        mach = np.linspace(0.05, 3.0, 296)
        exit_area = None if result is None else result.effective_exit_area
        try:
            coast = drag_curve(rocket, mach)
            burning = None if exit_area is None else drag_curve(rocket, mach, exit_area=exit_area)
            parts = None
            stacked = None
            if rocket.drag_model == "geometry":
                buildup = DragBuildup.from_rocket(rocket)
                rows = [buildup.components(float(m)) for m in mach]
                parts = {key: np.array([row[key] for row in rows]) for key in rows[0]}
                if self._stack:
                    whole = DragBuildup.from_rocket(rocket, [b for b, _ in self._stack])
                    stacked = np.array([whole.coefficient(float(m)) for m in mach])
        except ValueError as error:
            self.drag_note.setText(str(error))
            return
        self._drag = {
            "mach": mach,
            "coast": coast,
            "burning": burning,
            "parts": parts,
            "stacked": stacked,
        }
        peak = int(np.argmax(coast))
        self.m_cd_low.set_value(float(np.interp(0.3, mach, coast)))
        self.m_cd_peak.set_value(float(coast[peak]))
        self.m_cd_peak_mach.set_value(float(mach[peak]) if parts is not None else None)
        self.m_cd_two.set_value(float(np.interp(2.0, mach, coast)))
        if parts is None:
            self.drag_note.setText(
                tr(
                    "The same coefficient at every speed. It underestimates drag near and above "
                    "Mach 1; choose the geometry model for flights faster than about Mach 0.8."
                )
            )
        else:
            self.drag_note.setText(
                tr(
                    "Sea level, zero angle of attack, referred to the body cross-section. "
                    "Launch guides and other protrusions are not included."
                )
                + (
                    ""
                    if burning is not None
                    else "  " + tr("Run the engine for the burning curve.")
                )
            )
        self.drag_plot.refresh()

    def _drag_data(self) -> dict[str, np.ndarray]:
        d = self._drag
        data = {"mach": d["mach"], "cd_coasting": d["coast"]}
        if d["burning"] is not None:
            data["cd_burning"] = d["burning"]
        if d["stacked"] is not None:
            data["cd_with_boosters_coasting"] = d["stacked"]
        if d["parts"] is not None:
            for key in ("friction", "nose", "fins", "base"):
                data[f"cd_{key}"] = d["parts"][key]
        return data

    def _render_drag(self, figure) -> None:
        p = theme.current()
        d = self._drag
        ax = figure.add_subplot(111)
        if d["parts"] is not None:
            for index, (key, label) in enumerate(
                (
                    ("friction", tr("Skin friction")),
                    ("base", tr("Base")),
                    ("fins", tr("Fins")),
                    ("nose", tr("Nose")),
                )
            ):
                ax.plot(
                    d["mach"],
                    d["parts"][key],
                    color=p.series[1 + index],
                    linewidth=1.0,
                    label=label,
                )
        if d["burning"] is not None and d["parts"] is not None:
            ax.plot(
                d["mach"],
                d["burning"],
                color=p.signal,
                linewidth=1.2,
                linestyle=(0, (4, 3)),
                label=tr("Total, engine burning"),
            )
        if d["stacked"] is not None:
            ax.plot(
                d["mach"],
                d["stacked"],
                color=p.text,
                linewidth=1.2,
                linestyle=(0, (1, 2)),
                label=tr("Total with boosters, coasting"),
            )
        ax.plot(d["mach"], d["coast"], color=p.signal, linewidth=1.8, label=tr("Total, coasting"))
        ax.set_xlim(0.0, 3.0)
        ax.set_ylim(0.0, None)
        ax.set_xlabel(tr("Mach number"))
        ax.set_ylabel(tr("Drag coefficient"))
        ax.legend(loc="upper right", ncols=2)

    def _diagram_data(self) -> dict[str, np.ndarray]:
        x, r = self._outline()
        return {"x_m": x, "radius_m": r}

    def _outline(self) -> tuple[np.ndarray, np.ndarray]:
        rocket = self._rocket
        radius = rocket.reference_diameter / 2.0
        xn, rn = nose_profile(rocket.nose.shape, rocket.nose.length, radius)
        end = self._stack_end()
        return np.concatenate([xn, [rocket.nose.length, end]]), np.concatenate(
            [rn, [radius, radius]]
        )

    def _stack_end(self) -> float:
        """Station of the aft end of the vehicle on the pad, m."""
        if self._stack:
            booster, station = self._stack[0]
            return station + booster.body.length
        return self._rocket.total_length

    def _render(self, figure) -> None:
        from matplotlib.patches import Rectangle

        p = theme.current()
        rocket = self._rocket
        scale = UNITS.show(1.0, Quantity.LENGTH)
        unit = UNITS.unit(Quantity.LENGTH)
        x, r = self._outline()
        ax = figure.add_subplot(111)
        ax.fill_between(x * scale, r * scale, -r * scale, color=p.raised, linewidth=0)
        ax.plot(x * scale, r * scale, color=p.text, linewidth=1.2)
        ax.plot(x * scale, -r * scale, color=p.text, linewidth=1.2)
        end = self._stack_end()
        ax.plot([end * scale] * 2, [-r[-1] * scale, r[-1] * scale], color=p.text, linewidth=1.2)
        # The nose joint, then the plane each booster separates at
        joints = [rocket.nose.length] + [station for _, station in self._stack]
        for joint in joints:
            ax.plot(
                [joint * scale] * 2,
                [-r[-1] * scale, r[-1] * scale],
                color=p.line_strong,
                linewidth=0.8,
            )

        radius = rocket.reference_diameter / 2.0
        fin_sets = [(rocket.fins.fin, rocket.fins.position)]
        tanks = [(rocket.engine.position - rocket.engine.tank_length / 2.0, rocket.engine)]
        for booster, station in self._stack:
            aft = station + booster.body.length
            if booster.fins.count > 0:
                fin_sets.append((booster.fins.fin, aft - booster.fins.fin.root_chord))
            tanks.append((aft - booster.engine.tank_length, booster.engine))
        for fin, root_le in fin_sets:
            sweep = np.tan(np.radians(fin.sweep_angle)) * fin.span
            for sign in (1.0, -1.0):
                fx = np.array(
                    [
                        root_le,
                        root_le + sweep,
                        root_le + sweep + fin.tip_chord,
                        root_le + fin.root_chord,
                    ]
                )
                fy = sign * np.array([radius, radius + fin.span, radius + fin.span, radius])
                ax.fill(fx * scale, fy * scale, color=p.surface, edgecolor=p.text, linewidth=1.2)
        for tank_start, engine in tanks:
            ax.add_patch(
                Rectangle(
                    (tank_start * scale, -0.6 * radius * scale),
                    engine.tank_length * scale,
                    1.2 * radius * scale,
                    facecolor="none",
                    edgecolor=p.muted,
                    linewidth=0.8,
                    linestyle=(0, (3, 2)),
                )
            )
        cg_full, cg_dry, cp = self._marks
        marker_y = (radius + max(fin.span for fin, _ in fin_sets)) * 1.25 * scale
        for value, label, color in (
            (cg_full, "CG", p.text),
            (cg_dry, tr("CG empty"), p.muted),
            (cp, "CP", p.signal),
        ):
            ax.plot(
                [value * scale],
                [0.0],
                marker="o",
                markersize=7,
                markerfacecolor=p.bg,
                markeredgecolor=color,
                markeredgewidth=1.5,
            )
            ax.annotate(
                label,
                (value * scale, 0.0),
                (value * scale, marker_y),
                ha="center",
                fontsize=8,
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.6},
            )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(tr("Station from nose tip  [{unit}]", unit=unit))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        length = fmt(UNITS.show(end, Quantity.LENGTH))
        diameter = fmt(UNITS.show(rocket.reference_diameter, Quantity.LENGTH))
        if self._stack:
            title = tr(
                "{name}   {length} {unit} long, {diameter} {unit} diameter, {stages} stages",
                name=rocket.name,
                length=length,
                diameter=diameter,
                unit=unit,
                stages=len(self._stack) + 1,
            )
        else:
            title = tr(
                "{name}   {length} {unit} long, {diameter} {unit} diameter",
                name=rocket.name,
                length=length,
                diameter=diameter,
                unit=unit,
            )
        ax.set_title(title)

    def report_figures(self) -> list[tuple[str, object, float]]:
        return [("vehicle", self.diagram, 2.6), ("drag", self.drag_plot, 3.4)]

    def restyle(self) -> None:
        if self.built:
            self.diagram.restyle()
            self.drag_plot.restyle()
            self.stages.plot.restyle()


class StagesView(QWidget):
    """Serial staging and ideal delta-v, edited as a table."""

    @staticmethod
    def _scales() -> tuple[float, str, float, str]:
        """Kilograms and newtons per table unit, with the unit names."""
        if UNITS.system is UnitSystem.IMPERIAL:
            return (
                to_si(1000.0, Quantity.MASS, "lb"),
                "klb",
                to_si(1.0, Quantity.FORCE, "klbf"),
                "klbf",
            )
        return 1000.0, "t", 1000.0, "kN"

    def _columns(self) -> list[str]:
        _, mass, _, force = self._scales()
        return [
            tr("Stage"),
            tr("Dry  [{unit}]", unit=mass),
            tr("Propellant  [{unit}]", unit=mass),
            tr("Engines"),
            tr("Thrust/engine vac  [{unit}]", unit=force),
            tr("Isp SL  [s]"),
            tr("Isp vac  [s]"),
        ]

    def __init__(self):
        super().__init__()
        self._mass_scale, _, self._thrust_scale, _ = self._scales()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        top = QHBoxLayout()
        self.preset = Choice(
            [
                (tr("Medium-lift reference"), "medium"),
                (tr("Heavy-lift reference"), "heavy"),
                (tr("Two-stage small launcher"), "small"),
            ]
        )
        load = QPushButton(tr("Load"))
        load.clicked.connect(self._load_preset)
        add = QPushButton(tr("Add stage"))
        add.clicked.connect(
            lambda: self._add_stage("Stage", 5000.0, 50_000.0, 1, 500e3, 0.0, 330.0)
        )
        remove = QPushButton(tr("Remove last"))
        remove.clicked.connect(
            lambda: self.table.setRowCount(max(1, self.table.rowCount() - 1)) or self._compute()
        )
        self.payload = NumberField(1000.0, 0.0, 200_000.0, Quantity.MASS, decimals=1, step=100.0)
        top.addWidget(self.preset)
        top.addWidget(load)
        top.addStretch()
        top.addWidget(caption(tr("Payload")))
        top.addWidget(self.payload)
        layout.addLayout(top)
        # Their own row: in most languages the four buttons do not fit one
        stages = QHBoxLayout()
        stages.addWidget(add)
        stages.addWidget(remove)
        stages.addStretch()
        layout.addLayout(stages)

        self.table = QTableWidget(0, len(self._columns()))
        self.table.setHorizontalHeaderLabels(self._columns())
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemChanged.connect(lambda _item: self._compute())
        layout.addWidget(self.table)

        self.total = Metric(tr("Ideal delta-v"), Quantity.VELOCITY)
        self.liftoff = Metric(tr("Liftoff mass"), Quantity.MASS)
        self.tw = Metric(tr("Liftoff thrust / weight"), unit="", digits=3)
        layout.addWidget(metric_row(self.total, self.liftoff, self.tw))
        self.breakdown = ResultTable(self._breakdown_headers())
        layout.addWidget(self.breakdown)
        self.plot = PlotCanvas(self._render, None, "")
        # The bar needs this much to stay readable in a short window
        self.plot.setMinimumHeight(130)
        layout.addWidget(self.plot, 1)
        layout.addWidget(
            hint(
                tr("Tsiolkovsky delta-v with vacuum Isp; gravity and drag losses are not included.")
            )
        )
        self.payload.changed_si.connect(lambda _v: self._compute())
        self._vehicle = None
        self._load_preset()
        UNITS.changed.connect(lambda _system: self._convert_table())

    @staticmethod
    def _breakdown_headers() -> list[str]:
        return [
            tr("Stage"),
            tr("Delta-v  [{unit}]", unit=UNITS.unit(Quantity.VELOCITY)),
            tr("Burn time  [s]"),
            tr("T/W at ignition"),
            tr("Mass ratio"),
        ]

    def _convert_table(self) -> None:
        """Rewrite the editable table in the units of the new system."""
        try:
            configs = self._configs()  # still read with the old scales
        except ValueError:
            configs = None
        self._mass_scale, _, self._thrust_scale, _ = self._scales()
        self.table.setHorizontalHeaderLabels(self._columns())
        self.breakdown.setHorizontalHeaderLabels(self._breakdown_headers())
        if configs is None:
            self._compute()
            return
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.blockSignals(False)
        for c in configs:
            self._add_stage(
                c["name"],
                c["dry_mass"],
                c["propellant_mass"],
                c["num_engines"],
                c["thrust_vac_per_engine"],
                c["isp_sl"],
                c["isp_vac"],
            )

    def _add_stage(
        self,
        name: str,
        dry_mass: float,
        propellant_mass: float,
        engines: int,
        thrust_vac: float,
        isp_sl: float,
        isp_vac: float,
    ) -> None:
        """Add a row from SI values."""
        self._add_row(
            [
                name,
                dry_mass / self._mass_scale,
                propellant_mass / self._mass_scale,
                engines,
                thrust_vac / self._thrust_scale,
                isp_sl,
                isp_vac,
            ]
        )

    def _add_row(self, values) -> None:
        self.table.blockSignals(True)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value) if not isinstance(value, float) else f"{value:g}")
            if col:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(row, col, item)
        self.table.blockSignals(False)
        self._compute()

    def _load_preset(self) -> None:
        kind = self.preset.value()
        if kind == "small":
            vehicle = create_custom_vehicle(
                [
                    {
                        "name": "Stage 1",
                        "dry_mass": 2000.0,
                        "propellant_mass": 20_000.0,
                        "thrust_sl_per_engine": 300e3,
                        "thrust_vac_per_engine": 330e3,
                        "isp_sl": 270.0,
                        "isp_vac": 295.0,
                    },
                    {
                        "name": "Stage 2",
                        "dry_mass": 500.0,
                        "propellant_mass": 5000.0,
                        "thrust_vac_per_engine": 50e3,
                        "isp_vac": 320.0,
                    },
                ],
                payload_mass=250.0,
            )
        else:
            vehicle = (
                create_medium_lift_reference()
                if kind == "medium"
                else create_heavy_lift_reference()
            )
            vehicle.payload_mass = 10_000.0 if kind == "medium" else 40_000.0
        self.table.setRowCount(0)
        for stage in vehicle.stages:
            e = stage.engine
            self._add_stage(
                stage.name,
                stage.dry_mass,
                stage.propellant_mass,
                e.num_engines,
                e.thrust_vac_per_engine,
                e.isp_sl,
                e.isp_vac,
            )
        self.payload.set_value_si(vehicle.payload_mass)
        self._compute()

    def _configs(self) -> list[dict]:
        configs = []
        for row in range(self.table.rowCount()):

            def cell(c: int, row: int = row) -> str:
                item = self.table.item(row, c)
                return item.text() if item else "0"

            isp_vac = float(cell(6))
            isp_sl = float(cell(5))
            thrust_vac = float(cell(4)) * self._thrust_scale
            configs.append(
                {
                    "name": cell(0),
                    "dry_mass": float(cell(1)) * self._mass_scale,
                    "propellant_mass": float(cell(2)) * self._mass_scale,
                    "num_engines": int(float(cell(3))),
                    "thrust_vac_per_engine": thrust_vac,
                    "thrust_sl_per_engine": thrust_vac * isp_sl / isp_vac if isp_vac else 0.0,
                    "isp_sl": isp_sl,
                    "isp_vac": isp_vac,
                }
            )
        return configs

    def _compute(self) -> None:
        try:
            vehicle = create_custom_vehicle(self._configs(), payload_mass=self.payload.value_si())
        except (ValueError, KeyError, ZeroDivisionError):
            self.total.set_value(None)
            return
        self._vehicle = vehicle
        breakdown = vehicle.get_stage_delta_v_breakdown()
        masses = []
        above = vehicle.payload_mass
        for stage in reversed(vehicle.stages):
            masses.append(above + stage.dry_mass + stage.propellant_mass)
            above = masses[-1]
        masses = masses[::-1]
        rows = []
        for i, (stage, (name, dv)) in enumerate(zip(vehicle.stages, breakdown, strict=True)):
            e = stage.engine
            thrust = e.total_thrust_sl if i == 0 and e.total_thrust_sl > 0 else e.total_thrust_vac
            burn = stage.propellant_mass / e.get_mass_flow_rate()
            ratio = masses[i] / (masses[i] - stage.propellant_mass)
            rows.append(
                [name, UNITS.show(dv, Quantity.VELOCITY), burn, thrust / (masses[i] * G0), ratio]
            )
        self.breakdown.set_rows(rows)
        self._fit(self.table, 170)
        self._fit(self.breakdown, 150)
        self.total.set_value(vehicle.get_total_delta_v())
        self.liftoff.set_value(masses[0])
        self.tw.set_value(rows[0][3] if rows else None)
        self._breakdown = breakdown
        self.plot.refresh()

    @staticmethod
    def _fit(table: QTableWidget, limit: int) -> None:
        """Size a table to its rows so the plot below keeps its room."""
        rows = sum(table.rowHeight(r) for r in range(table.rowCount()))
        height = table.horizontalHeader().height() + rows + 2 * table.frameWidth() + 2
        table.setFixedHeight(min(limit, max(height, 60)))

    def _render(self, figure) -> None:
        p = theme.current()
        ax = figure.add_subplot(111)
        left = 0.0
        unit = UNITS.unit(Quantity.VELOCITY)
        for i, (name, dv_si) in enumerate(self._breakdown):
            dv = UNITS.show(dv_si, Quantity.VELOCITY)
            color = p.signal if i == 0 else p.series[min(i, len(p.series) - 1)]
            ax.barh([0], [dv], left=left, color=color, height=0.5)
            ax.text(
                left + dv / 2,
                0,
                f"{name}\n{dv:,.0f} {unit}",
                ha="center",
                va="center",
                fontsize=8,
                color=p.bg,
            )
            left += dv
        leo = UNITS.show(9400.0, Quantity.VELOCITY)
        for target_si, label in (
            (7800.0, tr("LEO orbital velocity")),
            (9400.0, tr("LEO incl. typical losses")),
        ):
            target = UNITS.show(target_si, Quantity.VELOCITY)
            # Drawn above and below the bar so they never cross a stage label
            for low, high in ((-0.5, -0.27), (0.27, 0.6)):
                ax.plot(
                    [target, target],
                    [low, high],
                    color=p.line_strong,
                    linewidth=0.8,
                    linestyle=(0, (4, 3)),
                )
            ax.text(target, 0.4, f" {label}", fontsize=8, color=p.muted)
        ax.set_ylim(-0.5, 0.6)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.set_xlabel(tr("Cumulative ideal delta-v  [{unit}]", unit=unit))
        ax.set_xlim(0, max(left, leo) * 1.08)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
