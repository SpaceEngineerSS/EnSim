"""Analysis section: sweeps, optimisation, uncertainty, MOC contour, comparison."""

from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ensim.core.analysis import SWEEP_PARAMETERS, sweep_engine
from ensim.core.engine_uq import EngineUncertainty, propagate_engine_uncertainty
from ensim.core.moc_solver import export_contour_csv, export_mesh_vtk, generate_mln_contour
from ensim.core.optimization import (
    TrajectoryConstraints,
    optimize_engine_parameters,
    optimize_expansion_ratio,
    optimize_gravity_turn,
    optimize_stage_mass_allocation,
)
from ensim.utils.units import Quantity, UnitSystem

from .. import theme
from ..i18n import core_text, tr
from ..units import UNITS, fmt
from ..widgets.controls import (
    Choice,
    Form,
    Metric,
    NumberField,
    ResultTable,
    fit_side,
    hint,
    primary_button,
)
from ..widgets.plot import PlotCanvas
from ..workspace import Workspace
from .base import Section, caption, metric_row, tabs


def _side(form: QWidget) -> QWidget:
    side = QWidget()
    layout = QVBoxLayout(side)
    layout.setContentsMargins(18, 12, 12, 12)
    layout.addWidget(form)
    layout.addStretch()
    fit_side(side)
    return side


class AnalysisSection(Section):
    title = tr("Analysis")
    icon_name = "analysis"

    def build(self) -> None:
        self.sweep = SweepView(self.workspace)
        self.optimize = OptimizeView(self.workspace)
        self.uncertainty = UncertaintyView(self.workspace)
        self.moc = MocView(self.workspace)
        self.compare = CompareView(self.workspace)
        self._root.addWidget(
            tabs(
                (tr("Sweep"), self.sweep),
                (tr("Optimise"), self.optimize),
                (tr("Uncertainty"), self.uncertainty),
                (tr("MOC contour"), self.moc),
                (tr("Compare"), self.compare),
            )
        )

    def restyle(self) -> None:
        if self.built:
            for view in (self.sweep, self.optimize, self.uncertainty, self.moc, self.compare):
                view.plot.restyle()


class SweepView(QWidget):
    """One engine input varied, everything else from the Engine section."""

    def __init__(self, workspace: Workspace):
        super().__init__()
        self.workspace = workspace
        self._result = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = Form()
        self.parameter = form.add(
            tr("Vary"), Choice([(core_text(label), key) for key, label in SWEEP_PARAMETERS.items()])
        )
        self.start = form.add(tr("From"), NumberField(2.0, 0.01, 1e9, decimals=3, step=0.1))
        self.end = form.add(tr("To"), NumberField(4.0, 0.01, 1e9, decimals=3, step=0.1))
        self.steps = QSpinBox()
        self.steps.setRange(3, 200)
        self.steps.setValue(21)
        form.add(tr("Points"), self.steps)
        self.unit_hint = hint("")
        form.span(self.unit_hint)
        self.run_button = primary_button(tr("Run sweep"), "run")
        self.run_button.clicked.connect(self.run)
        form.span(self.run_button)
        form.span(hint(tr("Chamber equilibrium is solved again at every point.")))
        self.parameter.currentIndexChanged.connect(self._defaults)
        layout.addWidget(_side(form))
        self.plot = PlotCanvas(self._render, self._data, tr("Choose an input and run the sweep."))
        layout.addWidget(self.plot, 1)
        self._defaults()
        # The pressure range is typed in the display unit, so start it afresh
        UNITS.changed.connect(lambda _system: self._defaults())

    def _defaults(self) -> None:
        e = self.workspace.data.engine
        key = self.parameter.value()
        if key == "of_ratio":
            self.start.set_value_si(max(0.3, 0.6 * e.of_ratio))
            self.end.set_value_si(1.5 * e.of_ratio)
            self.unit_hint.setText(tr("Mass ratio of oxidizer to fuel."))
        elif key == "chamber_pressure":
            pressure = UNITS.show(e.chamber_pressure_bar * 1e5, Quantity.PRESSURE)
            floor = UNITS.show(2e5, Quantity.PRESSURE)
            self.start.set_value_si(max(floor, 0.3 * pressure))
            self.end.set_value_si(2.0 * pressure)
            self.unit_hint.setText(tr("Values in {unit}.", unit=UNITS.unit(Quantity.PRESSURE)))
        else:
            self.start.set_value_si(max(2.0, 0.3 * e.expansion_ratio))
            self.end.set_value_si(3.0 * e.expansion_ratio)
            self.unit_hint.setText(tr("Exit to throat area."))

    def run(self) -> None:
        try:
            inputs = self.workspace.engine_inputs()
        except ValueError as error:
            self.workspace.message.emit(str(error))
            return
        key = self.parameter.value()
        values = np.linspace(self.start.value_si(), self.end.value_si(), self.steps.value())
        if key == "chamber_pressure":
            values = np.array([UNITS.read(float(v), Quantity.PRESSURE) for v in values])
        self.run_button.setEnabled(False)
        self.workspace.tasks.submit(
            "sweep",
            lambda ctx: sweep_engine(
                inputs, key, values, progress=ctx.progress, cancel=ctx.cancelled
            ),
            on_result=self._done,
            on_error=self._failed,
            on_cancel=lambda: self.run_button.setEnabled(True),
        )

    def _failed(self, message: str) -> None:
        self.run_button.setEnabled(True)
        self.workspace.message.emit(tr("Sweep failed: {message}", message=message))

    def _done(self, result) -> None:
        self.run_button.setEnabled(True)
        self._result = result
        self.workspace.results["sweep"] = result
        self.plot.refresh()

    def _x(self):
        r = self._result
        if r.parameter != "chamber_pressure":
            return r.values
        return np.array([UNITS.show(float(v), Quantity.PRESSURE) for v in r.values])

    def _data(self):
        r = self._result
        return {
            r.parameter: r.values, "chamber_temperature_k": r.chamber_temperature, "c_star_m_s": r.c_star,
            "isp_vacuum_s": r.isp_vacuum, "isp_sea_level_s": r.isp_sea_level, "thrust_vacuum_n": r.thrust_vacuum,
        }  # fmt: skip

    def _render(self, figure) -> None:
        p = theme.current()
        r = self._result
        x = self._x()
        label = core_text(SWEEP_PARAMETERS[r.parameter]) + (
            f"  [{UNITS.unit(Quantity.PRESSURE)}]" if r.parameter == "chamber_pressure" else ""
        )
        axes = figure.subplots(2, 2, sharex=True).ravel()
        axes[0].plot(x, r.isp_vacuum, color=p.signal, label=tr("vacuum"))
        axes[0].plot(x, r.isp_sea_level, color=p.series[1], label=tr("sea level"))
        axes[0].set_ylabel("Isp  [s]")
        axes[0].legend()
        axes[1].plot(
            x,
            [UNITS.show(t, Quantity.TEMPERATURE) for t in r.chamber_temperature],
            color=p.series[2],
        )
        axes[1].set_ylabel(f"Tc  [{UNITS.unit(Quantity.TEMPERATURE)}]")
        axes[2].plot(x, [UNITS.show(c, Quantity.VELOCITY) for c in r.c_star], color=p.series[1])
        axes[2].set_ylabel(f"c*  [{UNITS.unit(Quantity.VELOCITY)}]")
        axes[3].plot(x, r.molecular_weight, color=p.series[3])
        axes[3].set_ylabel(tr("Molar mass  [g/mol]"))
        best = int(np.nanargmax(r.isp_vacuum))
        for ax in axes:
            ax.axvline(x[best], color=p.line_strong, linewidth=0.8, linestyle=(0, (3, 3)))
        for ax in axes[2:]:
            ax.set_xlabel(label)
        axes[0].set_title(
            tr("Peak vacuum Isp {isp:.1f} s at {value}", isp=r.isp_vacuum[best], value=fmt(x[best]))
        )


# Result rows of the optimisers: key -> (label, quantity or unit text)
_OPTIMUM_ROWS: dict[str, tuple[str, Quantity | str]] = {
    "area_ratio": (tr("Area ratio"), ""),
    "exit_mach": (tr("Exit Mach"), ""),
    "exit_pressure": (tr("Exit pressure"), Quantity.PRESSURE),
    "exit_to_ambient_pressure": (tr("Exit / ambient pressure"), ""),
    "thrust_coefficient_vacuum": (tr("Cf vacuum"), ""),
    "thrust_coefficient_low": (tr("Cf at the lower altitude"), ""),
    "isp_vacuum": (tr("Isp vacuum"), "s"),
    "isp_low": (tr("Isp at the lower altitude"), "s"),
    "chamber_pressure": (tr("Chamber pressure"), Quantity.PRESSURE),
    "mixture_ratio": (tr("O/F ratio"), ""),
    "chamber_temperature": (tr("Chamber temperature"), Quantity.TEMPERATURE),
    "throat_area": (tr("Throat area"), Quantity.AREA),
    "throat_diameter": (tr("Throat diameter"), Quantity.LENGTH),
    "estimated_isp": (tr("Isp vacuum"), "s"),
    "c_star": ("c*", Quantity.VELOCITY),
    "thrust_coefficient": (tr("Cf vacuum"), ""),
    "gamma": (tr("Gamma, chamber"), ""),
    "mean_molecular_weight": (tr("Molar mass"), "g/mol"),
    "expansion_ratio": (tr("Area ratio"), ""),
    "propellant_fractions": (tr("Propellant share per stage"), ""),
    "propellant_masses": (tr("Propellant per stage"), Quantity.MASS),
    "total_delta_v": (tr("Total delta-v"), Quantity.VELOCITY),
    "kickoff_altitude": (tr("Kick altitude"), Quantity.LENGTH),
    "kickoff_angle": (tr("Kick angle"), "deg"),
    "pitch_rate_deg_s": (tr("Pitch rate"), "deg/s"),
    "final_altitude": (tr("Burnout altitude"), Quantity.LENGTH),
    "final_velocity": (tr("Burnout speed"), Quantity.VELOCITY),
    "final_horizontal_velocity": (tr("Horizontal speed"), Quantity.VELOCITY),
    "final_vertical_velocity": (tr("Vertical speed"), Quantity.VELOCITY),
    "final_flight_path_angle_deg": (tr("Flight path angle"), "deg"),
    "downrange": (tr("Downrange"), Quantity.LENGTH),
    "max_dynamic_pressure": (tr("Max dynamic pressure"), Quantity.PRESSURE),
    "max_acceleration_g": (tr("Max acceleration"), "g"),
    "burn_time": (tr("Burn time"), "s"),
}


def optimum_rows(params: dict) -> list[list]:
    """Table rows for an optimiser result, in display units with their unit."""
    rows = []
    for key, (label, kind) in _OPTIMUM_ROWS.items():
        value = params.get(key)
        if value is None:
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        if key == "mean_molecular_weight":
            values = [1000.0 * v for v in values]
        if key == "throat_diameter":
            # Hardware reads better in millimetres or inches
            unit = "mm" if UNITS.system == UnitSystem.SI else "in"
            values = [UNITS.show(float(v), kind, unit) for v in values]
        elif isinstance(kind, Quantity):
            values = [UNITS.show(float(v), kind) for v in values]
            unit = UNITS.unit(kind)
        else:
            unit = kind
        text = ", ".join(fmt(float(v)) for v in values)
        rows.append([label, f"{text} {unit}".strip()])
    return rows


class OptimizeView(QWidget):
    """Four optimisation problems behind one selector."""

    def __init__(self, workspace: Workspace):
        super().__init__()
        self.workspace = workspace
        self._result = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        selector = Form()
        self.problem = selector.add(
            tr("Problem"),
            Choice(
                [
                    (tr("Nozzle area ratio"), "nozzle"),
                    (tr("Engine design point"), "engine"),
                    (tr("Stage propellant split"), "stages"),
                    (tr("Gravity-turn ascent"), "ascent"),
                ]
            ),
        )
        left_layout.addWidget(_side(selector))
        self.forms = QStackedWidget()
        self.forms.addWidget(_side(self._nozzle_form()))
        self.forms.addWidget(_side(self._engine_form()))
        self.forms.addWidget(_side(self._stage_form()))
        self.forms.addWidget(_side(self._ascent_form()))
        left_layout.addWidget(self.forms, 1)
        self.run_button = primary_button(tr("Optimise"), "run")
        self.run_button.clicked.connect(self.run)
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(18, 0, 12, 14)
        holder_layout.addWidget(self.run_button)
        left_layout.addWidget(holder)
        fit_side(left)
        self.problem.currentIndexChanged.connect(self.forms.setCurrentIndex)
        layout.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 12, 18, 12)
        self.message = caption("")
        right_layout.addWidget(self.message)
        self.message.setWordWrap(True)
        self.table = ResultTable([tr("Quantity"), tr("Value")])
        self.table.setMaximumHeight(300)
        right_layout.addWidget(self.table)
        self.plot = PlotCanvas(self._render, None, tr("Pick a problem and optimise."))
        right_layout.addWidget(self.plot, 1)
        layout.addWidget(right, 1)
        UNITS.changed.connect(lambda _system: self._show_rows())

    def _show_rows(self) -> None:
        if self._result is not None:
            self.table.set_rows(optimum_rows(self._result.optimal_params))

    def _nozzle_form(self) -> QWidget:
        form = Form()
        self.n_weight = form.add(
            tr("Vacuum weight"),
            NumberField(0.7, 0.0, 1.0, decimals=2, step=0.05),
            tr("Share of the objective given to vacuum Cf"),
        )
        self.n_alt = form.add(
            tr("Lower operating altitude"),
            NumberField(0.0, 0.0, 60_000.0, Quantity.LENGTH, decimals=0, step=500.0),
        )
        form.span(
            hint(
                tr(
                    "Maximises a weighted thrust coefficient between vacuum and the lower "
                    "altitude with the Engine page's model: same chamber, frozen nozzle "
                    "and efficiencies, a new area ratio."
                )
            )
        )
        return form

    def _engine_form(self) -> QWidget:
        form = Form()
        self.e_pair = form.add(
            tr("Propellants"),
            Choice(
                [
                    (f"{fuel} / {oxidizer}", (fuel, oxidizer))
                    for fuel, oxidizer in (
                        ("LCH4", "LOX"),
                        ("RP-1", "LOX"),
                        ("LH2", "LOX"),
                        ("MMH", "NTO"),
                        ("UDMH", "NTO"),
                        ("N2H4", "NTO"),
                    )
                ]
            ),
        )
        self.e_thrust = form.add(
            tr("Target thrust"), NumberField(1e6, 1e2, 1e8, Quantity.FORCE, decimals=1, step=1e4)
        )
        self.e_isp = form.add(
            tr("Target vacuum Isp"),
            NumberField(340.0, 150.0, 480.0, decimals=1, step=1.0, suffix="s"),
        )
        self.e_pc_lo = form.add(
            tr("Pc from"), NumberField(50e5, 5e5, 4e7, Quantity.PRESSURE, decimals=1, step=5e5)
        )
        self.e_pc_hi = form.add(
            tr("Pc to"), NumberField(250e5, 5e5, 4e7, Quantity.PRESSURE, decimals=1, step=5e5)
        )
        self.e_of_lo = form.add(tr("O/F from"), NumberField(2.4, 0.3, 20.0, decimals=2, step=0.1))
        self.e_of_hi = form.add(tr("O/F to"), NumberField(3.8, 0.3, 20.0, decimals=2, step=0.1))
        self.e_eps = form.add(tr("Area ratio"), NumberField(40.0, 2.0, 300.0, decimals=1, step=1.0))
        form.span(
            hint(
                tr(
                    "Finds the lowest chamber pressure and the O/F that give the vacuum Isp; "
                    "the thrust then sets the throat. Ideal engine, efficiencies of one."
                )
            )
        )
        return form

    def _stage_form(self) -> QWidget:
        form = Form()
        self.s_total = form.add(
            tr("Total propellant"),
            NumberField(400_000.0, 100.0, 5e6, Quantity.MASS, decimals=0, step=1000.0),
        )
        self.s_payload = form.add(
            tr("Payload"), NumberField(10_000.0, 1.0, 2e5, Quantity.MASS, decimals=0, step=500.0)
        )
        self.s_isps = form.add(tr("Isp per stage"), QLineEdit("311, 348"))
        self.s_structure = form.add(tr("Dry fraction per stage"), QLineEdit("0.06, 0.08"))
        form.span(
            hint(
                tr("Comma-separated, bottom stage first. Dry fraction is dry mass over stage mass.")
            )
        )
        return form

    def _ascent_form(self) -> QWidget:
        form = Form()
        self.a_mass = form.add(
            tr("Liftoff mass"),
            NumberField(30_000.0, 10.0, 5e6, Quantity.MASS, decimals=0, step=1000.0),
        )
        self.a_propellant = form.add(
            tr("Propellant"),
            NumberField(24_000.0, 1.0, 5e6, Quantity.MASS, decimals=0, step=1000.0),
        )
        self.a_thrust = form.add(
            tr("Thrust"), NumberField(500e3, 1e2, 1e8, Quantity.FORCE, decimals=1, step=1e4)
        )
        self.a_isp = form.add(
            "Isp", NumberField(300.0, 100.0, 480.0, decimals=1, step=1.0, suffix="s")
        )
        self.a_target = form.add(
            tr("Burnout altitude"),
            NumberField(95_000.0, 1000.0, 1e6, Quantity.LENGTH, decimals=0, step=5000.0),
        )
        self.a_fpa = form.add(
            tr("Burnout flight path angle"),
            NumberField(20.0, 0.0, 89.0, decimals=1, step=1.0, suffix="deg"),
            tr("Angle of the velocity above the horizon when the propellant runs out"),
        )
        self.a_qmax = form.add(
            tr("Dynamic pressure limit"),
            NumberField(50_000.0, 1000.0, 2e5, Quantity.PRESSURE, decimals=3, step=1000.0),
        )
        form.span(
            hint(
                tr(
                    "Planar point-mass ascent at constant thrust, no drag. Searches kick "
                    "altitude, kick angle and pitch rate; burnout speed follows from the vehicle."
                )
            )
        )
        return form

    def run(self) -> None:
        problem = self.problem.value()
        ws = self.workspace
        try:
            if problem == "nozzle":
                if ws.result is None:
                    raise ValueError(
                        tr("Run the engine first; the nozzle is sized for that chamber")
                    )
                if not ws.engine_is_current():
                    raise ValueError(
                        tr("The engine inputs changed since the last run; run it again (F5)")
                    )
                from ensim.core.mission import atmosphere_properties

                args = {
                    "inputs": ws.result.inputs,
                    "low_ambient_pressure": atmosphere_properties(self.n_alt.value_si())[1],
                    "weight_vacuum": self.n_weight.value_si(),
                }
                work = lambda ctx: optimize_expansion_ratio(**args)  # noqa: E731
            elif problem == "engine":
                args = {
                    "target_thrust": self.e_thrust.value_si(),
                    "target_isp": self.e_isp.value_si(),
                    "propellant_type": self.e_pair.value(),
                    "chamber_pressure_range": (self.e_pc_lo.value_si(), self.e_pc_hi.value_si()),
                    "mixture_ratio_range": (self.e_of_lo.value_si(), self.e_of_hi.value_si()),
                    "expansion_ratio": self.e_eps.value_si(),
                }
                work = lambda ctx: optimize_engine_parameters(  # noqa: E731
                    **args, cancel=ctx.cancelled
                )
            elif problem == "stages":
                isps = [float(v) for v in self.s_isps.text().split(",") if v.strip()]
                structure = [float(v) for v in self.s_structure.text().split(",") if v.strip()]
                if len(isps) != len(structure) or len(isps) < 2:
                    raise ValueError(
                        tr("Give one Isp and one dry fraction per stage, at least two stages")
                    )
                args = {
                    "total_propellant": self.s_total.value_si(),
                    "num_stages": len(isps),
                    "payload_mass": self.s_payload.value_si(),
                    "stage_isps": isps,
                    "structural_coefficients": structure,
                }
                work = lambda ctx: optimize_stage_mass_allocation(**args)  # noqa: E731
            else:
                if self.a_propellant.value_si() >= self.a_mass.value_si():
                    raise ValueError(tr("Propellant must be less than the liftoff mass"))
                constraints = TrajectoryConstraints(
                    target_altitude=self.a_target.value_si(),
                    target_velocity=None,
                    target_flight_path_angle=float(np.radians(self.a_fpa.value_si())),
                    max_dynamic_pressure=self.a_qmax.value_si(),
                    max_acceleration=float("inf"),
                )
                args = {
                    "vehicle_mass": self.a_mass.value_si(),
                    "thrust": self.a_thrust.value_si(),
                    "isp": self.a_isp.value_si(),
                    "propellant_mass": self.a_propellant.value_si(),
                    "constraints": constraints,
                }
                work = lambda ctx: optimize_gravity_turn(  # noqa: E731
                    **args, cancel=ctx.cancelled
                )
        except ValueError as error:
            self.message.setText(str(error))
            return
        self.run_button.setEnabled(False)
        self.message.setText(tr("Optimising…"))
        self.workspace.tasks.submit(
            f"optimise-{problem}",
            work,
            on_result=self._done,
            on_error=self._failed,
            on_cancel=self._cancelled,
        )

    def _cancelled(self) -> None:
        self.run_button.setEnabled(True)
        self.message.setText(tr("Cancelled."))

    def _failed(self, message: str) -> None:
        self.run_button.setEnabled(True)
        self.message.setText(tr("Failed: {message}", message=message))

    def _done(self, result) -> None:
        self.run_button.setEnabled(True)
        self._result = result
        self.message.setText(str(result.message))
        self._show_rows()
        self.plot.refresh(has_data=bool(result.convergence_history))

    def _render(self, figure) -> None:
        p = theme.current()
        history = np.asarray(self._result.convergence_history, dtype=float)
        ax = figure.add_subplot(111)
        ax.plot(np.arange(1, len(history) + 1), history, color=p.signal, marker="o", markersize=2)
        ax.set_xlabel(tr("Evaluation"))
        ax.set_ylabel(tr("Objective"))
        ax.set_title(tr("Convergence"))


class UncertaintyView(QWidget):
    """Monte Carlo on the engine model around the last engine run."""

    def __init__(self, workspace: Workspace):
        super().__init__()
        self.workspace = workspace
        self._result = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = Form()

        def scatter(label: str, value: float, limit: float) -> NumberField:
            return form.add(
                label, NumberField(100 * value, 0.0, 100 * limit, decimals=2, step=0.25, suffix="%")
            )

        self.pc_sigma = scatter(tr("Chamber pressure 1-sigma"), 0.02, 0.15)
        self.at_sigma = scatter(tr("Throat area 1-sigma"), 0.01, 0.3)
        self.of_sigma = scatter(tr("O/F ratio 1-sigma"), 0.01, 0.15)
        self.cstar_sigma = scatter(tr("c* efficiency 1-sigma"), 0.005, 0.1)
        self.cf_sigma = scatter(tr("Cf efficiency 1-sigma"), 0.005, 0.1)
        self.samples = QSpinBox()
        self.samples.setRange(100, 200_000)
        self.samples.setValue(5000)
        form.add(tr("Samples"), self.samples)
        self.threshold = form.add(
            tr("Minimum thrust"),
            NumberField(0.0, 0.0, 1e9, Quantity.FORCE, decimals=1),
            tr("Reliability = share of samples above this; 0 to skip"),
        )
        self.seed = QSpinBox()
        self.seed.setRange(0, 999_999)
        self.seed.setValue(7)
        form.add(tr("Seed"), self.seed)
        self.run_button = primary_button(tr("Propagate"), "run")
        self.run_button.clicked.connect(self.run)
        form.span(self.run_button)
        form.span(
            hint(
                tr(
                    "Same model as the Engine page, at its ambient pressure. "
                    "The inputs scatter independently around the last engine run."
                )
            )
        )
        layout.addWidget(_side(form))
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.m_thrust = Metric(tr("Thrust mean"), Quantity.FORCE)
        self.m_thrust_sd = Metric(tr("Thrust 1-sigma"), Quantity.FORCE)
        self.m_isp = Metric(tr("Isp mean"), unit="s")
        self.m_isp_sd = Metric(tr("Isp 1-sigma"), unit="s", digits=3)
        self.m_rel = Metric(tr("Reliability"), unit="", digits=4)
        right_layout.addWidget(
            metric_row(self.m_thrust, self.m_thrust_sd, self.m_isp, self.m_isp_sd, self.m_rel)
        )
        self.note = caption("")
        right_layout.addWidget(self.note)
        self.plot = PlotCanvas(self._render, self._data, tr("Run the engine, then propagate."))
        right_layout.addWidget(self.plot, 1)
        layout.addWidget(right, 1)
        UNITS.changed.connect(lambda _system: self._show_note())

    def run(self) -> None:
        r = self.workspace.current_result()
        if r is None:
            return
        if r.inputs.throat_area is None:
            self.workspace.message.emit(tr("Uncertainty propagation needs a throat area"))
            return
        engine_inputs = r.inputs
        uncertainty = EngineUncertainty(
            chamber_pressure=self.pc_sigma.value_si() / 100.0,
            throat_area=self.at_sigma.value_si() / 100.0,
            of_ratio=self.of_sigma.value_si() / 100.0,
            eta_cstar=self.cstar_sigma.value_si() / 100.0,
            eta_cf=self.cf_sigma.value_si() / 100.0,
        )
        threshold = self.threshold.value_si() or None
        samples, seed = self.samples.value(), self.seed.value()
        self.run_button.setEnabled(False)
        self.workspace.tasks.submit(
            "uncertainty",
            lambda ctx: propagate_engine_uncertainty(
                engine_inputs,
                uncertainty,
                samples,
                threshold,
                seed,
                progress=ctx.progress,
                cancelled=ctx.cancelled,
            ),
            on_result=self._done,
            on_error=self._failed,
            on_cancel=self._cancelled,
        )

    def _cancelled(self) -> None:
        self.run_button.setEnabled(True)
        self.workspace.message.emit(tr("Uncertainty propagation cancelled"))

    def _failed(self, message: str) -> None:
        self.run_button.setEnabled(True)
        self.workspace.message.emit(
            tr("Uncertainty propagation failed: {message}", message=message)
        )

    def _done(self, result) -> None:
        self.run_button.setEnabled(True)
        self._result = result
        self.m_thrust.set_value(result.thrust_mean)
        self.m_thrust_sd.set_value(result.thrust_std)
        self.m_isp.set_value(result.isp_mean)
        self.m_isp_sd.set_value(result.isp_std)
        self.m_rel.set_value(result.reliability)
        self._show_note()
        self.plot.refresh()

    def _show_note(self) -> None:
        result = self._result
        if result is None:
            return
        self.note.setText(
            tr(
                "Nominal {thrust} {unit}, {isp:.1f} s"
                "  ·  {solves} engine solutions, "
                "interpolation within {error:.1g} %",
                thrust=fmt(UNITS.show(result.nominal_thrust, Quantity.FORCE)),
                unit=UNITS.unit(Quantity.FORCE),
                isp=result.nominal_isp,
                solves=result.engine_solves,
                error=max(result.surface_error, 1e-6) * 100,
            )
        )

    def _data(self):
        r = self._result
        return {
            "thrust_n": r.thrust_distribution,
            "isp_s": r.isp_distribution,
            "c_star_m_s": r.cstar_distribution,
        }

    def _render(self, figure) -> None:
        p = theme.current()
        r = self._result
        ax1, ax2 = figure.subplots(1, 2)
        ax1.hist(
            [UNITS.show(t, Quantity.FORCE) for t in r.thrust_distribution],
            bins=50,
            color=p.signal,
            alpha=0.85,
        )
        ax1.set_xlabel(tr("Thrust  [{unit}]", unit=UNITS.unit(Quantity.FORCE)))
        ax1.set_ylabel(tr("Samples"))
        ax2.hist(r.isp_distribution, bins=50, color=p.series[1], alpha=0.85)
        ax2.set_xlabel("Isp  [s]")
        ax1.set_title(tr("{count} samples", count=r.n_samples))


class MocView(QWidget):
    """Planar minimum-length nozzle by the method of characteristics."""

    def __init__(self, workspace: Workspace):
        super().__init__()
        self.workspace = workspace
        self._contour = self._mesh = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = Form()
        self.mach = form.add(tr("Exit Mach"), NumberField(3.0, 1.1, 8.0, decimals=3, step=0.1))
        self.gamma = form.add(tr("Gamma"), NumberField(1.2, 1.05, 1.67, decimals=4, step=0.01))
        self.lines = QSpinBox()
        self.lines.setRange(4, 120)
        self.lines.setValue(30)
        form.add(tr("Characteristics"), self.lines)
        self.from_engine = QPushButton(tr("Use engine exit Mach and gamma"))
        self.from_engine.clicked.connect(self._from_engine)
        form.span(self.from_engine)
        self.run_button = primary_button(tr("Generate contour"), "run")
        self.run_button.clicked.connect(self.run)
        form.span(self.run_button)
        export_csv = QPushButton(tr("Export contour CSV…"))
        export_vtk = QPushButton(tr("Export mesh VTK…"))
        export_csv.clicked.connect(self._export_csv)
        export_vtk.clicked.connect(self._export_vtk)
        form.span(export_csv)
        form.span(export_vtk)
        form.span(
            hint(
                tr("Planar, inviscid, calorically perfect, sharp throat. Not an axisymmetric bell.")
            )
        )
        layout.addWidget(_side(form))
        self.plot = PlotCanvas(self._render, self._data, tr("Generate a contour."))
        layout.addWidget(self.plot, 1)

    def _from_engine(self) -> None:
        r = self.workspace.current_result()
        if r is None:
            return
        self.mach.set_value_si(min(8.0, r.vacuum.exit_mach))
        self.gamma.set_value_si(r.gamma)

    def run(self) -> None:
        mach, gamma, lines = self.mach.value_si(), self.gamma.value_si(), self.lines.value()
        self.run_button.setEnabled(False)
        self.workspace.tasks.submit(
            "moc",
            lambda ctx: generate_mln_contour(
                M_exit=mach, gamma=gamma, throat_radius=1.0, n_char_lines=lines
            ),
            on_result=self._done,
            on_error=self._failed,
        )

    def _failed(self, message: str) -> None:
        self.run_button.setEnabled(True)
        self.workspace.message.emit(tr("MOC failed: {message}", message=message))

    def _done(self, outcome) -> None:
        self.run_button.setEnabled(True)
        self._contour, self._mesh = outcome
        self.plot.refresh()

    def _data(self):
        c = self._contour
        return {"x_over_rt": c.x, "y_over_rt": c.y, "mach": c.M, "theta_rad": c.theta}

    def _render(self, figure) -> None:
        from matplotlib.collections import LineCollection

        p = theme.current()
        c, mesh = self._contour, self._mesh
        ax = figure.add_subplot(111)
        segments = []
        families = mesh.points
        for diagonal in range(1, len(families) + 1):
            pts = [
                families[f][diagonal - f]
                for f in range(diagonal + 1)
                if f < len(families) and diagonal - f < len(families[f])
            ]
            if len(pts) > 1:
                segments.append([(pt.x, pt.y) for pt in pts])
        for family in families:
            if len(family) > 1:
                segments.append([(pt.x, pt.y) for pt in family])
        mirrored = [[(x, -y) for x, y in seg] for seg in segments]
        ax.add_collection(LineCollection(segments + mirrored, colors=p.line_strong, linewidths=0.5))
        ax.plot(c.x, c.y, color=p.signal, linewidth=1.6)
        ax.plot(c.x, -c.y, color=p.signal, linewidth=1.6)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(tr("x / throat half-height"))
        ax.set_ylabel(tr("y / throat half-height"))
        ax.set_title(
            tr(
                "Exit Mach {mach:.2f}, length {length:.2f}, area ratio {ratio:.2f}",
                mach=c.M_exit,
                length=c.length,
                ratio=c.exit_radius / c.throat_radius,
            )
        )

    def _export_csv(self) -> None:
        if self._contour is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Export contour"), "moc_contour.csv", "CSV (*.csv)"
        )
        if path:
            export_contour_csv(self._contour, path)

    def _export_vtk(self) -> None:
        if self._mesh is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Export mesh"), "moc_mesh.vtk", "VTK (*.vtk)"
        )
        if path:
            export_mesh_vtk(self._mesh, path)


class CompareView(QWidget):
    """Pinned engine results side by side."""

    def __init__(self, workspace: Workspace):
        super().__init__()
        self.workspace = workspace
        self._pins: list[dict] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        bar = QHBoxLayout()
        self.label = QLineEdit()
        self.label.setPlaceholderText(tr("Label for the current engine result"))
        pin = QPushButton(tr("Pin current result"))
        pin.clicked.connect(self.pin)
        clear = QPushButton(tr("Clear"))
        clear.clicked.connect(self.clear)
        bar.addWidget(self.label, 1)
        bar.addWidget(pin)
        bar.addWidget(clear)
        layout.addLayout(bar)
        self.table = ResultTable(self._headers())
        self.table.setMaximumHeight(220)
        UNITS.changed.connect(lambda _system: self._refresh())
        layout.addWidget(self.table)
        self.plot = PlotCanvas(
            self._render, None, tr("Pin two or more engine results to compare them.")
        )
        layout.addWidget(self.plot, 1)

    @staticmethod
    def _headers() -> list[str]:
        return [
            tr("Label"),
            tr("Propellants"),
            "O/F",
            f"Pc  [{UNITS.unit(Quantity.PRESSURE)}]",
            tr("Area ratio"),
            f"Tc  [{UNITS.unit(Quantity.TEMPERATURE)}]",
            f"c*  [{UNITS.unit(Quantity.VELOCITY)}]",
            tr("Isp vac  [s]"),
            tr("Isp SL  [s]"),
        ]

    def pin(self) -> None:
        try:
            snap = self.workspace.snapshot()
        except ValueError as error:
            self.workspace.message.emit(str(error))
            return
        snap["label"] = self.label.text().strip() or tr(
            "Result {number}", number=len(self._pins) + 1
        )
        self._pins.append(snap)
        self.label.clear()
        self._refresh()

    def clear(self) -> None:
        self._pins.clear()
        self._refresh()

    def _refresh(self) -> None:
        rows = []
        for s in self._pins:
            i = s["inputs"]
            rows.append([
                s["label"],
                tr("{pair}, shifting", pair=f"{i['fuel']}/{i['oxidizer']}")
                if i.get("nozzle_flow") == "shifting" else f"{i['fuel']}/{i['oxidizer']}",
                float(i["of_ratio"]),
                UNITS.show(i["chamber_pressure"], Quantity.PRESSURE), float(i["expansion_ratio"]),
                UNITS.show(s["chamber_temperature"], Quantity.TEMPERATURE),
                UNITS.show(s["c_star"], Quantity.VELOCITY), s["isp_vacuum"],
                s["isp_sea_level"] if s["isp_sea_level"] is not None else "–",
            ])  # fmt: skip
        self.table.setHorizontalHeaderLabels(self._headers())
        self.table.set_rows(rows)
        self.plot.refresh(has_data=len(self._pins) > 1)

    def _render(self, figure) -> None:
        p = theme.current()
        labels = [s["label"] for s in self._pins]
        vac = [s["isp_vacuum"] for s in self._pins]
        sl = [s["isp_sea_level"] or 0.0 for s in self._pins]
        ax = figure.add_subplot(111)
        index = np.arange(len(labels))
        ax.bar(index - 0.18, vac, width=0.36, color=p.signal, label=tr("vacuum"))
        ax.bar(index + 0.18, sl, width=0.36, color=p.series[1], label=tr("sea level"))
        ax.set_xticks(index, labels)
        ax.set_ylabel("Isp  [s]")
        ax.set_ylim(min(v for v in sl + vac if v > 0) * 0.85, max(vac) * 1.05)
        ax.legend()
        ax.grid(axis="x", visible=False)
