"""Engine section: operating point in, performance, nozzle and chamber out."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QSplitter, QVBoxLayout, QWidget

from ensim.core.constants import P_ATM
from ensim.core.presets import ENGINE_PRESETS
from ensim.core.propellants import (
    BUILTIN,
    FUELS,
    OXIDIZERS,
    PROPELLANTS,
    Propellant,
    custom_propellants,
)
from ensim.utils.units import Quantity, UnitSystem

from .. import theme
from ..i18n import tr
from ..units import UNITS, fmt
from ..widgets.controls import Choice, Form, Metric, NumberField, ResultTable, connect_all, hint
from ..widgets.plot import PlotCanvas
from .base import Section, caption, lazy, metric_row, tabs

if TYPE_CHECKING:
    from ensim.core.engine import EngineResult


_DEFINE = "\x00define"  # list entry that opens the dialog for a propellant of one's own


def _propellant_items(keys, role: str) -> list[tuple[str, str, str]]:
    items = []
    for key in (*keys, *(p.key for p in custom_propellants(role))):
        p = PROPELLANTS[key]
        if p.phase == "liquid":
            state = tr("liquid at {temperature:.1f} K", temperature=p.temperature)
        else:
            state = tr("vapour at 298 K")
        if key not in BUILTIN:
            state = tr(
                "{formula}, {enthalpy:g} kJ/mol at {temperature:g} K",
                formula=p.formula,
                enthalpy=p.molar_enthalpy / 1000.0,
                temperature=p.temperature,
            )
        items.append((key, key, f"{p.name}, {state}"))
    items.append((tr("Define…"), _DEFINE, tr("A propellant of your own: formula and enthalpy")))
    return items


def _hardware_unit() -> str:
    """Chamber and nozzle dimensions read better in millimetres or inches."""
    return "mm" if UNITS.system == UnitSystem.SI else "in"


class EngineSection(Section):
    title = tr("Engine")
    icon_name = "engine"
    run_label = tr("Run engine")

    def build(self) -> None:
        self._loading = False
        form = Form()

        self.preset = Choice([(tr("Custom"), None)] + [(name, name) for name in ENGINE_PRESETS])
        form.add(tr("Preset"), self.preset)
        self.preset.currentIndexChanged.connect(self._apply_preset)

        form.heading(tr("Propellants"))
        self.fuel = form.add(tr("Fuel"), Choice(_propellant_items(FUELS, "fuel")))
        self.oxidizer = form.add(tr("Oxidizer"), Choice(_propellant_items(OXIDIZERS, "oxidizer")))
        self.fuel.activated.connect(lambda _i: self._propellant_picked("fuel"))
        self.oxidizer.activated.connect(lambda _i: self._propellant_picked("oxidizer"))
        self.of_ratio = form.add(
            tr("O/F (mass)"),
            NumberField(2.6, 0.2, 30.0, decimals=3, step=0.1),
            tr("Oxidizer-to-fuel mass ratio"),
        )

        form.heading(tr("Chamber"))
        self.pc = form.add(
            tr("Chamber pressure"),
            NumberField(70e5, 2e5, 5e7, Quantity.PRESSURE, decimals=2, step=5e5),
        )
        self.throat = form.add(
            tr("Throat area"),
            NumberField(1e-2, 1e-6, 1.0, Quantity.AREA, decimals=3, step=1e-4),
            tr("Sets thrust and mass flow; Isp does not depend on it"),
        )
        self.contraction = form.add(
            tr("Contraction ratio"),
            NumberField(4.0, 1.5, 12.0, decimals=2, step=0.5),
            tr("Chamber to throat area"),
        )
        self.l_star = form.add(
            "L*",
            NumberField(1.0, 0.2, 5.0, Quantity.LENGTH, decimals=2, step=0.05),
            tr("Characteristic length: chamber volume over throat area"),
        )

        form.heading(tr("Nozzle"))
        self.eps = form.add(
            tr("Area ratio"),
            NumberField(25.0, 1.5, 400.0, decimals=1, step=1.0),
            tr("Exit to throat area"),
        )
        self.pa = form.add(
            tr("Ambient pressure"),
            NumberField(0.0, 0.0, 2e5, Quantity.PRESSURE, decimals=3, step=1e4),
            tr("Back pressure for the 'operating' column; vacuum and sea level are always shown"),
        )
        self.nozzle_flow = form.add(
            tr("Expansion"),
            Choice(
                [
                    (
                        tr("Frozen"),
                        "frozen",
                        tr("The chamber composition is kept down the nozzle: the lower bound"),
                    ),
                    (
                        tr("Shifting"),
                        "shifting",
                        tr("Chemical equilibrium at every station: the upper bound"),
                    ),
                ]
            ),
            tr("How the gas composition behaves in the nozzle; a real engine lies between the two"),
        )
        self.alpha = form.add(
            tr("Divergence half-angle"),
            NumberField(15.0, 0.0, 30.0, decimals=1, step=1.0, suffix="deg"),
            tr("Conical divergence loss (1 + cos a) / 2 on the momentum thrust"),
        )

        form.heading(tr("Efficiency"))
        self.eta_cstar = form.add(
            tr("c* efficiency"), NumberField(0.97, 0.7, 1.0, decimals=3, step=0.005)
        )
        self.eta_cf = form.add(
            tr("Cf efficiency"), NumberField(0.98, 0.7, 1.0, decimals=3, step=0.005)
        )

        self._fields = [
            self.fuel, self.oxidizer, self.of_ratio, self.pc, self.throat, self.contraction,
            self.l_star, self.eps, self.pa, self.alpha, self.eta_cstar, self.eta_cf,
            self.nozzle_flow,
        ]  # fmt: skip
        connect_all(self._fields, self._store)

        self.split(form, self._build_views())
        self.workspace.engine_result.connect(self._show_result)
        self.workspace.engine_started.connect(lambda: self.set_running(True))
        self.workspace.engine_failed.connect(lambda _m: self.set_running(False))
        self.workspace.project_loaded.connect(self.load_from_project)

    # views

    def _build_views(self) -> QWidget:
        self.m_isp_vac = Metric(tr("Isp vacuum"), unit="s")
        self.m_isp_sl = Metric(tr("Isp sea level"), unit="s")
        self.m_thrust = Metric(tr("Thrust vacuum"), Quantity.FORCE)
        self.m_cstar = Metric("c*", Quantity.VELOCITY)
        self.m_tc = Metric(tr("Chamber temperature"), Quantity.TEMPERATURE)
        self.m_mdot = Metric(tr("Mass flow"), Quantity.MASS_FLOW)

        performance = QWidget()
        layout = QVBoxLayout(performance)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(
            metric_row(
                self.m_isp_vac, self.m_isp_sl, self.m_thrust, self.m_cstar, self.m_tc, self.m_mdot
            )
        )
        split = QSplitter(Qt.Orientation.Horizontal)
        self.profile_plot = PlotCanvas(self._render_profile, self._profile_data)
        split.addWidget(self.profile_plot)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(12, 0, 18, 12)
        right_layout.addWidget(caption(tr("Operating points")))
        self.points = ResultTable(["", tr("Vacuum"), tr("Sea level"), tr("Operating")])
        right_layout.addWidget(self.points, 1)
        self.regime = hint("")
        right_layout.addWidget(self.regime)
        right.setMinimumWidth(380)  # four columns with their headers
        split.addWidget(right)
        split.setSizes([580, 420])
        layout.addWidget(split, 1)

        self.contour_plot = PlotCanvas(self._render_contour, self._contour_data)
        nozzle = QWidget()
        nozzle_layout = QVBoxLayout(nozzle)
        nozzle_layout.setContentsMargins(0, 0, 0, 0)
        nozzle_layout.addWidget(self.contour_plot, 1)
        bar = QHBoxLayout()
        bar.setContentsMargins(18, 4, 18, 10)
        self.contour_info = caption("")
        self.contour_info.setWordWrap(True)
        export = QPushButton(tr("Export contour…"))
        export.clicked.connect(self._export_contour)
        self.view3d_button = QPushButton(tr("3D view"))
        self.view3d_button.clicked.connect(self._open_3d)
        bar.addWidget(self.contour_info, 1)
        bar.addWidget(self.view3d_button)
        bar.addWidget(export)
        nozzle_layout.addLayout(bar)

        self.composition_plot = PlotCanvas(self._render_composition, self._composition_data)
        self.altitude_plot = PlotCanvas(self._render_altitude, self._altitude_data)
        self.cooling = lazy(self._make_cooling)
        self.stability = lazy(self._make_stability)

        self.views = tabs(
            (tr("Performance"), performance),
            (tr("Nozzle"), nozzle),
            (tr("Composition"), self.composition_plot),
            (tr("Altitude"), self.altitude_plot),
            (tr("Cooling"), self.cooling),
            (tr("Stability"), self.stability),
        )
        return self.views

    # inputs <-> project

    def load_from_project(self) -> None:
        if not self.built:
            return
        e = self.workspace.data.engine
        self._loading = True
        try:
            self._fill_propellants()
            self.of_ratio.set_value_si(e.of_ratio)
            self.pc.set_value_si(e.chamber_pressure_bar * 1e5)
            self.throat.set_value_si(e.throat_area_cm2 * 1e-4)
            self.contraction.set_value_si(e.contraction_ratio)
            self.l_star.set_value_si(e.characteristic_length)
            self.eps.set_value_si(e.expansion_ratio)
            self.pa.set_value_si(e.ambient_pressure_bar * 1e5)
            self.alpha.set_value_si(e.alpha_deg)
            self.nozzle_flow.set_value(e.nozzle_flow)
            self.eta_cstar.set_value_si(e.eta_cstar)
            self.eta_cf.set_value_si(e.eta_cf)
        finally:
            self._loading = False
        self._clear_results()

    # propellants of the user's own

    def _fill_propellants(self) -> None:
        """Rebuild both lists from the built-in and the registered propellants."""
        engine = self.workspace.data.engine
        for choice, keys, role, current in (
            (self.fuel, FUELS, "fuel", engine.fuel),
            (self.oxidizer, OXIDIZERS, "oxidizer", engine.oxidizer),
        ):
            choice.blockSignals(True)
            choice.clear()
            for label, data, tooltip in _propellant_items(keys, role):
                choice.addItem(label, data)
                choice.setItemData(choice.count() - 1, tooltip, Qt.ItemDataRole.ToolTipRole)
            choice.set_value(current.upper() if current.upper() in PROPELLANTS else current)
            choice.blockSignals(False)

    def _ask_propellant(self, role: str, existing: Propellant | None) -> Propellant | None:
        from ..widgets.propellant_dialog import PropellantDialog

        dialog = PropellantDialog(role, existing, self)
        return dialog.propellant if dialog.exec() else None

    def _propellant_picked(self, role: str) -> None:
        choice = self.fuel if role == "fuel" else self.oxidizer
        if choice.value() != _DEFINE:
            return
        engine = self.workspace.data.engine
        current = (engine.fuel if role == "fuel" else engine.oxidizer).upper()
        # With a custom propellant selected, the dialog opens on it for editing
        existing = PROPELLANTS.get(current) if current not in BUILTIN else None
        self.use_propellant(role, self._ask_propellant(role, existing))

    def use_propellant(self, role: str, propellant: Propellant | None) -> None:
        """Select a registered custom propellant, or go back to the project's on None."""
        self._fill_propellants()
        if propellant is None:
            return
        choice = self.fuel if role == "fuel" else self.oxidizer
        choice.blockSignals(True)
        choice.set_value(propellant.key)
        choice.blockSignals(False)
        self._store()
        # The same key with a new definition is a change too
        self.workspace.propellant_redefined()

    def _store(self) -> None:
        if self._loading or _DEFINE in (self.fuel.value(), self.oxidizer.value()):
            return
        self.workspace.update(
            "engine",
            fuel=self.fuel.value(),
            oxidizer=self.oxidizer.value(),
            of_ratio=self.of_ratio.value_si(),
            chamber_pressure_bar=self.pc.value_si() / 1e5,
            throat_area_cm2=self.throat.value_si() * 1e4,
            contraction_ratio=self.contraction.value_si(),
            characteristic_length=self.l_star.value_si(),
            expansion_ratio=self.eps.value_si(),
            ambient_pressure_bar=self.pa.value_si() / 1e5,
            alpha_deg=self.alpha.value_si(),
            nozzle_flow=self.nozzle_flow.value(),
            eta_cstar=self.eta_cstar.value_si(),
            eta_cf=self.eta_cf.value_si(),
        )
        if self.preset.currentIndex() != 0:
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)
            self.preset.blockSignals(False)

    def _apply_preset(self) -> None:
        name = self.preset.value()
        if name is None:
            return
        p = ENGINE_PRESETS[name]
        self.workspace.update(
            "engine",
            fuel=p.fuel,
            oxidizer=p.oxidizer,
            of_ratio=p.of_ratio,
            chamber_pressure_bar=p.chamber_pressure_bar,
            expansion_ratio=p.expansion_ratio,
            throat_area_cm2=p.throat_area_cm2,
        )
        self.preset.blockSignals(True)
        self.load_from_project()
        self.preset.setCurrentIndex(self.preset.findData(name))
        self.preset.blockSignals(False)

    # run

    def run(self) -> None:
        self.workspace.run_engine()

    def _clear_results(self) -> None:
        for metric in (
            self.m_isp_vac,
            self.m_isp_sl,
            self.m_thrust,
            self.m_cstar,
            self.m_tc,
            self.m_mdot,
        ):
            metric.set_value(None)
        self.points.set_rows([])
        self.regime.setText("")
        self.contour_info.setText("")
        for plot in (
            self.profile_plot,
            self.contour_plot,
            self.composition_plot,
            self.altitude_plot,
        ):
            plot.refresh(has_data=False)

    def _show_result(self, result: EngineResult) -> None:
        self.set_running(False)
        sl = result.sea_level
        self.m_isp_vac.set_value(result.vacuum.isp)
        self.m_isp_sl.set_value(sl.isp if sl else None)
        self.m_thrust.set_value(result.vacuum.thrust)
        self.m_cstar.set_value(result.vacuum.c_star)
        self.m_tc.set_value(result.chamber_temperature)
        self.m_mdot.set_value(result.vacuum.mass_flow_rate)

        columns = [result.vacuum, sl, result.operating]
        ambient = [0.0, P_ATM, result.inputs.ambient_pressure]

        def row(label, getter, quantity=None):
            values = []
            for perf in columns:
                if perf is None:
                    values.append("–")
                    continue
                value = getter(perf)
                values.append(fmt(UNITS.show(value, quantity) if quantity else value))
            unit = f"  [{UNITS.unit(quantity)}]" if quantity else ""
            return [label + unit, *values]

        self.points.set_rows(
            [
                [tr("Ambient  [{unit}]", unit=UNITS.unit(Quantity.PRESSURE))]
                + [fmt(UNITS.show(p, Quantity.PRESSURE)) for p in ambient],
                row("Isp  [s]", lambda p: p.isp),
                row(tr("Thrust"), lambda p: p.thrust, Quantity.FORCE),
                row("Cf", lambda p: p.c_f),
                row(tr("Exit pressure"), lambda p: p.exit_pressure, Quantity.PRESSURE),
                row(tr("Exit velocity"), lambda p: p.exit_velocity, Quantity.VELOCITY),
                row(tr("Exit Mach"), lambda p: p.exit_mach),
            ]
        )
        exit_pressure = result.vacuum.exit_pressure
        if (
            result.inputs.ambient_pressure > 0
            and exit_pressure / result.inputs.ambient_pressure < 0.4
        ):
            self.regime.setObjectName("Warn")
            self.regime.setText(
                tr(
                    "At the operating back pressure the nozzle is strongly over-expanded "
                    "(pe/pa = {ratio:.2f} < 0.4). "
                    "The flow would separate; the attached-flow thrust shown is optimistic.",
                    ratio=exit_pressure / result.inputs.ambient_pressure,
                )
            )
        else:
            self.regime.setObjectName("Hint")
            self.regime.setText(
                tr(
                    "Shifting equilibrium down the nozzle, the upper bound; "
                    "Isp includes the c*, Cf and divergence factors."
                )
                if result.inputs.nozzle_flow == "shifting"
                else tr(
                    "Composition frozen at the chamber, the lower bound; "
                    "Isp includes the c*, Cf and divergence factors."
                )
            )
        self.regime.style().polish(self.regime)
        run = self.workspace.run
        if run is not None:
            c = run.contour
            unit = _hardware_unit()

            def size(metres: float) -> str:
                return f"{fmt(UNITS.show(metres, Quantity.LENGTH, unit))} {unit}"

            self.contour_info.setText(
                tr(
                    "Throat {throat} dia.   Chamber {chamber} long   Nozzle {nozzle} long "
                    "(80 % bell)",
                    throat=size(2 * c.throat_radius),
                    chamber=size(c.chamber_length),
                    nozzle=size(c.nozzle_length),
                )
            )
        for plot in (
            self.profile_plot,
            self.contour_plot,
            self.composition_plot,
            self.altitude_plot,
        ):
            plot.refresh()
        for view in (self.cooling, self.stability):
            if view.widget is not None:
                view.widget.engine_changed()

    def report_figures(self) -> list[tuple[str, object, float]]:
        figures = [
            ("nozzle", self.contour_plot, 3.0),
            ("nozzle_flow", self.profile_plot, 3.6),
            ("altitude", self.altitude_plot, 3.4),
        ]
        cooling = self.cooling.widget
        if cooling is not None and cooling._results is not None:
            figures.append(("cooling", cooling.plot, 3.8))
        return figures

    def restyle(self) -> None:
        if not self.built:
            return
        for plot in (
            self.profile_plot,
            self.contour_plot,
            self.composition_plot,
            self.altitude_plot,
        ):
            plot.restyle()
        if self.cooling.widget is not None:
            self.cooling.widget.restyle()

    def _make_cooling(self):
        from .chamber import CoolingView

        view = CoolingView(self.workspace)
        if self.workspace.run is not None:
            view.engine_changed()
        return view

    def _make_stability(self):
        from .chamber import StabilityView

        view = StabilityView(self.workspace)
        if self.workspace.run is not None:
            view.engine_changed()
        return view

    # plots

    def _profile_data(self) -> dict[str, np.ndarray]:
        run = self.workspace.run
        return {
            "x_m": run.contour.x,
            "radius_m": run.contour.r,
            "pressure_pa": run.profile["pressure"],
            "temperature_k": run.profile["temperature"],
            "mach": run.profile["mach"],
            "velocity_m_s": run.profile["velocity"],
        }

    def _render_profile(self, figure) -> None:
        run = self.workspace.run
        p = theme.current()
        unit = _hardware_unit()
        x = UNITS.show(1.0, Quantity.LENGTH, unit) * run.contour.x
        axes = figure.subplots(3, 1, sharex=True)
        pressure = run.profile["pressure"] / run.result.inputs.chamber_pressure
        axes[0].plot(x, pressure, color=p.signal)
        axes[0].set_ylabel("p / pc")
        axes[1].plot(
            x,
            UNITS.show(1.0, Quantity.TEMPERATURE) * 0
            + np.array([UNITS.show(t, Quantity.TEMPERATURE) for t in run.profile["temperature"]]),
            color=p.series[1],
        )
        axes[1].set_ylabel(f"T  [{UNITS.unit(Quantity.TEMPERATURE)}]")
        axes[2].plot(x, run.profile["mach"], color=p.series[2])
        axes[2].set_ylabel(tr("Mach"))
        axes[2].set_xlabel(tr("Axial position from throat  [{unit}]", unit=unit))
        for ax in axes:
            ax.axvline(0.0, color=p.line_strong, linewidth=0.8)
        shifting = self.workspace.result.inputs.nozzle_flow == "shifting"
        axes[0].set_title(
            tr("Shifting-equilibrium expansion") if shifting else tr("Frozen expansion")
        )

    def _contour_data(self) -> dict[str, np.ndarray]:
        run = self.workspace.run
        return {"x_m": run.contour.x, "radius_m": run.contour.r}

    def _render_contour(self, figure) -> None:
        run = self.workspace.run
        p = theme.current()
        unit = _hardware_unit()
        scale = UNITS.show(1.0, Quantity.LENGTH, unit)
        x, r = run.contour.x * scale, run.contour.r * scale
        ax = figure.add_subplot(111)
        ax.fill_between(x, r, -r, color=p.raised, linewidth=0)
        ax.plot(x, r, color=p.signal)
        ax.plot(x, -r, color=p.signal)
        ax.axhline(0.0, color=p.line_strong, linewidth=0.6, linestyle=(0, (6, 3, 1, 3)))
        ax.axvline(0.0, color=p.line_strong, linewidth=0.6)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"x  [{unit}]")
        ax.set_ylabel(f"r  [{unit}]")
        ax.set_title(tr("Chamber and nozzle wall"))
        ax.grid(False)

    def _composition_data(self) -> dict[str, np.ndarray]:
        result = self.workspace.result
        comp = result.composition
        leaving = result.exit_composition
        return {
            "species": np.array(list(comp)),
            "mole_fraction": np.array(list(comp.values())),
            "mole_fraction_exit": np.array([leaving.get(name, 0.0) for name in comp]),
        }

    def _render_composition(self, figure) -> None:
        p = theme.current()
        comp = [(k, v) for k, v in self.workspace.result.composition.items() if v >= 1e-4][:14]
        names = [k for k, _ in comp][::-1]
        values = [v for _, v in comp][::-1]
        ax = figure.add_subplot(111)
        bars = ax.barh(names, values, color=p.series[1], height=0.6)
        bars[-1].set_color(p.signal)
        ax.set_xscale("log")
        ax.set_xlabel(tr("Mole fraction in the chamber"))
        ax.grid(axis="y", visible=False)
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                value * 1.15,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.4f}",
                va="center",
                fontsize=8,
                color=p.muted,
                family=theme.MONO,
            )
        ax.set_title(tr("Equilibrium composition, species above 1e-4"))
        result = self.workspace.result
        if result.inputs.nozzle_flow == "shifting":
            # Where each species ends up after recombining down the nozzle
            leaving = result.exit_composition
            low = ax.get_xlim()[0]
            shown = [(i, leaving.get(name, 0.0)) for i, name in enumerate(names)]
            ax.plot(
                [max(value, low) for _, value in shown],
                [i for i, _ in shown],
                linestyle="none",
                marker="D",
                markersize=5,
                markerfacecolor=p.bg,
                markeredgecolor=p.text,
                label=tr("at the nozzle exit"),
            )
            ax.legend(loc="lower right")

    def _altitude_table(self):
        from ensim.core.mission import atmosphere_properties

        result = self.workspace.result
        altitudes = np.linspace(0.0, 80_000.0, 161)
        thrust, isp, ratio = [], [], []
        for h in altitudes:
            pa = atmosphere_properties(float(h))[1]
            perf = result.performance_at(pa)
            thrust.append(perf.thrust if perf else np.nan)
            isp.append(perf.isp if perf else np.nan)
            ratio.append(result.vacuum.exit_pressure / pa)
        return altitudes, np.array(thrust), np.array(isp), np.array(ratio)

    def _altitude_data(self) -> dict[str, np.ndarray]:
        h, thrust, isp, ratio = self._altitude_table()
        return {"altitude_m": h, "thrust_n": thrust, "isp_s": isp, "pe_over_pa": ratio}

    def _render_altitude(self, figure) -> None:
        p = theme.current()
        h, thrust, isp, ratio = self._altitude_table()
        hs = (
            h
            * UNITS.show(1.0, Quantity.LENGTH)
            / (1000.0 if UNITS.system == UnitSystem.SI else 1.0)
        )
        h_unit = "km" if UNITS.system == UnitSystem.SI else UNITS.unit(Quantity.LENGTH)
        ax1, ax2 = figure.subplots(1, 2, sharey=True)
        ax1.plot([UNITS.show(t, Quantity.FORCE) for t in thrust], hs, color=p.signal)
        ax1.set_xlabel(tr("Thrust  [{unit}]", unit=UNITS.unit(Quantity.FORCE)))
        ax1.set_ylabel(tr("Altitude  [{unit}]", unit=h_unit))
        ax2.plot(isp, hs, color=p.series[1])
        ax2.set_xlabel("Isp  [s]")
        separated = ratio < 0.4
        if separated.any():
            limit = hs[np.argmax(~separated)] if (~separated).any() else hs[-1]
            for ax in (ax1, ax2):
                ax.axhspan(hs[0], limit, color=p.warn, alpha=0.12, linewidth=0)
            ax1.text(
                0.02,
                0.02,
                tr("pe/pa < 0.4: separation likely"),
                transform=ax1.transAxes,
                fontsize=8,
                color=p.warn,
            )
        matched = np.argmin(np.abs(np.log(ratio)))
        for ax in (ax1, ax2):
            ax.axhline(hs[matched], color=p.line_strong, linewidth=0.8, linestyle=(0, (3, 3)))
        ax2.text(
            0.98,
            hs[matched],
            tr(" matched expansion"),
            ha="right",
            va="bottom",
            fontsize=8,
            color=p.muted,
            transform=ax2.get_yaxis_transform(),
        )
        ax1.set_title(tr("US Standard Atmosphere 1976"))

    # nozzle exports

    def _export_contour(self) -> None:
        run = self.workspace.run
        if run is None:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self,
            tr("Export contour"),
            "contour.csv",
            "CSV (*.csv);;" + tr("STL mesh (*.stl)"),
        )
        if not path:
            return
        if path.lower().endswith(".stl"):
            from ..widgets.view3d import revolve_to_stl

            revolve_to_stl(run.contour.x, run.contour.r, path)
        else:
            np.savetxt(
                path,
                np.column_stack([run.contour.x, run.contour.r, run.contour.area_ratio]),
                delimiter=",",
                header="x_m,radius_m,area_ratio",
                comments="",
            )
        self.workspace.message.emit(tr("Contour written to {path}", path=path))

    def _open_3d(self) -> None:
        run = self.workspace.run
        if run is None:
            self.workspace.message.emit(tr("Run the engine first"))
            return
        from ..widgets.view3d import show_nozzle_3d

        show_nozzle_3d(self, run)
