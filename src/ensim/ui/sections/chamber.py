"""Chamber views inside the Engine section: regenerative cooling and acoustics."""

from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QSpinBox, QVBoxLayout, QWidget

from ensim.core.coolant_properties import coolant_table
from ensim.core.cooling import (
    COOLANT_DATABASE,
    COOLING_MATERIALS,
    CoolantType,
    CoolingChannel,
    CoolingSystemDesign,
    analyze_cooling_system,
)
from ensim.core.instability import analyze_combustion_instability
from ensim.utils.units import Quantity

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
from .base import caption, metric_row

FUEL_COOLANT = {
    "RP-1": CoolantType.RP1,
    "LH2": CoolantType.LH2,
    "LCH4": CoolantType.LCH4,
    "N2H4": CoolantType.N2H4,
    "MMH": CoolantType.MMH,
}

# Written as on the Engine page
COOLANT_LABELS = {CoolantType.RP1: "RP-1", CoolantType.WATER: tr("Water")}


class CoolingView(QWidget):
    """Regenerative cooling of the current chamber contour."""

    def __init__(self, workspace: Workspace):
        super().__init__()
        self.workspace = workspace
        self._results = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        form = Form()
        self.coolant = form.add(
            tr("Coolant"),
            Choice([(COOLANT_LABELS.get(t, t.name), t) for t in COOLANT_DATABASE]),
            tr("Defaults to the fuel when it is in the coolant table"),
        )
        self.flow_fraction = form.add(
            tr("Coolant flow"),
            NumberField(1.0, 0.05, 1.0, decimals=2, step=0.05, suffix=tr("x fuel")),
            tr("Fraction of the fuel mass flow routed through the jacket"),
        )
        self.inlet_t = form.add(
            tr("Inlet temperature"),
            NumberField(293.15, 15.0, 600.0, Quantity.TEMPERATURE, decimals=1),
        )
        self.inlet_p_ratio = form.add(
            tr("Inlet pressure"), NumberField(1.5, 1.05, 4.0, decimals=2, step=0.05, suffix="x pc")
        )
        self.counterflow = form.span(QCheckBox(tr("Coolant enters at the nozzle exit")))
        self.counterflow.setChecked(True)
        form.heading(tr("Channels"))
        self.channels = QSpinBox()
        self.channels.setRange(8, 600)
        self.channels.setValue(120)
        form.add(tr("Number"), self.channels)
        self.width = form.add(
            tr("Width"), NumberField(1.5e-3, 2e-4, 2e-2, Quantity.LENGTH, decimals=3, units=_mm())
        )
        self.height = form.add(
            tr("Height"), NumberField(3e-3, 2e-4, 3e-2, Quantity.LENGTH, decimals=3, units=_mm())
        )
        self.wall = form.add(
            tr("Hot-wall thickness"),
            NumberField(1e-3, 2e-4, 1e-2, Quantity.LENGTH, decimals=3, units=_mm()),
        )
        self.land = form.add(
            tr("Land width"),
            NumberField(1e-3, 2e-4, 1e-2, Quantity.LENGTH, decimals=3, units=_mm()),
        )
        form.heading(tr("Wall"))
        self.material = form.add(
            tr("Material"), Choice([(name, name) for name in COOLING_MATERIALS])
        )
        self.material.set_value("GRCop-84")
        self.run_button = primary_button(tr("Analyse cooling"), "run")
        self.run_button.clicked.connect(self.run)
        form.span(self.run_button)
        form.span(hint(tr("Uses the chamber contour and gas state from the last engine run.")))
        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(18, 12, 12, 12)
        side_layout.addWidget(form)
        side_layout.addStretch()
        fit_side(side)
        layout.addWidget(side)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.m_wall = Metric(tr("Peak wall"), Quantity.TEMPERATURE)
        # Differences: correct in both systems because K and °R share their zero
        self.m_margin = Metric(tr("Melt margin"), Quantity.TEMPERATURE, digits=3)
        self.m_flux = Metric(tr("Peak flux"), Quantity.HEAT_FLUX)
        self.m_dt = Metric(tr("Coolant rise"), Quantity.TEMPERATURE, digits=3)
        self.m_dp = Metric(tr("Pressure drop"), Quantity.PRESSURE)
        self.m_re = Metric(tr("Coolant Re"), unit="", digits=3)
        right_layout.addWidget(
            metric_row(self.m_wall, self.m_margin, self.m_flux, self.m_dt, self.m_dp, self.m_re)
        )
        self.plot = PlotCanvas(
            self._render, self._data, tr("Run the engine, then analyse cooling.")
        )
        right_layout.addWidget(self.plot, 1)
        self.note = hint("")
        self.note.setContentsMargins(18, 0, 18, 10)
        right_layout.addWidget(self.note)
        layout.addWidget(right, 1)

    def engine_changed(self) -> None:
        engine = self.workspace.data.engine
        run = self.workspace.run
        if run is not None:
            # As many channels as fit around the throat at the current width and land
            pitch = self.width.value_si() + self.land.value_si()
            self.channels.setValue(max(8, int(2.0 * np.pi * run.contour.throat_radius / pitch)))
        coolant = FUEL_COOLANT.get(engine.fuel)
        if coolant is not None:
            self.coolant.set_value(coolant)
            self.inlet_t.set_value_si(COOLANT_DATABASE[coolant].reference_inlet_temperature)
        self._results = None
        self.plot.refresh(has_data=False)

    def restyle(self) -> None:
        self.plot.restyle()

    def run(self) -> None:
        run = self.workspace.run
        if self.workspace.current_result() is None or run is None:
            return
        result = run.result
        mdot = result.vacuum.mass_flow_rate
        fuel_flow = mdot / (1.0 + result.inputs.of_ratio)
        k, melting = COOLING_MATERIALS[self.material.value()]
        design = CoolingSystemDesign(
            channels=CoolingChannel(
                width=self.width.value_si(),
                height=self.height.value_si(),
                wall_thickness=self.wall.value_si(),
                land_width=self.land.value_si(),
                num_channels=self.channels.value(),
                length=float(run.contour.x[-1] - run.contour.x[0]),
            ),
            coolant=self.coolant.value(),
            coolant_inlet_temp=self.inlet_t.value_si(),
            coolant_inlet_pressure=self.inlet_p_ratio.value_si() * result.inputs.chamber_pressure,
            coolant_mass_flow=self.flow_fraction.value_si() * fuel_flow,
            wall_material=self.material.value(),
            wall_thermal_conductivity=k,
            wall_melting_point=melting,
            coolant_flow_from_exit=self.counterflow.isChecked(),
        )
        profile = list(zip(run.contour.x.tolist(), (2.0 * run.contour.r).tolist(), strict=True))
        conditions = {
            "T_chamber": result.chamber_temperature,
            "P_chamber": result.inputs.chamber_pressure,
            "gamma": result.gamma,
            "c_star": result.vacuum.c_star,
            "molecular_weight": result.molecular_weight,
            "throat_radius_of_curvature": 1.5 * run.contour.throat_radius,
        }
        self.run_button.setEnabled(False)
        self.workspace.tasks.submit(
            "cooling",
            lambda ctx: (
                design,
                analyze_cooling_system(design, profile, conditions, num_stations=80),
            ),
            on_result=self._done,
            on_error=self._failed,
        )

    def _failed(self, message: str) -> None:
        self.run_button.setEnabled(True)
        # Do not leave the previous design's numbers on screen
        self._results = None
        for metric in (self.m_wall, self.m_margin, self.m_flux, self.m_dt, self.m_dp, self.m_re):
            metric.set_value(None)
        self.plot.refresh(has_data=False)
        self.note.setText(tr("No result: {message}", message=message))
        self.workspace.message.emit(tr("Cooling analysis failed: {message}", message=message))

    def _done(self, outcome) -> None:
        self.run_button.setEnabled(True)
        design, results = outcome
        self._design, self._results = design, sorted(results, key=lambda r: r.axial_position)
        wall = np.array([r.wall_temp_gas_side for r in results])
        coolant_t = np.array([r.coolant_temp for r in results])
        coolant_p = np.array([r.coolant_pressure for r in results])
        flux = np.array([r.heat_flux for r in results])
        self.m_wall.set_value(float(wall.max()))
        self.m_margin.set_value(float(design.wall_melting_point - wall.max()))
        self.m_flux.set_value(float(flux.max()))
        self.m_dt.set_value(float(coolant_t.max() - coolant_t.min()))
        self.m_dp.set_value(float(coolant_p.max() - coolant_p.min()))
        props = COOLANT_DATABASE[design.coolant]
        table = coolant_table(design.coolant.name)
        # The lowest along the channel: a cold, viscous inlet is where it is laminar
        reynolds = min(r.coolant_reynolds for r in results)
        self.m_re.set_value(float(reynolds))
        warnings = []
        if wall.max() > design.wall_melting_point:
            warnings.append(tr("the hot wall exceeds the melting point"))
        if reynolds < 2300.0:
            warnings.append(
                tr("the coolant flow is laminar (Re < 2300); use fewer or smaller channels")
            )
        if table is None:
            if coolant_t.max() > props.critical_temp and coolant_p.min() < props.critical_pressure:
                warnings.append(
                    tr(
                        "the coolant passes its critical temperature below critical pressure "
                        "(boiling)"
                    )
                )
        else:
            boiling = [table.saturation_temperature(r.coolant_pressure) for r in results]
            if any(
                limit is not None and r.wall_temp_coolant_side > limit
                for r, limit in zip(results, boiling, strict=True)
            ):
                warnings.append(
                    tr(
                        "the channel wall is above the coolant's boiling point; boiling at the "
                        "wall is not modelled"
                    )
                )
            mach = max(r.coolant_mach for r in results)
            if mach > 0.3:
                warnings.append(
                    tr(
                        "the coolant reaches Mach {mach:.2f} in the channels, where the "
                        "pressure loss of an incompressible flow no longer holds",
                        mach=mach,
                    )
                )
        self.note.setObjectName("Warn" if warnings else "Hint")
        if warnings:
            text = tr("Check: {warnings}.", warnings="; ".join(warnings))
        elif table is None:
            text = tr(
                "Single-phase coolant with constant properties; Bartz gas side, "
                "Gnielinski coolant side."
            )
        else:
            text = tr(
                "Single-phase coolant; properties follow its temperature and pressure; "
                "Bartz gas side, Gnielinski coolant side."
            )
        self.note.setText(text)
        self.note.style().polish(self.note)
        self.workspace.results["cooling"] = self._results
        self.plot.refresh()

    def _data(self) -> dict[str, np.ndarray]:
        r = self._results
        return {
            "x_m": np.array([s.axial_position for s in r]),
            "wall_gas_k": np.array([s.wall_temp_gas_side for s in r]),
            "wall_coolant_k": np.array([s.wall_temp_coolant_side for s in r]),
            "coolant_k": np.array([s.coolant_temp for s in r]),
            "heat_flux_w_m2": np.array([s.heat_flux for s in r]),
            "coolant_pressure_pa": np.array([s.coolant_pressure for s in r]),
        }

    def _render(self, figure) -> None:
        p = theme.current()
        d = self._data()
        unit = _mm()[UNITS.system]
        x = d["x_m"] * UNITS.show(1.0, Quantity.LENGTH, unit)
        t = lambda arr: np.array([UNITS.show(v, Quantity.TEMPERATURE) for v in arr])  # noqa: E731
        ax1, ax2 = figure.subplots(2, 1, sharex=True)
        ax1.plot(x, t(d["wall_gas_k"]), color=p.signal, label=tr("hot wall"))
        ax1.plot(x, t(d["wall_coolant_k"]), color=p.series[1], label=tr("cold wall"))
        ax1.plot(x, t(d["coolant_k"]), color=p.series[2], label=tr("coolant"))
        melting = UNITS.show(self._design.wall_melting_point, Quantity.TEMPERATURE)
        ax1.axhline(melting, color=p.error, linewidth=0.8, linestyle=(0, (4, 3)))
        ax1.text(
            x[-1],
            melting,
            tr("melting, {material} ", material=self._design.wall_material),
            ha="right",
            va="bottom",
            fontsize=8,
            color=p.error,
        )
        # Room above the hottest line for the legend and the melting label
        top = max(melting, float(np.max(t(d["wall_gas_k"]))))
        ax1.set_ylim(top=top * 1.2)
        ax1.set_ylabel(f"T  [{UNITS.unit(Quantity.TEMPERATURE)}]")
        ax1.legend(loc="upper left", ncols=3)
        ax2.plot(
            x, [UNITS.show(q, Quantity.HEAT_FLUX) for q in d["heat_flux_w_m2"]], color=p.signal
        )
        ax2.set_ylabel(f"q  [{UNITS.unit(Quantity.HEAT_FLUX)}]")
        ax2.set_xlabel(tr("Axial position from throat  [{unit}]", unit=unit))
        for ax in (ax1, ax2):
            ax.axvline(0.0, color=p.line_strong, linewidth=0.8)


class StabilityView(QWidget):
    """Acoustic modes of the chamber and the feed-system (chug) estimate."""

    def __init__(self, workspace: Workspace):
        super().__init__()
        self.workspace = workspace
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        self.summary = caption(tr("Run the engine to compute the chamber modes."))
        layout.addWidget(self.summary)
        self.table = ResultTable([tr("Mode"), tr("Frequency"), tr("Wavelength"), tr("Description")])
        layout.addWidget(self.table, 1)
        layout.addWidget(
            hint(
                tr(
                    "Frequencies follow from the chamber geometry and the frozen speed of sound. "
                    "Whether a mode grows depends on the injector and combustion response, which "
                    "EnSim does not model, so no stability verdict is given."
                )
            )
        )

    def engine_changed(self) -> None:
        run = self.workspace.run
        if run is None:
            return
        result = run.result
        instability = analyze_combustion_instability(
            chamber_length=run.contour.chamber_length,
            chamber_diameter=2.0 * run.contour.chamber_radius,
            gamma=result.gamma,
            T_chamber=result.chamber_temperature,
            mean_mw=result.molecular_weight,
        )
        unit = _mm()[UNITS.system]
        rows = [
            [
                m.name,
                f"{fmt(m.frequency)} Hz",
                f"{fmt(UNITS.show(m.wavelength, Quantity.LENGTH, unit))} {unit}",
                core_text(m.description),
            ]
            for m in sorted(instability.all_modes, key=lambda m: m.frequency)[:12]
        ]
        self.table.set_rows(rows)
        chug = instability.chugging_frequency
        values = {
            "speed": fmt(UNITS.show(instability.speed_of_sound, Quantity.VELOCITY)),
            "speed_unit": UNITS.unit(Quantity.VELOCITY),
            "length": fmt(UNITS.show(run.contour.chamber_length, Quantity.LENGTH, unit)),
            "diameter": fmt(UNITS.show(2 * run.contour.chamber_radius, Quantity.LENGTH, unit)),
            "unit": unit,
        }
        if chug:
            text = tr(
                "Sound speed {speed} {speed_unit}   Chamber {length} x {diameter} {unit}"
                "   Chug estimate {chug} Hz",
                chug=fmt(chug),
                **values,
            )
        else:
            text = tr(
                "Sound speed {speed} {speed_unit}   Chamber {length} x {diameter} {unit}",
                **values,
            )
        self.summary.setText(text)
        self.workspace.results["stability"] = instability


def _mm():
    from ensim.utils.units import UnitSystem

    return {UnitSystem.SI: "mm", UnitSystem.IMPERIAL: "in"}
