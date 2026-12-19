"""Flight section: 6-DOF trajectory of the project's vehicle and its dispersion."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QSpinBox, QVBoxLayout, QWidget

from ensim.core.flight_6dof import FlightResult6DOF, simulate_flight_6dof
from ensim.core.monte_carlo import DispersionConfig, DispersionResult, run_monte_carlo
from ensim.core.project_manager import flight_arguments
from ensim.core.wind import WindProfile
from ensim.utils.units import Quantity, UnitSystem

from .. import theme
from ..i18n import core_text, tr
from ..units import UNITS
from ..widgets.controls import (
    Form,
    Metric,
    NumberField,
    ResultTable,
    connect_all,
    fit_side,
    hbox,
    hint,
    primary_button,
    quiet_button,
)
from ..widgets.plot import PlotCanvas, decimate
from .base import Section, caption, metric_row, tabs


def _flight_kwargs(workspace) -> dict:
    """Arguments for simulate_flight_6dof from the project and the last engine run."""
    return flight_arguments(workspace.data, workspace.rocket(), workspace.result)


class FlightSection(Section):
    title = tr("Flight")
    icon_name = "flight"
    run_label = tr("Fly")

    def build(self) -> None:
        self._loading = False
        self._result: FlightResult6DOF | None = None
        self._pending = False
        form = Form()
        form.heading(tr("Launch"))
        self.elevation = form.add(
            tr("Rail elevation"), NumberField(87.0, 30.0, 90.0, decimals=1, step=0.5, suffix="deg")
        )
        self.azimuth = form.add(
            tr("Azimuth"),
            NumberField(0.0, 0.0, 360.0, decimals=1, step=5.0, suffix="deg"),
            tr("Clockwise from north"),
        )
        self.rail = form.add(
            tr("Rail length"), NumberField(3.0, 0.0, 50.0, Quantity.LENGTH, decimals=2, step=0.5)
        )
        form.heading(tr("Weather"))
        self.wind = form.add(
            tr("Surface wind"),
            NumberField(0.0, 0.0, 40.0, Quantity.VELOCITY, decimals=1, step=0.5),
            tr("Measured 10 m (33 ft) above the ground; it grows with height by the 1/7 power law"),
        )
        self.wind_dir = form.add(
            tr("Wind from"), NumberField(270.0, 0.0, 360.0, decimals=0, step=10.0, suffix="deg")
        )
        self.wind_load = quiet_button(
            tr("Load table…"),
            tooltip=tr(
                "A text or CSV file with three columns: height above the ground in m, "
                "speed in m/s and the direction the wind blows from in degrees"
            ),
        )
        self.wind_clear = quiet_button(tr("Clear"), tooltip=tr("Go back to the surface wind"))
        self.wind_load.clicked.connect(self._choose_wind_table)
        self.wind_clear.clicked.connect(self.clear_wind_table)
        form.span(hbox(self.wind_load, self.wind_clear))
        self.wind_note = form.span(hint(""))
        form.heading(tr("Site"))
        self.site_alt = form.add(
            tr("Altitude"), NumberField(0.0, -400.0, 5000.0, Quantity.LENGTH, decimals=0, step=10.0)
        )
        self.wgs84 = form.span(QCheckBox(tr("Round, rotating Earth (WGS-84, J2)")))
        position = tr("Used by the round Earth model, and to place an exported track on the map")
        self.lat = form.add(
            tr("Latitude"),
            NumberField(0.0, -90.0, 90.0, decimals=4, step=0.1, suffix="deg"),
            position,
        )
        self.lon = form.add(
            tr("Longitude"),
            NumberField(0.0, -180.0, 180.0, decimals=4, step=0.1, suffix="deg"),
            position,
        )
        form.heading(tr("Integration"))
        self.adaptive = form.span(QCheckBox(tr("Adaptive step (Dormand-Prince 5(4))")))
        self.dt = form.add(
            tr("Step"), NumberField(0.01, 1e-4, 0.1, decimals=4, step=0.005, suffix="s")
        )
        self.max_time = form.add(
            tr("Stop after"), NumberField(600.0, 5.0, 7200.0, decimals=0, step=30.0, suffix="s")
        )
        fields = [
            self.elevation,
            self.azimuth,
            self.rail,
            self.wind,
            self.wind_dir,
            self.site_alt,
            self.wgs84,
            self.lat,
            self.lon,
        ]
        connect_all(fields, self._store)

        self.dispersion = DispersionView(self)
        self.split(
            form,
            tabs(
                (tr("Summary"), self._summary_view()),
                (tr("Trajectory"), self._trajectory_view()),
                (tr("Histories"), self._history_view()),
                (tr("Dispersion"), self.dispersion),
            ),
        )
        self.workspace.project_loaded.connect(self.load_from_project)
        self.workspace.engine_result.connect(self._engine_ready)
        self.workspace.engine_failed.connect(lambda _m: self._abort_pending())

    # wind table

    def _choose_wind_table(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Wind table"), "", tr("Tables (*.csv *.txt *.dat);;All files (*)")
        )
        if path:
            self.load_wind_table(path)

    def load_wind_table(self, path: Path | str) -> bool:
        """Read a wind table into the project; False (with a message) if it is unusable."""
        try:
            profile = WindProfile.from_csv(path)
        except (OSError, UnicodeDecodeError, ValueError) as error:
            self.workspace.message.emit(tr("Wind table not loaded: {error}", error=error))
            return False
        self.workspace.update("environment", wind_profile=profile.rows())
        self._show_wind_table()
        self.workspace.message.emit(tr("Wind table loaded from {file}", file=Path(path).name))
        return True

    def clear_wind_table(self) -> None:
        self.workspace.update("environment", wind_profile=[])
        self._show_wind_table()

    def _show_wind_table(self) -> None:
        rows = self.workspace.data.environment.wind_profile
        loaded = bool(rows)
        self.wind.setEnabled(not loaded)
        self.wind_dir.setEnabled(not loaded)
        self.wind_clear.setEnabled(loaded)
        if loaded:
            unit = UNITS.unit(Quantity.LENGTH)
            speed_unit = UNITS.unit(Quantity.VELOCITY)
            low = UNITS.show(rows[0][0], Quantity.LENGTH)
            high = UNITS.show(rows[-1][0], Quantity.LENGTH)
            fastest = UNITS.show(max(row[1] for row in rows), Quantity.VELOCITY)
            values = {
                "levels": len(rows),
                "low": low,
                "high": high,
                "unit": unit,
                "fastest": fastest,
                "speed_unit": speed_unit,
            }
            if len(rows) == 1:
                text = tr(
                    "Wind table: 1 level, {low:,.0f} to {high:,.0f} {unit}, "
                    "up to {fastest:.1f} {speed_unit}. It replaces the surface wind.",
                    **values,
                )
            else:
                text = tr(
                    "Wind table: {levels} levels, {low:,.0f} to {high:,.0f} {unit}, "
                    "up to {fastest:.1f} {speed_unit}. It replaces the surface wind.",
                    **values,
                )
            self.wind_note.setText(text)
        else:
            self.wind_note.setText(
                tr("No wind table: the surface wind and the power law are used.")
            )
        self.dispersion.sync_wind(loaded)

    def _summary_view(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.m_apogee = Metric(tr("Apogee"), Quantity.LENGTH)
        self.m_speed = Metric(tr("Max speed"), Quantity.VELOCITY)
        self.m_mach = Metric(tr("Max Mach"), unit="", digits=3)
        self.m_accel = Metric(tr("Max acceleration"), unit="g", digits=3)
        self.m_q = Metric(tr("Max q"), Quantity.PRESSURE)
        self.m_range = Metric(tr("Landing distance"), Quantity.LENGTH)
        layout.addWidget(
            metric_row(
                self.m_apogee, self.m_speed, self.m_mach, self.m_accel, self.m_q, self.m_range
            )
        )
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(18, 0, 18, 12)
        body_layout.addWidget(caption(tr("Events")))
        self.events = ResultTable([tr("Event"), tr("Time  [s]"), tr("Altitude"), tr("Speed")])
        body_layout.addWidget(self.events, 1)
        self.flight_note = hint(tr("Run the engine and set up the vehicle, then fly (F5)."))
        body_layout.addWidget(self.flight_note)
        layout.addWidget(body, 1)
        return page

    def _trajectory_view(self) -> QWidget:
        self.trajectory_plot = PlotCanvas(
            self._render_trajectory, self._trajectory_data, tr("Fly to see the trajectory.")
        )
        return self.trajectory_plot

    def _history_view(self) -> QWidget:
        self.history_plot = PlotCanvas(
            self._render_history, self._history_data, tr("Fly to see the time histories.")
        )
        return self.history_plot

    # project

    def load_from_project(self) -> None:
        if not self.built:
            return
        env = self.workspace.data.environment
        self._loading = True
        try:
            self.elevation.set_value_si(env.launch_angle)
            self.azimuth.set_value_si(env.launch_azimuth)
            self.rail.set_value_si(env.rail_length)
            self.wind.set_value_si(env.wind_speed)
            self.wind_dir.set_value_si(env.wind_direction)
            self.site_alt.set_value_si(env.launch_altitude)
            self.wgs84.setChecked(env.use_wgs84)
            self.lat.set_value_si(env.latitude)
            self.lon.set_value_si(env.longitude)
        finally:
            self._loading = False
        self._show_wind_table()

    def _store(self) -> None:
        if self._loading:
            return
        self.workspace.update(
            "environment",
            launch_angle=self.elevation.value_si(),
            launch_azimuth=self.azimuth.value_si(),
            rail_length=self.rail.value_si(),
            wind_speed=self.wind.value_si(),
            wind_direction=self.wind_dir.value_si(),
            launch_altitude=self.site_alt.value_si(),
            use_wgs84=self.wgs84.isChecked(),
            latitude=self.lat.value_si(),
            longitude=self.lon.value_si(),
        )

    # run

    def run(self) -> None:
        if not self.workspace.engine_is_current():
            self._pending = True
            self.set_running(True)
            self.workspace.message.emit(tr("Running the engine first"))
            self.workspace.run_engine()
            return
        try:
            kwargs = _flight_kwargs(self.workspace)
        except ValueError as error:
            self.workspace.message.emit(str(error))
            return
        kwargs.update(
            dt=self.dt.value_si(),
            max_time=self.max_time.value_si(),
            use_adaptive=self.adaptive.isChecked(),
            output_dt=max(self.dt.value_si(), 0.01),
        )
        self.set_running(True)

        def work(ctx):
            return simulate_flight_6dof(
                **kwargs,
                cancel=ctx.cancelled,
                progress=lambda f: ctx.progress(f, f"t = {f * kwargs['max_time']:.0f} s"),
            )

        self.workspace.tasks.submit(
            "flight",
            work,
            on_result=self._done,
            on_error=self._failed,
            on_cancel=lambda: self.set_running(False),
        )

    def _engine_ready(self, _result) -> None:
        if self._pending:
            self._pending = False
            self.set_running(False)
            self.run()

    def _abort_pending(self) -> None:
        if self._pending:
            self._pending = False
            self.set_running(False)

    def _failed(self, message: str) -> None:
        self.set_running(False)
        self.flight_note.setText(tr("Flight failed: {message}", message=message))
        self.workspace.message.emit(tr("Flight failed: {message}", message=message))

    def _done(self, result: FlightResult6DOF) -> None:
        self.set_running(False)
        self._result = result
        self.workspace.results["flight"] = result
        self.workspace.data.last_apogee = result.apogee_altitude
        self.m_apogee.set_value(result.apogee_altitude)
        self.m_speed.set_value(result.max_velocity)
        self.m_mach.set_value(result.max_mach)
        self.m_accel.set_value(result.max_acceleration)
        self.m_q.set_value(result.max_q)
        distance = np.hypot(result.landing_x, result.landing_y) if result.ground_impact else None
        self.m_range.set_value(distance)

        self._show_events()
        notes = []
        if not result.success:
            notes.append(result.abort_reason or tr("The vehicle did not lift off."))
        if not result.ground_impact:
            notes.append(tr("Still airborne at the time limit."))
        if result.forced_min_steps:
            notes.append(
                tr(
                    "{steps} adaptive steps hit the minimum step size.",
                    steps=result.forced_min_steps,
                )
            )
        if result.max_mach > 0.8:
            if self.workspace.data.rocket.drag_model == "constant":
                notes.append(
                    tr(
                        "Peak Mach {mach:.2f}: the constant drag coefficient and the "
                        "Barrowman centre of pressure are subsonic estimates. The Vehicle page "
                        "can build the drag up from the geometry against Mach.",
                        mach=result.max_mach,
                    )
                )
            else:
                notes.append(
                    tr(
                        "Peak Mach {mach:.2f}: the Barrowman centre of pressure is "
                        "a subsonic estimate.",
                        mach=result.max_mach,
                    )
                )
        falling = [stage.name for stage in result.spent_stages if not stage.ground_impact]
        if falling:
            notes.append(tr("{stages} still falling at the time limit.", stages=", ".join(falling)))
        base = tr("US76 atmosphere; Barrowman aerodynamics; rigid body.")
        if result.spent_stages:
            base += " " + tr("Dropped boosters fall as point masses.")
        self.flight_note.setText("  ".join(notes) or base)
        self.trajectory_plot.refresh()
        self.history_plot.refresh()

    def _show_events(self) -> None:
        result = self._result
        if result is None:
            return
        self.events.setHorizontalHeaderLabels(
            [
                tr("Event"),
                tr("Time  [s]"),
                tr("Altitude  [{unit}]", unit=UNITS.unit(Quantity.LENGTH)),
                tr("Speed  [{unit}]", unit=UNITS.unit(Quantity.VELOCITY)),
            ]
        )

        def at(t):
            i = min(int(np.searchsorted(result.time, t)), len(result.time) - 1)
            return [
                float(UNITS.show(result.position_z[i], Quantity.LENGTH)),
                float(UNITS.show(result.velocity_magnitude[i], Quantity.VELOCITY)),
            ]

        staged = bool(result.stage_events)
        rows = [[tr("Liftoff"), result.liftoff_time, *at(result.liftoff_time)]]
        rows += [
            [
                core_text(event.name),
                event.time,
                float(UNITS.show(event.altitude, Quantity.LENGTH)),
                float(UNITS.show(event.speed, Quantity.VELOCITY)),
            ]
            for event in result.stage_events
        ]
        rows.append(
            [
                tr("Main engine burnout") if staged else tr("Burnout"),
                result.burnout_time,
                *at(result.burnout_time),
            ]
        )
        if result.apogee_reached:
            rows.append(
                [
                    tr("Apogee"),
                    result.apogee_time,
                    float(UNITS.show(result.apogee_altitude, Quantity.LENGTH)),
                    at(result.apogee_time)[1],
                ]
            )
        if result.drogue_deploy_time is not None:
            rows.append([tr("Drogue"), result.drogue_deploy_time, *at(result.drogue_deploy_time)])
        if result.parachute_deploy_time is not None:
            rows.append(
                [
                    tr("Main parachute"),
                    result.parachute_deploy_time,
                    *at(result.parachute_deploy_time),
                ]
            )
        rows.append(
            [
                tr("Landing") if result.ground_impact else tr("End of run"),
                result.flight_time,
                *at(result.flight_time),
            ]
        )
        for stage in result.spent_stages:
            if stage.ground_impact:
                rows.append(
                    [
                        tr("{stage} landing", stage=stage.name),
                        stage.impact_time,
                        0.0,
                        float(UNITS.show(stage.impact_speed, Quantity.VELOCITY)),
                    ]
                )
        rows.sort(key=lambda row: row[1])
        self.events.set_rows(rows)

    def report_figures(self) -> list[tuple[str, object, float]]:
        return [
            ("trajectory", self.trajectory_plot, 3.4),
            ("histories", self.history_plot, 5.0),
            ("dispersion", self.dispersion.plot, 3.6),
        ]

    def restyle(self) -> None:
        if self.built:
            self._show_events()
            self._show_wind_table()
            self.trajectory_plot.restyle()
            self.history_plot.restyle()
            self.dispersion.plot.restyle()

    # plots

    def _length(self, values):
        return np.asarray(values) * UNITS.show(1.0, Quantity.LENGTH)

    def _trajectory_data(self):
        r = self._result
        return {
            "t_s": r.time,
            "east_m": r.position_x,
            "north_m": r.position_y,
            "up_m": r.position_z,
        }

    def _render_trajectory(self, figure) -> None:
        p = theme.current()
        r = self._result
        unit = UNITS.unit(Quantity.LENGTH)
        downrange = np.hypot(r.position_x, r.position_y)
        ax1, ax2 = figure.subplots(1, 2, width_ratios=[1.6, 1.0])
        x, z = decimate(self._length(downrange), self._length(r.position_z))
        ax1.plot(x, z, color=p.signal)
        for stage in r.spent_stages:
            # A dropped booster, from its separation to the ground
            sx, sz = decimate(
                self._length(np.hypot(stage.position_x, stage.position_y)),
                self._length(stage.position_z),
            )
            ax1.plot(sx, sz, color=p.muted, linewidth=1.0, linestyle=(0, (4, 3)))
            ax1.annotate(
                stage.name,
                (sx[0], sz[0]),
                xytext=(6, -3),
                textcoords="offset points",
                fontsize=8,
                color=p.muted,
            )
        if r.apogee_reached:
            i = int(np.searchsorted(r.time, r.apogee_time))
            ax1.plot(
                self._length(downrange[i]),
                self._length(r.apogee_altitude),
                "o",
                markersize=4,
                color=p.text,
            )
        ax1.set_xlabel(tr("Ground distance  [{unit}]", unit=unit))
        ax1.set_ylabel(tr("Altitude  [{unit}]", unit=unit))
        ax1.set_title(tr("Profile"))
        e, n = decimate(self._length(r.position_x), self._length(r.position_y))
        ax2.plot(e, n, color=p.series[1])
        for stage in r.spent_stages:
            se, sn = decimate(self._length(stage.position_x), self._length(stage.position_y))
            ax2.plot(se, sn, color=p.muted, linewidth=1.0, linestyle=(0, (4, 3)))
            if stage.ground_impact:
                ax2.plot(
                    self._length(stage.landing_x),
                    self._length(stage.landing_y),
                    "x",
                    color=p.muted,
                    markersize=6,
                )
        ax2.plot([0], [0], marker="^", color=p.text, markersize=6)
        if r.ground_impact:
            ax2.plot(
                self._length(r.landing_x),
                self._length(r.landing_y),
                "x",
                color=p.signal,
                markersize=7,
            )
        ax2.set_aspect("equal", adjustable="datalim")
        ax2.set_xlabel(tr("East  [{unit}]", unit=unit))
        ax2.set_ylabel(tr("North  [{unit}]", unit=unit))
        ax2.set_title(tr("Ground track"))

    def _history_data(self):
        r = self._result
        return {
            "t_s": r.time, "altitude_m": r.position_z, "speed_m_s": r.velocity_magnitude,
            "mach": r.mach, "dynamic_pressure_pa": r.dynamic_pressure, "thrust_n": r.thrust,
            "drag_n": r.drag, "angle_of_attack_deg": r.angle_of_attack, "mass_kg": r.mass,
        }  # fmt: skip

    def _render_history(self, figure) -> None:
        p = theme.current()
        r = self._result
        axes = figure.subplots(2, 2, sharex=True).ravel()
        series = [
            (
                r.position_z * UNITS.show(1.0, Quantity.LENGTH),
                tr("Altitude  [{unit}]", unit=UNITS.unit(Quantity.LENGTH)),
                p.signal,
            ),
            (r.mach, tr("Mach"), p.series[1]),
            (
                np.array([UNITS.show(f, Quantity.FORCE) for f in r.thrust]),
                tr("Thrust  [{unit}]", unit=UNITS.unit(Quantity.FORCE)),
                p.series[2],
            ),
            (r.angle_of_attack, tr("Angle of attack  [deg]"), p.series[3]),
        ]
        for ax, (values, label, color) in zip(axes, series, strict=True):
            t, v = decimate(r.time, values)
            ax.plot(t, v, color=color)
            ax.set_ylabel(label)
        axes[2].plot(
            *decimate(r.time, np.array([UNITS.show(f, Quantity.FORCE) for f in r.drag])),
            color=p.muted,
            linewidth=1.0,
        )
        axes[2].legend([tr("thrust"), tr("drag")], loc="upper right")
        # The wind profile falls to zero at the ground, which swings the angle of
        # attack in the last metre; scale the axis on the flight before that
        aloft = r.time < r.time[-1] - 1.0
        if r.ground_impact and np.count_nonzero(aloft) > 2:
            low, high = float(r.angle_of_attack[aloft].min()), float(r.angle_of_attack[aloft].max())
            pad = max(0.08 * (high - low), 0.05)
            axes[3].set_ylim(low - pad, high + pad)
        for ax in axes[2:]:
            ax.set_xlabel(tr("Time  [s]"))
        for ax in axes:
            if r.apogee_reached:
                ax.axvline(r.apogee_time, color=p.line_strong, linewidth=0.8, linestyle=(0, (3, 3)))


class DispersionView(QWidget):
    """Monte Carlo landing dispersion."""

    def __init__(self, section: FlightSection):
        super().__init__()
        self.section = section
        self._result: DispersionResult | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = Form()
        self.runs = QSpinBox()
        self.runs.setRange(10, 5000)
        self.runs.setValue(100)
        form.add(tr("Runs"), self.runs)
        self.thrust_sigma = form.add(
            tr("Thrust 1-sigma"), NumberField(0.02, 0.0, 0.3, decimals=3, step=0.005, suffix="x")
        )
        self.isp_sigma = form.add(
            tr("Isp 1-sigma"), NumberField(0.01, 0.0, 0.2, decimals=3, step=0.005, suffix="x")
        )
        self.cd_sigma = form.add(
            tr("Cd 1-sigma"), NumberField(0.05, 0.0, 0.5, decimals=3, step=0.01, suffix="x")
        )
        self.angle_sigma = form.add(
            tr("Elevation 1-sigma"), NumberField(0.5, 0.0, 5.0, decimals=2, step=0.1, suffix="deg")
        )
        self.fin_max = form.add(
            tr("Fin misalignment"),
            NumberField(0.25, 0.0, 3.0, decimals=2, step=0.05, suffix="deg"),
            tr("Uniform within plus/minus this angle"),
        )
        self.wind_mean = form.add(
            tr("Wind mean"), NumberField(3.0, 0.0, 30.0, Quantity.VELOCITY, decimals=1, step=0.5)
        )
        self.wind_sigma = form.add(
            tr("Wind 1-sigma"), NumberField(1.5, 0.0, 15.0, Quantity.VELOCITY, decimals=1, step=0.5)
        )
        self.random_dir = form.span(QCheckBox(tr("Random wind direction")))
        self.random_dir.setChecked(True)
        self.table_sigma = form.add(
            tr("Table speed 1-sigma"),
            NumberField(0.2, 0.0, 1.0, decimals=2, step=0.05, suffix="x"),
            tr("With a wind table: every flight multiplies the whole table by one factor"),
        )
        self.table_turn = form.add(
            tr("Table turn 1-sigma"),
            NumberField(15.0, 0.0, 90.0, decimals=0, step=5.0, suffix="deg"),
            tr("With a wind table: every flight turns the whole table by one angle"),
        )
        self.sync_wind(False)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999_999)
        self.seed.setValue(2026)
        form.add(tr("Seed"), self.seed)
        self.workers = QSpinBox()
        self.workers.setRange(1, max(1, os.cpu_count() or 1))
        self.workers.setValue(max(1, (os.cpu_count() or 2) - 1))
        form.add(
            tr("Processes"),
            self.workers,
            tr("1 runs inside the application; more use separate processes"),
        )
        self.run_button = primary_button(tr("Run dispersion"), "run")
        self.run_button.clicked.connect(self.run)
        form.span(self.run_button)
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
        self.m_cep = Metric(tr("CEP (50 %)"), Quantity.LENGTH)
        self.m_major = Metric(tr("99.7 % ellipse, semi-major"), Quantity.LENGTH)
        self.m_apogee = Metric(tr("Apogee mean"), Quantity.LENGTH)
        self.m_apogee_sd = Metric(tr("Apogee 1-sigma"), Quantity.LENGTH)
        self.m_landed = Metric(tr("Landed"), unit=tr("runs"), integer=True)
        right_layout.addWidget(
            metric_row(self.m_cep, self.m_major, self.m_apogee, self.m_apogee_sd, self.m_landed)
        )
        self.plot = PlotCanvas(self._render, self._data, tr("Fly once, then run the dispersion."))
        right_layout.addWidget(self.plot, 1)
        layout.addWidget(right, 1)

    def sync_wind(self, table: bool) -> None:
        """Enable the wind inputs that apply: surface wind or a loaded table."""
        for field in (self.wind_mean, self.wind_sigma, self.random_dir):
            field.setEnabled(not table)
        for field in (self.table_sigma, self.table_turn):
            field.setEnabled(table)

    def run(self) -> None:
        ws = self.section.workspace
        if ws.current_result() is None:
            return
        try:
            kwargs = _flight_kwargs(ws)
        except ValueError as error:
            ws.message.emit(str(error))
            return
        rows = ws.data.environment.wind_profile
        table = WindProfile.from_rows(rows) if rows else None
        config = DispersionConfig(
            wind_profile=table,
            wind_profile_sigma=self.table_sigma.value_si(),
            num_simulations=self.runs.value(),
            thrust_sigma=self.thrust_sigma.value_si(),
            isp_sigma=self.isp_sigma.value_si(),
            cd_sigma=self.cd_sigma.value_si(),
            launch_angle_sigma=self.angle_sigma.value_si(),
            fin_misalignment_max=self.fin_max.value_si(),
            wind_speed_mean=self.wind_mean.value_si(),
            wind_speed_sigma=self.wind_sigma.value_si(),
            randomize_wind_dir=self.random_dir.isChecked(),
            wind_direction_mean=ws.data.environment.wind_direction,
            **({"wind_direction_sigma": self.table_turn.value_si()} if table else {}),
            seed=self.seed.value(),
            n_workers=self.workers.value(),
        )
        self.run_button.setEnabled(False)
        # The same integrator as the single flight, so the nominal case matches it
        dt = self.section.dt.value_si()
        adaptive = self.section.adaptive.isChecked()
        max_time = self.section.max_time.value_si()

        def work(ctx):
            return run_monte_carlo(
                kwargs["rocket"],
                kwargs["thrust_vac"],
                kwargs["isp_vac"],
                kwargs["burn_time"],
                config=config,
                launch_angle_deg=kwargs["launch_angle_deg"],
                launch_azimuth_deg=kwargs["launch_azimuth_deg"],
                exit_area=kwargs["exit_area"],
                dt=dt,
                use_adaptive=adaptive,
                max_time=max_time,
                rail_length=kwargs["rail_length"],
                chute_diameter=kwargs["chute_diameter"],
                deploy_at_apogee=kwargs["deploy_at_apogee"],
                progress=lambda done, total: ctx.progress(
                    done / total, tr("{done} of {total} runs", done=done, total=total)
                ),
                cancel=ctx.cancelled,
                flight_options={
                    key: kwargs[key]
                    for key in (
                        "chute_cd",
                        "main_deploy_altitude_m",
                        "drogue_diameter",
                        "drogue_cd",
                        "nozzle_exit_pressure",
                        "use_wgs84",
                        "launch_latitude_deg",
                        "launch_longitude_deg",
                        "launch_altitude_m",
                        "boosters",
                    )
                },
            )

        ws.tasks.submit(
            "dispersion",
            work,
            on_result=self._done,
            on_error=self._failed,
            on_cancel=lambda: self.run_button.setEnabled(True),
        )

    def _failed(self, message: str) -> None:
        self.run_button.setEnabled(True)
        self.section.workspace.message.emit(tr("Dispersion failed: {message}", message=message))

    def _done(self, result: DispersionResult) -> None:
        self.run_button.setEnabled(True)
        self._result = result
        self.section.workspace.results["dispersion"] = result
        landed = result.n_landed > 1
        self.m_cep.set_value(result.cep_radius if landed else None)
        self.m_major.set_value(result.ellipse_semi_major if landed else None)
        self.m_apogee.set_value(result.apogee_mean)
        self.m_apogee_sd.set_value(result.apogee_std)
        self.m_landed.set_value(float(result.n_landed))
        self.plot.refresh()

    def _data(self):
        r = self._result
        return {
            "landing_east_m": r.landing_points[:, 0],
            "landing_north_m": r.landing_points[:, 1],
            "apogee_m": r.apogees,
        }

    def _render(self, figure) -> None:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, Ellipse
        from matplotlib.ticker import MaxNLocator

        p = theme.current()
        r = self._result
        scale = UNITS.show(1.0, Quantity.LENGTH)
        unit = UNITS.unit(Quantity.LENGTH)
        ax1, ax2 = figure.subplots(1, 2, width_ratios=[1.3, 1.0])
        if r.n_landed > 1:
            pts = r.landing_points * scale
            ax1.scatter(pts[:, 0], pts[:, 1], s=8, color=p.series[1], alpha=0.7, linewidths=0)
            centre = (r.landing_x_mean * scale, r.landing_y_mean * scale)
            ax1.add_patch(
                Circle(centre, r.cep_radius * scale, fill=False, color=p.text, linewidth=1.0)
            )
            ax1.add_patch(
                Ellipse(
                    centre,
                    2 * r.ellipse_semi_major * scale,
                    2 * r.ellipse_semi_minor * scale,
                    angle=r.ellipse_angle_deg,
                    fill=False,
                    color=p.signal,
                    linewidth=1.2,
                )
            )
            ax1.plot([0], [0], marker="^", color=p.text, markersize=6)
            ax1.set_aspect("equal", adjustable="datalim")
            # Lines for the outlines, not the filled boxes patches get by default
            ax1.legend(
                handles=[
                    Line2D([], [], linestyle="", marker="o", markersize=4, color=p.series[1]),
                    Line2D([], [], color=p.text, linewidth=1.0),
                    Line2D([], [], color=p.signal, linewidth=1.2),
                    Line2D([], [], linestyle="", marker="^", markersize=6, color=p.text),
                ],
                labels=[tr("landings"), "CEP", tr("99.7 % ellipse"), tr("pad")],
                loc="upper left",
                bbox_to_anchor=(0.0, -0.14),
                ncols=4,
                columnspacing=1.4,
                handlelength=1.6,
            )
        else:
            ax1.text(
                0.5,
                0.5,
                tr("Fewer than two runs landed\nbefore the time limit."),
                ha="center",
                va="center",
                transform=ax1.transAxes,
                color=p.muted,
                fontsize=9,
            )
        ax1.set_xlabel(tr("East  [{unit}]", unit=unit))
        ax1.set_ylabel(tr("North  [{unit}]", unit=unit))
        ax1.set_title(
            tr("Landing points, {landed} of {runs}", landed=r.n_landed, runs=r.num_simulations)
        )
        divisor = 1000.0 if UNITS.system == UnitSystem.SI else 1.0
        ax2.hist(
            r.apogees * scale / divisor,
            bins=min(30, max(8, len(r.apogees) // 5)),
            color=p.signal,
            alpha=0.85,
        )
        ax2.set_xlabel(tr("Apogee  [{unit}]", unit="km" if divisor > 1 else unit))
        ax2.set_ylabel(tr("Runs"))
        ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.set_title(tr("Apogee spread"))
