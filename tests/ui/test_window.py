"""End-to-end checks of the desktop application, headless."""

import json

import numpy as np
import pytest
from PyQt6.QtWidgets import QTabWidget


def test_every_section_and_tab_builds(example, qapp):
    win = example
    assert [s.title for s in win.sections] == ["Engine", "Vehicle", "Flight", "Analysis", "Log"]
    for index, section in enumerate(win.sections):
        win.show_section(index)
        qapp.processEvents()
        assert section.built
        for tabs in section.findChildren(QTabWidget):
            for tab in range(tabs.count()):
                tabs.setCurrentIndex(tab)
                qapp.processEvents()


def test_engine_run_fills_metrics_and_header(example, qapp):
    win = example
    win.show_section(0)
    win.run_current()
    qapp.processEvents()
    result = win.workspace.result
    assert result is not None
    # NASA-CEA-validated frozen expansion for the example: about 257 s in vacuum
    assert result.vacuum.isp == pytest.approx(257.3, abs=0.5)
    assert "Converged" in win.header._state.text()
    assert len(win.workspace.run.profile["mach"]) == len(win.workspace.run.contour.x)


def test_flight_runs_the_engine_first_when_needed(example, qapp):
    win = example
    win.show_section(2)
    win.run_current()
    qapp.processEvents()
    flight = win.sections[2]._result
    assert flight is not None and flight.ground_impact
    assert 4000.0 < flight.apogee_altitude < 9000.0


def test_editing_an_input_marks_the_project_modified(example, qapp):
    win = example
    win.show_section(0)
    engine = win.sections[0]
    engine.pc.set_value_si(30e5)
    engine.pc.changed_si.emit(30e5)
    assert win.workspace.data.engine.chamber_pressure_bar == pytest.approx(30.0)
    assert win.workspace.project.is_modified
    assert win.windowTitle().startswith("kerolox_sounding_rocket *")


def test_units_switch_keeps_si_values(example, qapp):
    from ensim.utils.units import UnitSystem

    win = example
    win.show_section(0)
    field = win.sections[0].pc
    before = field.value_si()
    win.set_units(UnitSystem.IMPERIAL)
    assert field.suffix().strip() == "psi"
    assert field.value() == pytest.approx(before / 6894.757, rel=1e-3)
    assert field.value_si() == pytest.approx(before)
    win.set_units(UnitSystem.SI)


def test_theme_switch_and_analysis_views(example, qapp):
    win = example
    win.show_section(0)
    win.run_current()
    win.show_section(3)
    analysis = win.sections[3]
    analysis.sweep.run()
    assert analysis.sweep._result is not None
    assert np.all(np.isfinite(analysis.sweep._result.isp_vacuum))
    analysis.uncertainty.samples.setValue(200)
    analysis.uncertainty.run()
    spread = analysis.uncertainty._result
    engine = win.workspace.result.operating
    assert spread.nominal_thrust == pytest.approx(engine.thrust)
    assert spread.thrust_mean == pytest.approx(engine.thrust, rel=0.01)
    assert spread.isp_mean == pytest.approx(engine.isp, rel=0.01)
    from ensim.utils.units import UnitSystem

    optimise = analysis.optimize
    for problem in ("nozzle", "stages", "ascent"):
        optimise.problem.set_value(problem)
        optimise.run()
        assert optimise._result is not None, optimise.message.text()
        labels = [optimise.table.item(r, 0).text() for r in range(optimise.table.rowCount())]
        assert labels and all("_" not in label for label in labels)
        assert "complete" not in optimise.message.text()
    assert optimise._result.success, optimise.message.text()
    values = {
        optimise.table.item(r, 0).text(): optimise.table.item(r, 1).text()
        for r in range(optimise.table.rowCount())
    }
    assert values["Burnout altitude"].endswith(" m")
    win.set_units(UnitSystem.IMPERIAL)
    assert optimise.table.item(3, 1).text().endswith(" ft")
    win.set_units(UnitSystem.SI)
    analysis.moc._from_engine()
    analysis.moc.run()
    assert analysis.moc._contour is not None
    analysis.compare.pin()
    analysis.compare.pin()
    assert analysis.compare.table.rowCount() == 2
    win.set_theme("paper")
    qapp.processEvents()
    win.set_theme("console")


def test_report_and_json_export(example, qapp, tmp_path):
    from ensim.ui.report import write_json, write_report

    win = example
    win.show_section(2)
    win.run_current()
    report = tmp_path / "report.md"
    data = tmp_path / "results.json"
    write_report(win.workspace, report)
    write_json(win.workspace, data)
    text = report.read_text(encoding="utf-8")
    assert "## Engine" in text and "## Flight" in text
    parsed = json.loads(data.read_text(encoding="utf-8"))
    assert parsed["engine"]["vacuum"]["isp"] == pytest.approx(win.workspace.result.vacuum.isp)
    assert parsed["flight"]["apogee_m"] > 0.0
    assert parsed["engine_matches_project"] is True
    assert "edited after this run" not in text

    engine_inputs = win.workspace.data.engine
    win.workspace.update("engine", of_ratio=engine_inputs.of_ratio + 0.1)
    write_report(win.workspace, report)
    write_json(win.workspace, data)
    assert "edited after this run" in report.read_text(encoding="utf-8")
    assert json.loads(data.read_text(encoding="utf-8"))["engine_matches_project"] is False


def test_bad_project_file_is_reported_not_raised(window, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[2]))
    bad = tmp_path / "bad.ensim"
    bad.write_text("{", encoding="utf-8")
    assert not window.open_path(bad, confirm=False)
    assert shown and "not a valid project" in shown[0]


def test_failed_cooling_run_clears_the_previous_result(example, qapp):
    win = example
    win.show_section(0)
    win.run_current()
    engine = win.sections[0]
    engine.views.setCurrentIndex(4)  # Cooling
    qapp.processEvents()
    cooling = engine.cooling.widget
    cooling.run()
    assert cooling._results is not None
    # Channels so small that the pressure drop exceeds the inlet pressure
    cooling.width.set_value_si(2e-4)
    cooling.height.set_value_si(2e-4)
    cooling.inlet_p_ratio.set_value_si(1.05)
    cooling.run()
    assert cooling._results is None
    assert cooling.m_wall._si is None
    assert "pressure drop exceeds the inlet pressure" in cooling.note.text()


def test_changed_engine_inputs_are_never_used_with_the_old_result(example, qapp):
    win = example
    win.show_section(0)
    win.run_current()
    workspace = win.workspace
    first = workspace.result
    assert workspace.engine_is_current()

    engine = win.sections[0]
    engine.pc.set_value_si(30e5)
    engine.pc.changed_si.emit(30e5)
    assert not workspace.engine_is_current()
    assert "Inputs changed" in win.header._state.text()
    messages = []
    workspace.message.connect(messages.append)
    assert workspace.current_result() is None
    assert "changed since the last run" in messages[-1]

    # Uncertainty refuses the outdated result; the flight runs the engine again first
    win.show_section(3)
    uncertainty = win.sections[3].uncertainty
    uncertainty.run()
    assert uncertainty._result is None
    win.show_section(2)
    win.run_current()
    assert workspace.engine_is_current()
    assert workspace.result is not first
    assert workspace.result.inputs.chamber_pressure == pytest.approx(30e5)
    assert win.sections[2]._result is not None
    assert "Converged" in win.header._state.text()

    # Putting the value back makes the result current again without a run
    win.show_section(0)
    engine.pc.set_value_si(31e5)
    engine.pc.changed_si.emit(31e5)
    assert "Inputs changed" in win.header._state.text()
    engine.pc.set_value_si(30e5)
    engine.pc.changed_si.emit(30e5)
    assert workspace.engine_is_current()
    assert "Converged" in win.header._state.text()


def test_stage_table_follows_the_unit_system(example, qapp):
    from ensim.utils.units import UnitSystem

    win = example
    win.show_section(1)
    stages = win.sections[1].stages
    before = stages._configs()
    delta_v = stages._vehicle.get_total_delta_v()
    assert "[t]" in stages.table.horizontalHeaderItem(1).text()
    dry_tonnes = float(stages.table.item(0, 1).text())
    try:
        win.set_units(UnitSystem.IMPERIAL)
        assert "[klb]" in stages.table.horizontalHeaderItem(1).text()
        assert "[klbf]" in stages.table.horizontalHeaderItem(4).text()
        assert "[ft/s]" in stages.breakdown.horizontalHeaderItem(1).text()
        assert float(stages.table.item(0, 1).text()) == pytest.approx(
            dry_tonnes * 2.2046226, rel=1e-5
        )
        after = stages._configs()
        for old, new in zip(before, after, strict=True):
            assert new["dry_mass"] == pytest.approx(old["dry_mass"], rel=1e-5)
            assert new["thrust_vac_per_engine"] == pytest.approx(
                old["thrust_vac_per_engine"], rel=1e-5
            )
        assert stages._vehicle.get_total_delta_v() == pytest.approx(delta_v, rel=1e-5)
    finally:
        win.set_units(UnitSystem.SI)
    assert "[t]" in stages.table.horizontalHeaderItem(1).text()
    assert float(stages.table.item(0, 1).text()) == pytest.approx(dry_tonnes, rel=1e-5)


def test_tables_and_differences_use_the_selected_units(example, qapp):
    from ensim.utils.units import UnitSystem

    win = example
    win.show_section(0)
    win.run_current()
    engine = win.sections[0]
    engine.views.setCurrentIndex(4)  # Cooling
    qapp.processEvents()
    cooling = engine.cooling.widget
    cooling.run()
    assert cooling._results is not None
    margin_k = cooling.m_margin._si
    win.show_section(2)
    win.run_current()
    flight = win.sections[2]
    win.show_section(3)
    compare = win.sections[3].compare
    compare.pin()
    try:
        win.set_units(UnitSystem.IMPERIAL)
        qapp.processEvents()
        # A temperature difference: 1 K is 1.8 °R, with no offset
        assert cooling.m_margin._unit_label.text() == "°R"
        assert cooling.m_margin._shown == pytest.approx(1.8 * margin_k)
        assert flight.events.horizontalHeaderItem(2).text() == "Altitude  [ft]"
        apogee_row = [
            r
            for r in range(flight.events.rowCount())
            if flight.events.item(r, 0).text() == "Apogee"
        ][0]
        shown = float(flight.events.item(apogee_row, 2).text().replace("\u2009", ""))
        assert shown == pytest.approx(flight._result.apogee_altitude / 0.3048, rel=1e-3)
        assert compare.table.horizontalHeaderItem(3).text() == "Pc  [psi]"
        pc = float(compare.table.item(0, 3).text().replace("\u2009", ""))
        assert pc == pytest.approx(
            win.workspace.result.inputs.chamber_pressure / 6894.757, rel=1e-3
        )
    finally:
        win.set_units(UnitSystem.SI)
    assert flight.events.horizontalHeaderItem(2).text() == "Altitude  [m]"


def test_a_wind_table_replaces_the_surface_wind(example, qapp, tmp_path):
    win = example
    win.show_section(2)
    qapp.processEvents()
    flight = win.sections[2]
    messages = []
    win.workspace.message.connect(messages.append)
    assert flight.wind.isEnabled() and not flight.wind_clear.isEnabled()
    assert not flight.dispersion.table_sigma.isEnabled()

    bad = tmp_path / "bad.csv"
    bad.write_text("0, 3, 270\n0, 4, 270\n", encoding="utf-8")
    assert not flight.load_wind_table(bad)
    assert "Wind table not loaded" in messages[-1] and "increasing" in messages[-1]
    assert win.workspace.data.environment.wind_profile == []

    good = tmp_path / "sounding.csv"
    good.write_text("height,speed,from\n0,3,270\n1000,8,280\n9000,25,300\n", encoding="utf-8")
    assert flight.load_wind_table(good)
    assert win.workspace.data.environment.wind_profile == [
        [0.0, 3.0, 270.0],
        [1000.0, 8.0, 280.0],
        [9000.0, 25.0, 300.0],
    ]
    assert not flight.wind.isEnabled() and not flight.wind_dir.isEnabled()
    assert "3 levels, 0 to 9,000 m" in flight.wind_note.text()
    assert flight.dispersion.table_sigma.isEnabled()
    assert not flight.dispersion.wind_mean.isEnabled()

    win.run_current()
    qapp.processEvents()
    windy = flight._result
    assert windy is not None and windy.ground_impact
    # The table goes into the saved project and comes back with it
    path = win.workspace.project.save(tmp_path / "windy")
    flight.clear_wind_table()
    assert flight.wind.isEnabled() and "No wind table" in flight.wind_note.text()
    win.run_current()
    qapp.processEvents()
    calm = flight._result
    assert abs(calm.landing_x - windy.landing_x) > 10.0
    assert win.open_path(path, confirm=False)
    qapp.processEvents()
    assert len(win.workspace.data.environment.wind_profile) == 3
    assert not flight.wind.isEnabled()


def test_the_geometry_drag_model_is_chosen_on_the_vehicle_page(example, qapp):
    win = example
    win.show_section(0)
    win.run_current()
    win.show_section(1)
    qapp.processEvents()
    vehicle = win.sections[1]
    # The example ships with the geometry model; start from the constant one
    assert vehicle.drag_model.value() == "geometry" and not vehicle.cd.isEnabled()
    vehicle.drag_model.set_value("constant")
    vehicle._redraw.stop()
    vehicle._update_design()
    assert vehicle.cd.isEnabled() and not vehicle.finish.isEnabled()
    constant = win.workspace.data.rocket.axial_drag_coefficient
    assert vehicle.m_cd_peak._si == pytest.approx(constant)
    assert "underestimates" in vehicle.drag_note.text()

    vehicle.drag_model.set_value("geometry")
    vehicle._redraw.stop()
    vehicle._update_design()
    assert win.workspace.data.rocket.drag_model == "geometry"
    assert not vehicle.cd.isEnabled() and vehicle.finish.isEnabled()
    assert vehicle.m_cd_peak._si > 1.2 * vehicle.m_cd_low._si
    assert 0.9 < vehicle.m_cd_peak_mach._si < 1.3
    data = vehicle._drag_data()
    assert {"mach", "cd_coasting", "cd_burning", "cd_friction", "cd_base"} <= set(data)
    assert np.all(data["cd_burning"] <= data["cd_coasting"])

    win.show_section(2)
    win.run_current()
    qapp.processEvents()
    flight = win.sections[2]._result
    assert flight is not None and flight.ground_impact
    win.workspace.update("rocket", drag_model="constant")
    win.run_current()
    qapp.processEvents()
    assert win.sections[2]._result.apogee_altitude != flight.apogee_altitude


def test_flight_export_from_the_file_menu(example, qapp, tmp_path, monkeypatch):
    win = example
    messages = []
    monkeypatch.setattr(win, "notify", messages.append)
    win.export_flight()
    assert messages == ["Fly the vehicle before exporting the flight"]
    win.show_section(2)
    win.run_current()
    qapp.processEvents()
    win.write_flight(tmp_path / "flight.csv")
    win.write_flight(tmp_path / "flight.kml")
    assert (tmp_path / "flight.csv").read_text(encoding="utf-8").startswith("# EnSim flight")
    assert "<LineString>" in (tmp_path / "flight.kml").read_text(encoding="utf-8")
    assert messages[-2] == "Flight written to flight.csv"
    assert messages[-1].startswith("Track written to flight.kml")


def test_reports_with_figures_as_web_page_and_pdf(example, qapp, tmp_path):
    from ensim.ui import theme
    from ensim.ui.units import UNITS
    from ensim.utils.units import UnitSystem

    win = example
    win.show_section(2)
    win.run_current()
    qapp.processEvents()
    palette = theme.current()
    win.set_units(UnitSystem.IMPERIAL)
    try:
        figures = win.report_figures("svg")
        # Only plots with data are drawn: no dispersion was run, no cooling
        assert set(figures) == {
            "nozzle", "nozzle_flow", "altitude", "vehicle", "drag", "trajectory", "histories",
        }  # fmt: skip
        assert all(image.lstrip().startswith(b"<?xml") for image in figures.values())
        # Drawn in SI and on paper, and the window keeps its own units and palette
        assert b"[ft]" not in figures["trajectory"]
        assert theme.PAPER.bg.encode() in figures["trajectory"]
        assert UNITS.system is UnitSystem.IMPERIAL and theme.current() is palette

        page = tmp_path / "report.html"
        win.write_report(page)
        text = page.read_text(encoding="utf-8")
        assert text.startswith("<!DOCTYPE html>") and text.count("<figure>") == 7
        assert "<h2>Flight</h2>" in text and "<td>Apogee</td>" in text
        assert "<h2>Vehicle: " in text and "Static margin, full" in text
        assert "http" not in text.split("</style>")[1]  # nothing fetched from elsewhere

        pdf = tmp_path / "report.pdf"
        win.write_report(pdf)
        content = pdf.read_bytes()
        assert content.startswith(b"%PDF") and len(content) > 100_000
    finally:
        win.set_units(UnitSystem.SI)
    markdown = tmp_path / "report.md"
    win.write_report(markdown)
    assert "## Vehicle: " in markdown.read_text(encoding="utf-8")


def test_undo_and_redo_of_project_inputs(example, qapp, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    win = example
    ws = win.workspace
    win.show_section(0)
    qapp.processEvents()
    engine = win.sections[0]
    assert not win.undo_action.isEnabled() and not win.redo_action.isEnabled()

    # Typing a value into a field is one step
    engine.pc.setFocus()
    engine.pc.setValue(35.0)
    assert ws.data.engine.chamber_pressure_bar == pytest.approx(35.0)
    assert win.undo_action.isEnabled()
    # Stepping the same field again at once belongs to the same step
    engine.pc.setValue(36.0)
    assert len(ws._undo) == 1
    # A change on another page, later
    monkeypatch.setattr(ws, "MERGE_WINDOW", 0.0)
    win.show_section(1)
    qapp.processEvents()
    vehicle = win.sections[1]
    vehicle.body_length.setValue(2.4)
    assert ws.data.rocket.body_length == pytest.approx(2.4)
    assert len(ws._undo) == 2

    # Ctrl+Z works with the cursor in a number field, and shows the page it changed
    vehicle.body_length.setFocus()
    QTest.keyClick(vehicle.body_length, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert ws.data.rocket.body_length == pytest.approx(1.8)
    assert vehicle.body_length.value_si() == pytest.approx(1.8)
    win.undo()
    assert ws.data.engine.chamber_pressure_bar == pytest.approx(20.0)
    assert engine.pc.value_si() == pytest.approx(20e5)
    assert win.current_section() is engine
    assert not win.undo_action.isEnabled() and win.redo_action.isEnabled()

    win.redo()
    assert ws.data.engine.chamber_pressure_bar == pytest.approx(36.0)
    QTest.keyClick(win, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert ws.data.rocket.body_length == pytest.approx(2.4)
    assert not win.redo_action.isEnabled()

    # A new edit after an undo drops the redo branch; opening a project clears the history
    win.undo()
    vehicle.body_length.setValue(3.0)
    assert not win.redo_action.isEnabled() and len(ws._undo) == 2
    ws.project._modified = False
    win.new_project()
    assert not win.undo_action.isEnabled() and not ws._undo


def test_a_propellant_of_ones_own_on_the_engine_page(example, qapp, tmp_path, monkeypatch):
    from ensim.core import propellants
    from ensim.core.propellants import custom_propellant, register_propellant
    from ensim.ui.sections.engine import _DEFINE
    from ensim.ui.widgets.propellant_dialog import PropellantDialog

    win = example
    win.show_section(0)
    qapp.processEvents()
    engine = win.sections[0]
    try:
        # The dialog checks the entry and reports what is wrong with it
        dialog = PropellantDialog("fuel", None, win)
        dialog.key.setText("LOX")
        dialog.formula.setText("C3H8O")
        dialog.enthalpy.setValue(-318.1)
        assert "60.09" in dialog.summary.text() or "60.10" in dialog.summary.text()
        dialog.accept()
        assert "built-in" in dialog.problem.text() and dialog.propellant is None
        dialog.key.setText("ipa")
        dialog.name.setText("Isopropanol")
        dialog.accept()
        assert dialog.propellant.key == "IPA" and "IPA" in propellants.PROPELLANTS

        # Cancelling "Define…" leaves the project's fuel selected
        monkeypatch.setattr(engine, "_ask_propellant", lambda role, existing: None)
        engine.fuel.set_value(_DEFINE)
        engine._propellant_picked("fuel")
        assert engine.fuel.value() == "RP-1" and win.workspace.data.engine.fuel == "RP-1"

        # Defining one selects it, lists it, and the engine runs on it
        monkeypatch.setattr(engine, "_ask_propellant", lambda role, existing: dialog.propellant)
        engine.fuel.set_value(_DEFINE)
        engine._propellant_picked("fuel")
        assert win.workspace.data.engine.fuel == "IPA"
        assert engine.fuel.value() == "IPA" and engine.oxidizer.findData("IPA") < 0
        engine.of_ratio.setValue(1.6)
        win.run_current()
        qapp.processEvents()
        first = win.workspace.result
        assert first is not None and first.inputs.fuel == "IPA"
        assert win.workspace.engine_is_current()

        # Editing the definition under the same key outdates the result
        seen = []

        def edit(role, existing):
            seen.append(existing)
            return register_propellant(custom_propellant("IPA", "fuel", "C3H8O", -250.0))

        monkeypatch.setattr(engine, "_ask_propellant", edit)
        engine.fuel.set_value(_DEFINE)
        engine._propellant_picked("fuel")
        assert seen[0] is dialog.propellant  # opened on the current one
        assert not win.workspace.engine_is_current()
        win.run_current()
        qapp.processEvents()
        assert win.workspace.result.chamber_temperature > first.chamber_temperature

        # It travels with the project
        path = win.workspace.project.save(tmp_path / "ipa")
        del propellants.PROPELLANTS["IPA"]
        assert win.open_path(path, confirm=False)
        qapp.processEvents()
        assert engine.fuel.value() == "IPA"
        assert propellants.PROPELLANTS["IPA"].molar_enthalpy == pytest.approx(-250e3)
    finally:
        propellants.PROPELLANTS.pop("IPA", None)


def test_shifting_equilibrium_is_chosen_on_the_engine_page(example, qapp, tmp_path):
    win = example
    win.show_section(0)
    win.run_current()
    qapp.processEvents()
    engine = win.sections[0]
    frozen = win.workspace.result
    assert engine.nozzle_flow.value() == "frozen"
    assert "frozen at the chamber" in engine.regime.text()
    frozen_exit_temperature = win.workspace.run.profile["temperature"][-1]

    engine.nozzle_flow.set_value("shifting")
    assert win.workspace.data.engine.nozzle_flow == "shifting"
    assert not win.workspace.engine_is_current()
    win.run_current()
    qapp.processEvents()
    shifting = win.workspace.result
    assert shifting.inputs.nozzle_flow == "shifting"
    assert 1.02 < shifting.vacuum.isp / frozen.vacuum.isp < 1.10
    assert "Shifting equilibrium" in engine.regime.text()
    # The wall profile is the equilibrium one: hotter at the exit, same chamber
    profile = win.workspace.run.profile
    assert profile["temperature"][-1] > frozen_exit_temperature + 50.0
    assert profile["pressure"][0] == pytest.approx(shifting.inputs.chamber_pressure, rel=0.02)
    data = engine._composition_data()
    radicals = [i for i, name in enumerate(data["species"]) if name in ("H", "OH", "O")]
    assert all(data["mole_fraction_exit"][i] < data["mole_fraction"][i] for i in radicals)
    figure = engine.composition_plot.render_image("svg")
    assert b"at the nozzle exit" in figure

    # Saved with the project and offered by the command line
    path = win.workspace.project.save(tmp_path / "shifting")
    assert json.loads(path.read_text(encoding="utf-8"))["engine"]["nozzle_flow"] == "shifting"
    assert win.open_path(path, confirm=False)
    qapp.processEvents()
    assert engine.nozzle_flow.value() == "shifting"


def test_a_booster_is_added_edited_flown_and_undone(example, qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QTabWidget

    win = example
    ws = win.workspace
    monkeypatch.setattr(ws, "MERGE_WINDOW", 0.0)
    win.show_section(1)
    qapp.processEvents()
    vehicle = win.sections[1]
    view = vehicle.boosters
    titles = [
        tabs.tabText(i) for tabs in vehicle.findChildren(QTabWidget) for i in range(tabs.count())
    ]
    assert "Boosters" in titles and "Delta-v" in titles
    assert not view.editor.isEnabled() and not view.remove_button.isEnabled()
    assert "single stage" in view.note.text()

    def redraw():
        # The diagram and the metrics follow an edit after a short pause
        vehicle._redraw.stop()
        vehicle._update_design()

    view.add()
    qapp.processEvents()
    assert [booster.name for booster in ws.data.boosters] == ["Booster"]
    assert view.editor.isEnabled() and view.which.count() == 1
    redraw()
    # The vehicle on the pad: both stages, and a margin from both fin sets
    rocket = ws.rocket()
    (booster,) = ws.boosters()
    assert view.m_mass._si == pytest.approx(rocket.wet_mass + booster.wet_mass)
    assert view.m_tw._si > 1.0 and view.m_margin._si > 1.0
    assert vehicle._stack_end() == pytest.approx(rocket.total_length + booster.body.length)
    # The geometry drag model does not use the constant coefficient
    assert not view.stack_cd.isEnabled()

    view.propellant.setValue(4.0)
    view.separation_delay.setValue(0.8)
    qapp.processEvents()
    assert ws.data.boosters[0].propellant_mass == pytest.approx(4.0)
    assert ws.data.boosters[0].separation_delay == pytest.approx(0.8)
    view.fin_count.set_value(0)
    redraw()
    assert ws.data.boosters[0].fin_count == 0 and not view.fin_span.isEnabled()
    assert view.m_margin._si < 1.0 and "enlarge the booster fins" in view.note.text()
    win.undo()
    assert ws.data.boosters[0].fin_count == 4 and view.fin_span.isEnabled()

    # The engine result fills the booster's engine, and can be taken back
    win.show_section(0)
    win.run_current()
    win.show_section(1)
    view.take_engine()
    assert ws.data.boosters[0].thrust_vac == pytest.approx(ws.result.vacuum.thrust)
    assert ws.data.boosters[0].isp_vac == pytest.approx(ws.result.vacuum.isp)
    win.undo()
    assert ws.data.boosters[0].thrust_vac == pytest.approx(1500.0)

    win.show_section(2)
    win.run_current()
    qapp.processEvents()
    flight = win.sections[2]
    result = flight._result
    assert [event.name for event in result.stage_events] == [
        "Booster burnout",
        "Booster separation",
        "Main engine ignition",
    ]
    assert result.stage_events[1].time == pytest.approx(result.stage_events[0].time + 0.8)
    labels = [flight.events.item(row, 0).text() for row in range(flight.events.rowCount())]
    assert labels[:5] == [
        "Liftoff",
        "Booster burnout",
        "Booster separation",
        "Main engine ignition",
        "Main engine burnout",
    ]
    assert "Booster landing" in labels
    assert "point masses" in flight.flight_note.text() or "Peak Mach" in flight.flight_note.text()
    flight.trajectory_plot.refresh()

    # Saved, reopened, reported
    path = tmp_path / "staged.ensim"
    ws.save(path)
    win.write_report(tmp_path / "staged.md")
    report = (tmp_path / "staged.md").read_text(encoding="utf-8")
    assert "lifts off on 1 booster" in report and "Booster came down" in report
    assert win.open_path(path, remember=False, confirm=False)
    assert len(ws.data.boosters) == 1 and view.which.count() == 1
    assert view.propellant.value_si() == pytest.approx(4.0)

    # A second booster goes to the bottom and fires first; removing puts things back
    view.add()
    assert [booster.name for booster in ws.data.boosters] == ["Booster 2", "Booster"]
    assert view.index() == 0 and "fires first" in view.which.currentText()
    view.remove()
    assert [booster.name for booster in ws.data.boosters] == ["Booster"]
    win.undo()
    assert len(ws.data.boosters) == 2
    win.undo()
    win.redo()
    assert len(ws.data.boosters) == 2
    view.which.setCurrentIndex(1)
    view.remove()
    view.remove()
    assert ws.data.boosters == [] and not view.editor.isEnabled()
    redraw()
    assert vehicle._stack == []
