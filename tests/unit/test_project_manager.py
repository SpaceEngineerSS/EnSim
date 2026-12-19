import json
from pathlib import Path

import pytest

from ensim.core.project_manager import FORMAT_VERSION, ProjectFileError, ProjectManager
from ensim.core.rocket import NoseShape, create_default_rocket

EXAMPLES = Path(__file__).resolve().parents[2] / "src" / "ensim" / "examples"


@pytest.mark.parametrize(
    ("filename", "fuel", "oxidizer"),
    [
        ("h2_o2_vacuum.ensim", "LH2", "LOX"),
        ("methalox_sealevel.ensim", "LCH4", "LOX"),
        ("rp1_lox_reference.ensim", "RP-1", "LOX"),
    ],
)
def test_packaged_examples_load(filename, fuel, oxidizer):
    data = ProjectManager().load(EXAMPLES / filename)
    assert data.engine.fuel == fuel
    assert data.engine.oxidizer == oxidizer
    assert data.engine.chamber_pressure_bar > 0.0
    assert data.engine.expansion_ratio > 1.0


def test_round_trip_preserves_every_section(tmp_path):
    source = ProjectManager()
    source.new_project()
    source.update_inputs("LCH4", "LOX", 3.45, 120.0, 85.0, 42.0, 0.0)
    source.data.rocket.name = "Reference Vehicle"
    source.data.rocket.engine_mass_dry = 3.3
    source.data.recovery.dual_deploy = True
    source.data.environment.wind_speed = 4.0
    source.data.environment.wind_profile = [[0.0, 3.0, 270.0], [1500.0, 9.5, 285.0]]
    source.data.last_isp_vacuum = 355.2

    written = source.save(tmp_path / "round_trip")
    assert written.suffix == ".ensim"

    restored = ProjectManager()
    data = restored.load(written)
    assert data.version == FORMAT_VERSION
    assert data.engine == source.data.engine
    assert data.rocket == source.data.rocket
    assert data.recovery == source.data.recovery
    assert data.environment == source.data.environment
    assert data.last_isp_vacuum == pytest.approx(355.2)
    assert not restored.is_modified


def test_saved_dry_mass_and_tank_length_reach_the_rocket(tmp_path):
    project = ProjectManager()
    project.new_project()
    project.data.rocket.engine_mass_dry = 4.2
    project.data.rocket.tank_length = 0.7
    rocket = project.build_rocket()
    assert rocket.engine.engine_mass_dry == pytest.approx(4.2)
    assert rocket.engine.tank_length == pytest.approx(0.7)


def test_default_project_rocket_matches_default_rocket():
    built = ProjectManager().build_rocket()
    default = create_default_rocket()
    assert built.wet_mass == pytest.approx(default.wet_mass)
    assert built.total_length == pytest.approx(default.total_length)


def test_haack_nose_survives_and_unknown_shape_is_reported():
    project = ProjectManager()
    project.data.rocket.nose_shape = "haack"
    assert project.build_rocket().nose.shape is NoseShape.HAACK
    project.data.rocket.nose_shape = "bullet"
    with pytest.raises(ProjectFileError, match="bullet"):
        project.build_rocket()


def test_v1_flat_file_and_unknown_fields_load(tmp_path):
    flat = tmp_path / "old.ensim"
    flat.write_text(
        json.dumps({"fuel": "CH4", "oxidizer": "O2", "of_ratio": 3.2}), encoding="utf-8"
    )
    migrated = ProjectManager().load(flat).engine
    assert migrated.of_ratio == pytest.approx(3.2)
    assert (migrated.fuel, migrated.oxidizer) == ("LCH4", "LOX")

    newer = tmp_path / "newer.ensim"
    newer.write_text(
        json.dumps({"meta": {"version": "9.0"}, "engine": {"fuel": "H2", "future_field": 1}}),
        encoding="utf-8",
    )
    assert ProjectManager().load(newer).engine.fuel == "H2"


def test_invalid_file_raises_and_keeps_previous_path(tmp_path):
    path = tmp_path / "invalid.ensim"
    path.write_text("not json", encoding="utf-8")
    project = ProjectManager()
    with pytest.raises(ProjectFileError, match="not a valid project"):
        project.load(path)
    assert project.current_path is None
    with pytest.raises(ProjectFileError):
        project.load(tmp_path / "missing.ensim")


def test_save_without_path_is_an_error():
    with pytest.raises(ProjectFileError):
        ProjectManager().save()


def test_v3_ambient_label_becomes_a_pressure(tmp_path):
    path = tmp_path / "v3.ensim"
    path.write_text(
        json.dumps({"meta": {"version": "3.0"}, "engine": {"ambient": "Sea Level (1.01 bar)"}}),
        encoding="utf-8",
    )
    assert ProjectManager().load(path).engine.ambient_pressure_bar == pytest.approx(1.01)


def test_flight_arguments_match_the_engine_at_every_back_pressure():
    from ensim.core.constants import P_ATM
    from ensim.core.engine import EngineInputs, analyze_engine
    from ensim.core.project_manager import flight_arguments

    project = ProjectManager()
    data = project.load(EXAMPLES / "kerolox_sounding_rocket.ensim")
    data.environment.launch_azimuth = 40.0
    data.environment.launch_altitude = 1200.0
    engine = data.engine
    result = analyze_engine(
        EngineInputs(
            engine.fuel,
            engine.oxidizer,
            engine.of_ratio,
            engine.chamber_pressure_bar * 1e5,
            engine.expansion_ratio,
            throat_area=engine.throat_area_cm2 * 1e-4,
            eta_cstar=engine.eta_cstar,
            eta_cf=engine.eta_cf,
            nozzle_half_angle_deg=engine.alpha_deg,
        )
    )
    arguments = flight_arguments(data, project.build_rocket(), result)

    # The flight model's thrust law F_vac - pa * A reproduces the engine's sea-level thrust
    flown = arguments["thrust_vac"] - P_ATM * arguments["exit_area"]
    assert flown == pytest.approx(result.sea_level.thrust, rel=1e-9)
    assert arguments["exit_area"] < engine.throat_area_cm2 * 1e-4 * engine.expansion_ratio
    assert arguments["launch_azimuth_deg"] == 40.0
    assert arguments["launch_altitude_m"] == 1200.0
    assert arguments["burn_time"] == pytest.approx(
        project.build_rocket().engine.propellant_mass / result.vacuum.mass_flow_rate
    )


def test_flight_arguments_need_a_throat_area():
    from ensim.core.engine import EngineInputs, analyze_engine
    from ensim.core.project_manager import flight_arguments

    project = ProjectManager()
    result = analyze_engine(EngineInputs("LH2", "LOX", 6.0, 70e5, 40.0))
    with pytest.raises(ValueError, match="throat area"):
        flight_arguments(project.data, project.build_rocket(), result)


def _example() -> dict:
    path = Path(__file__).parents[2] / "src/ensim/examples/kerolox_sounding_rocket.ensim"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("section", "key", "value", "expected"),
    [
        ("engine", "of_ratio", "abc", "engine.of_ratio must be a number"),
        ("engine", "of_ratio", None, "engine.of_ratio must be a number"),
        ("engine", "of_ratio", True, "engine.of_ratio must be a number"),
        ("engine", "chamber_pressure_bar", -1.0, "greater than 0; the file has -1"),
        ("engine", "expansion_ratio", 1.0, "engine.expansion_ratio must be greater than 1"),
        ("engine", "eta_cf", 1.2, "engine.eta_cf must be between 0 and 1"),
        ("engine", "eta_cstar", 0.0, "engine.eta_cstar must be between 0 and 1, above 0"),
        ("engine", "fuel", "", "engine.fuel must be a non-empty text"),
        ("engine", "fuel", 5, "engine.fuel must be a non-empty text"),
        ("rocket", "body_diameter", 0.0, "rocket.body_diameter must be greater than 0"),
        ("rocket", "nose_mass", -0.1, "rocket.nose_mass must be at least 0"),
        ("rocket", "fin_count", 3.5, "rocket.fin_count must be a whole number"),
        ("rocket", "nose_shape", "pointy", "rocket.nose_shape must be one of"),
        ("recovery", "dual_deploy", "yes", "recovery.dual_deploy must be true or false"),
        ("recovery", "main_cd", float("nan"), "recovery.main_cd must be a finite number"),
        ("environment", "launch_angle", 95.0, "environment.launch_angle must be between 0 and 90"),
        ("environment", "launch_altitude", -900.0, "environment.launch_altitude must be at least"),
    ],
)
def test_bad_values_are_refused_on_load_with_the_field_named(
    tmp_path, section, key, value, expected
):
    raw = _example()
    raw[section][key] = value
    path = tmp_path / "bad.ensim"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ProjectFileError, match=expected):
        ProjectManager().load(path)


def test_whole_numbers_and_integers_are_accepted_for_each_other(tmp_path):
    raw = _example()
    raw["rocket"]["fin_count"] = 3.0
    raw["engine"]["chamber_pressure_bar"] = 30
    raw["results"] = {"isp_vacuum": "n/a", "thrust": float("nan"), "apogee": 1200}
    raw["meta"]["version"] = 4
    path = tmp_path / "ok.ensim"
    path.write_text(json.dumps(raw), encoding="utf-8")
    data = ProjectManager().load(path)
    assert data.rocket.fin_count == 3 and isinstance(data.rocket.fin_count, int)
    assert data.engine.chamber_pressure_bar == 30.0
    assert isinstance(data.engine.chamber_pressure_bar, float)
    # Cached results that make no sense are dropped, not fatal
    assert data.last_isp_vacuum is None and data.last_thrust is None
    assert data.last_apogee == 1200.0


@pytest.mark.parametrize("section", ["meta", "engine", "rocket", "recovery", "environment"])
def test_a_section_that_is_not_an_object_is_refused(tmp_path, section):
    raw = _example()
    raw[section] = [1, 2]
    path = tmp_path / "bad.ensim"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ProjectFileError, match=f"Section '{section}' must be an object"):
        ProjectManager().load(path)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("west", "environment.wind_profile must be a list"),
        ([[0.0, 3.0]], "rows must be three numbers"),
        ([[0.0, "3", 270.0]], "rows must be three numbers"),
        ([[500.0, 3.0, 270.0], [100.0, 4.0, 270.0]], "environment.wind_profile: .*increasing"),
        ([[0.0, -2.0, 270.0]], "environment.wind_profile: .*negative"),
    ],
)
def test_a_bad_wind_table_is_refused_at_load(tmp_path, rows, message):
    manager = ProjectManager()
    manager.new_project()
    raw = manager.to_dict()
    raw["environment"]["wind_profile"] = rows
    path = tmp_path / "wind.ensim"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ProjectFileError, match=message):
        ProjectManager().load(path)


def test_the_wind_table_reaches_the_flight_arguments():
    from types import SimpleNamespace

    from ensim.core.project_manager import flight_arguments

    manager = ProjectManager()
    data = manager.new_project()
    rocket = manager.build_rocket()
    result = SimpleNamespace(
        vacuum=SimpleNamespace(thrust=1500.0, isp=230.0, mass_flow_rate=0.6, exit_pressure=5e4),
        effective_exit_area=0.002,
    )
    assert flight_arguments(data, rocket, result)["wind_profile"] is None
    data.environment.wind_profile = [[0.0, 3.0, 270.0]]
    assert flight_arguments(data, rocket, result)["wind_profile"] == [[0.0, 3.0, 270.0]]


def test_drag_settings_reach_the_rocket_and_bad_ones_are_refused(tmp_path):
    manager = ProjectManager()
    data = manager.new_project()
    assert manager.build_rocket().drag_model == "constant"
    data.rocket.drag_model = "geometry"
    data.rocket.surface_roughness_um = 5.0
    data.rocket.fin_thickness = 0.004
    data.rocket.fin_profile = "airfoil"
    rocket = manager.build_rocket()
    assert rocket.drag_model == "geometry"
    assert rocket.surface_roughness == pytest.approx(5e-6)
    assert (rocket.fins.fin.thickness, rocket.fins.fin.profile) == (0.004, "airfoil")

    for key, value, message in (
        ("drag_model", "wind tunnel", "rocket.drag_model must be one of constant, geometry"),
        ("fin_profile", "diamond", "rocket.fin_profile must be one of"),
        ("fin_thickness", 0.0, "rocket.fin_thickness must be greater than 0"),
        ("surface_roughness_um", -1.0, "rocket.surface_roughness_um must be between"),
    ):
        raw = manager.to_dict()
        raw["rocket"][key] = value
        path = tmp_path / f"{key}.ensim"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ProjectFileError, match=message):
            ProjectManager().load(path)


def test_the_nozzle_flow_is_saved_and_checked(tmp_path):
    manager = ProjectManager()
    manager.new_project()
    assert manager.data.engine.nozzle_flow == "frozen"
    manager.data.engine.nozzle_flow = "shifting"
    path = manager.save(tmp_path / "eq")
    assert ProjectManager().load(path).engine.nozzle_flow == "shifting"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["engine"]["nozzle_flow"] = "kinetic"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(
        ProjectFileError, match="engine.nozzle_flow must be one of frozen, shifting"
    ):
        ProjectManager().load(path)


def test_boosters_are_saved_checked_and_built(tmp_path):
    from ensim.core.project_manager import BoosterData

    manager = ProjectManager()
    data = manager.new_project()
    # A single-stage project does not mention boosters at all
    assert "boosters" not in manager.to_dict()
    assert manager.build_boosters() == []
    data.boosters = [
        BoosterData(name="First", propellant_mass=8.0, burn_time=4.0, descent_drag_area=1.5),
        BoosterData(name="Second", fin_count=0, exit_diameter=0.05),
    ]
    path = manager.save(tmp_path / "staged.ensim")
    loaded = ProjectManager()
    assert loaded.load(path).boosters == data.boosters
    first, second = loaded.build_boosters()
    assert (first.name, second.name) == ("First", "Second")
    assert first.body.diameter == data.rocket.body_diameter
    assert first.engine.propellant_mass == pytest.approx(8.0)
    assert (first.burn_time, first.descent_drag_area) == (4.0, 1.5)
    # Zero stands for "until empty" and "estimate it"
    assert second.burn_time is None and second.descent_drag_area is None
    assert second.fins.count == 0
    assert second.exit_area == pytest.approx(3.141592653589793 * 0.025**2)

    for key, value, message in (
        ("thrust_vac", 0.0, r"boosters\[0\].thrust_vac must be greater than 0"),
        ("propellant_mass", -1.0, r"boosters\[0\].propellant_mass must be greater than 0"),
        ("fin_profile", "diamond", r"boosters\[0\].fin_profile must be one of"),
        ("tank_length", 5.0, r"boosters\[0\].tank_length must not exceed"),
        ("separation_delay", "soon", r"boosters\[0\].separation_delay must be a number"),
    ):
        raw = manager.to_dict()
        raw["boosters"][0][key] = value
        bad = tmp_path / f"{key}.ensim"
        bad.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ProjectFileError, match=message):
            ProjectManager().load(bad)
    raw = manager.to_dict()
    raw["boosters"] = {"name": "not a list"}
    bad = tmp_path / "shape.ensim"
    bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ProjectFileError, match="'boosters' must be a list"):
        ProjectManager().load(bad)


def test_the_two_stage_example_flies_through_the_project_path():
    from ensim.core.engine import EngineInputs, analyze_engine
    from ensim.core.flight_6dof import simulate_flight_6dof
    from ensim.core.project_manager import flight_arguments

    manager = ProjectManager()
    data = manager.load(EXAMPLES / "two_stage_sounding_rocket.ensim")
    engine = data.engine
    result = analyze_engine(
        EngineInputs(
            engine.fuel,
            engine.oxidizer,
            engine.of_ratio,
            engine.chamber_pressure_bar * 1e5,
            engine.expansion_ratio,
            throat_area=engine.throat_area_cm2 * 1e-4,
            eta_cstar=engine.eta_cstar,
            eta_cf=engine.eta_cf,
            nozzle_half_angle_deg=engine.alpha_deg,
        )
    )
    arguments = flight_arguments(data, manager.build_rocket(), result)
    assert [booster.name for booster in arguments["boosters"]] == ["Booster"]
    flight = simulate_flight_6dof(**arguments, max_time=600.0)
    assert flight.ground_impact and flight.spent_stages[0].ground_impact
    assert 8000.0 < flight.apogee_altitude < 13000.0
