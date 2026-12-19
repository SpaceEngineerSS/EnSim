import json
from pathlib import Path

import pytest

from ensim.cli import main

EXAMPLES = Path(__file__).resolve().parents[2] / "src" / "ensim" / "examples"


def test_check_passes(capsys):
    assert main(["check"]) == 0
    assert "OK" in capsys.readouterr().out


def test_engine_text_and_json(capsys):
    args = ["engine", "--fuel", "LCH4", "--of", "3.4", "--pc", "100", "--eps", "35"]
    assert main(args) == 0
    assert "Isp vacuum" in capsys.readouterr().out
    assert main([*args, "--throat-area", "50", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["vacuum"]["thrust"] > 0.0
    assert data["chamber"]["temperature"] > 3000.0


def test_engine_command_offers_shifting_equilibrium(capsys):
    args = ["engine", "--fuel", "LH2", "--of", "6", "--pc", "70", "--eps", "40", "--json"]
    assert main(args) == 0
    frozen = json.loads(capsys.readouterr().out)
    assert main([*args, "--nozzle", "shifting"]) == 0
    shifting = json.loads(capsys.readouterr().out)
    assert shifting["inputs"]["nozzle_flow"] == "shifting"
    assert shifting["vacuum"]["isp"] > 1.03 * frozen["vacuum"]["isp"]
    assert frozen["exit_composition"] == frozen["chamber"]["composition"]
    assert shifting["exit_composition"]["H2O"] > shifting["chamber"]["composition"]["H2O"]
    assert main([*args[:-1], "--nozzle", "shifting"]) == 0
    assert "Nozzle, shifting equilibrium" in capsys.readouterr().out


def test_run_project_with_flight_writes_json(tmp_path):
    target = tmp_path / "out.json"
    assert (
        main(
            [
                "run",
                str(EXAMPLES / "kerolox_sounding_rocket.ensim"),
                "--flight",
                "--json",
                str(target),
            ]
        )
        == 0
    )
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["flight"]["landed"] is True
    assert 3000.0 < data["flight"]["apogee_m"] < 12000.0
    assert data["flight"]["max_acceleration_g"] < 10.0


def test_run_writes_the_trajectory_as_csv_or_kml(tmp_path, capsys):
    project = str(EXAMPLES / "kerolox_sounding_rocket.ensim")
    table = tmp_path / "flight.csv"
    track = tmp_path / "flight.kml"
    assert main(["run", project, "--flight", "--trajectory", str(table)]) == 0
    assert main(["run", project, "--flight", "--trajectory", str(track)]) == 0
    capsys.readouterr()
    lines = table.read_text(encoding="utf-8").splitlines()
    titles = next(line for line in lines if not line.startswith("#")).split(",")
    assert titles[:4] == ["time_s", "east_m", "north_m", "height_m"]
    assert any(line.startswith("# apogee_m = ") for line in lines)
    assert track.read_text(encoding="utf-8").startswith("<?xml")


@pytest.mark.parametrize(
    "argv",
    [
        ["engine", "--fuel", "Xx", "--of", "2", "--pc", "10", "--eps", "5"],
        ["engine", "--fuel", "LH2", "--of", "-1", "--pc", "10", "--eps", "5"],
        ["run", "does-not-exist.ensim"],
    ],
)
def test_errors_exit_with_status_one(argv, capsys):
    assert main(argv) == 1
    assert capsys.readouterr().err.startswith("ensim ")


def test_package_version_matches_pyproject():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+

    from ensim import __version__

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with pyproject.open("rb") as handle:
        assert tomllib.load(handle)["project"]["version"] == __version__


def test_run_reports_the_stages_of_a_staged_project(tmp_path, capsys):
    project = str(EXAMPLES / "two_stage_sounding_rocket.ensim")
    target = tmp_path / "out.json"
    track = tmp_path / "flight.kml"
    assert main(["run", project, "--flight", "--trajectory", str(track)]) == 0
    text = capsys.readouterr().out
    assert "2 stages" in text
    for label in ("booster burnout", "booster separation", "main engine ignition"):
        assert label in text
    assert "booster landing" in text and "main engine burnout" in text
    assert "Booster, dropped" in track.read_text(encoding="utf-8")
    assert main(["run", project, "--flight", "--json", str(target)]) == 0
    flight = json.loads(target.read_text(encoding="utf-8"))["flight"]
    assert [event["name"] for event in flight["stage_events"]] == [
        "Booster burnout",
        "Booster separation",
        "Main engine ignition",
    ]
    (booster,) = flight["boosters"]
    assert booster["landed"] is True and booster["impact_speed_m_s"] > 5.0
    assert flight["landed"] is True and flight["apogee_m"] > 8000.0
