"""Flight histories as CSV and the track as KML."""

import csv
import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest

from ensim.core.flight_6dof import simulate_flight_6dof
from ensim.core.flight_export import (
    CSV_COLUMNS,
    flight_events,
    flight_track,
    write_flight_csv,
    write_flight_kml,
)
from ensim.core.rocket import create_default_rocket

KML = "{http://www.opengis.net/kml/2.2}"


def _fly(**options):
    return simulate_flight_6dof(
        create_default_rocket(),
        thrust_vac=1500.0,
        isp_vac=230.0,
        burn_time=4.0,
        launch_angle_deg=85.0,
        launch_azimuth_deg=90.0,
        max_time=900.0,
        chute_diameter=1.5,
        drogue_diameter=0.4,
        deploy_at_apogee=False,
        main_deploy_altitude_m=300.0,
        output_dt=0.05,
        **options,
    )


@pytest.fixture(scope="module")
def flat():
    return _fly()


@pytest.fixture(scope="module")
def round_earth():
    return _fly(
        use_wgs84=True,
        launch_latitude_deg=39.0,
        launch_longitude_deg=33.0,
        launch_altitude_m=900.0,
    )


def test_events_are_in_order_and_complete(flat):
    names = [name for name, _ in flight_events(flat)]
    assert names == ["Liftoff", "Burnout", "Apogee", "Drogue", "Main parachute", "Landing"]
    times = [time for _, time in flight_events(flat)]
    assert times == sorted(times)


def test_csv_holds_every_sample_and_reads_back(flat, tmp_path):
    path = write_flight_csv(flat, tmp_path / "flight.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    comments = [line for line in lines if line.startswith("#")]
    assert f"# apogee_m = {flat.apogee_altitude:.3f}" in comments
    assert any(line.startswith("# landing_time_s = ") for line in comments)
    rows = list(csv.reader(line for line in lines if not line.startswith("#")))
    assert rows[0] == [title for title, _ in CSV_COLUMNS]
    data = np.array(rows[1:], dtype=float)
    assert data.shape == (flat.time.size, len(CSV_COLUMNS))
    for column, (_, attribute) in enumerate(CSV_COLUMNS):
        assert data[:, column] == pytest.approx(getattr(flat, attribute), rel=1e-8, abs=1e-12)


def test_round_earth_csv_adds_the_geodetic_columns(round_earth, tmp_path):
    path = write_flight_csv(round_earth, tmp_path / "flight.csv")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line[0] != "#"]
    titles = lines[0].split(",")
    assert titles[-3:] == ["latitude_deg", "longitude_deg", "altitude_ellipsoid_m"]
    first = [float(value) for value in lines[1].split(",")]
    assert first[-3:] == pytest.approx([39.0, 33.0, 900.0], abs=1e-6)


def test_a_flat_flight_is_laid_on_the_map_at_the_site(flat, round_earth):
    lat, lon, height = flight_track(flat, 39.0, 33.0)
    assert (lat[0], lon[0], height[0]) == pytest.approx((39.0, 33.0, 0.0), abs=1e-9)
    # Launched to the east: the longitude grows by the distance over the parallel's radius
    east = flat.position_x[-1]
    parallel = (
        6378137.0
        * np.cos(np.radians(39.0))
        / np.sqrt(1.0 - 0.00669437999014 * np.sin(np.radians(39.0)) ** 2)
    )
    assert lon[-1] - 33.0 == pytest.approx(np.degrees(east / parallel), rel=1e-4)
    assert height == pytest.approx(flat.position_z)
    # The round-Earth flight carries its own coordinates and lands nearby
    lat_r, lon_r, height_r = flight_track(round_earth)
    assert (lat_r[0], lon_r[0]) == pytest.approx((39.0, 33.0), abs=1e-9)
    assert height_r[0] == pytest.approx(0.0, abs=1e-3)
    assert abs(lon_r[-1] - lon[-1]) < 0.01
    with pytest.raises(ValueError, match="latitude"):
        flight_track(flat, 95.0, 0.0)


def test_kml_is_valid_and_marks_the_events(flat, tmp_path):
    path = write_flight_kml(flat, tmp_path / "flight.kml", "Test & <flight>", 39.0, 33.0)
    document = ElementTree.parse(path).getroot().find(f"{KML}Document")
    assert document.find(f"{KML}name").text == "Test & <flight>"
    names = [mark.find(f"{KML}name").text for mark in document.findall(f"{KML}Placemark")]
    assert names[:3] == ["Powered ascent", "Coast", "Descent"]
    assert names[3:] == [name for name, _ in flight_events(flat)]
    lines = document.findall(f"{KML}Placemark/{KML}LineString/{KML}coordinates")
    points = [
        [tuple(float(v) for v in point.split(",")) for point in line.text.split()] for line in lines
    ]
    # Segments join end to start, begin on the pad and end on the ground
    assert points[0][0] == pytest.approx((33.0, 39.0, 0.0))
    assert points[0][-1] == points[1][0] and points[1][-1] == points[2][0]
    assert points[2][-1][2] == pytest.approx(0.0, abs=1.0)
    assert max(point[2] for point in points[1]) == pytest.approx(flat.apogee_altitude, abs=1.0)
    assert all(len(line) <= 2002 for line in points)


def test_a_staged_flight_exports_its_events_and_boosters(tmp_path):
    from ensim.core.rocket import BodyTube, Booster, EngineMount, Fin, FinSet

    booster = Booster(
        name="Lower stage",
        body=BodyTube(length=1.0, diameter=0.12, mass=1.6),
        fins=FinSet(
            fin=Fin(root_chord=0.30, tip_chord=0.12, span=0.20, sweep_angle=35.0), count=4, mass=0.8
        ),
        engine=EngineMount(engine_mass_dry=2.4, fuel_mass=4.0, oxidizer_mass=0.0, tank_length=0.6),
        thrust_vac=1500.0,
        isp_vac=240.0,
        separation_delay=0.5,
        ignition_delay=1.0,
    )
    flight = _fly(boosters=[booster], wind_speed=5.0, wind_direction_deg=270.0)
    names = [name for name, _ in flight_events(flight)]
    assert names[:5] == [
        "Liftoff",
        "Lower stage burnout",
        "Lower stage separation",
        "Main engine ignition",
        "Main engine burnout",
    ]
    assert "Burnout" not in names
    table = write_flight_csv(flight, tmp_path / "staged.csv").read_text(encoding="utf-8")
    assert "# lower_stage_separation_time_s = " in table
    assert "# lower_stage_landing = " in table

    path = write_flight_kml(flight, tmp_path / "staged.kml", "Staged", 39.0, 33.0)
    document = ElementTree.parse(path).getroot().find(f"{KML}Document")
    marks = {mark.find(f"{KML}name").text: mark for mark in document.findall(f"{KML}Placemark")}
    assert "Lower stage separation" in marks and "Lower stage landing" in marks
    line = marks["Lower stage, dropped"].find(f"{KML}LineString/{KML}coordinates").text.split()
    first = [float(value) for value in line[0].split(",")]
    last = [float(value) for value in line[-1].split(",")]
    spent = flight.spent_stages[0]
    assert first[2] == pytest.approx(spent.position_z[0], abs=0.1)
    assert last[2] == 0.0
    # East of the pad is a larger longitude; the wind from the west carries it there
    landing = marks["Lower stage landing"].find(f"{KML}Point/{KML}coordinates").text.split(",")
    assert spent.landing_x > 0.0 and float(landing[0]) > 33.0
    assert float(landing[0]) == pytest.approx(last[0])
