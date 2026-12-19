"""Flight histories as a CSV table and the ground track as a KML file."""

from __future__ import annotations

import csv
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from ensim.core.flight_6dof import FlightResult6DOF
from ensim.core.geodesy import ecef_to_geodetic, enu_to_ecef, geodetic_to_ecef

# Column title and the result attribute it comes from, in file order. All SI,
# angles in degrees, positions in the east-north-up frame of the launch site.
CSV_COLUMNS: tuple[tuple[str, str], ...] = (
    ("time_s", "time"),
    ("east_m", "position_x"),
    ("north_m", "position_y"),
    ("height_m", "position_z"),
    ("velocity_east_m_s", "velocity_x"),
    ("velocity_north_m_s", "velocity_y"),
    ("velocity_up_m_s", "velocity_z"),
    ("speed_m_s", "velocity_magnitude"),
    ("mach", "mach"),
    ("dynamic_pressure_pa", "dynamic_pressure"),
    ("thrust_n", "thrust"),
    ("drag_n", "drag"),
    ("weight_n", "gravity_force"),
    ("mass_kg", "mass"),
    ("propellant_kg", "propellant_mass"),
    ("angle_of_attack_deg", "angle_of_attack"),
    ("sideslip_deg", "sideslip_angle"),
    ("roll_deg", "roll"),
    ("pitch_deg", "pitch"),
    ("yaw_deg", "yaw"),
    ("roll_rate_rad_s", "omega_x"),
    ("pitch_rate_rad_s", "omega_y"),
    ("yaw_rate_rad_s", "omega_z"),
    ("stability_margin_cal", "stability_margin"),
)

_MAX_TRACK_POINTS = 2000


def flight_events(result: FlightResult6DOF) -> list[tuple[str, float]]:
    """Named events of a flight with their times, in order.

    A staged flight adds the burnout, separation and ignition of each stage;
    its last burnout is then named after the main engine.
    """
    burnout = "Main engine burnout" if result.stage_events else "Burnout"
    events = [("Liftoff", result.liftoff_time), (burnout, result.burnout_time)]
    events += [(event.name, event.time) for event in result.stage_events]
    if result.apogee_reached:
        events.append(("Apogee", result.apogee_time))
    if result.drogue_deploy_time is not None:
        events.append(("Drogue", result.drogue_deploy_time))
    if result.parachute_deploy_time is not None:
        events.append(("Main parachute", result.parachute_deploy_time))
    if result.ground_impact:
        events.append(("Landing", result.flight_time))
    return sorted(events, key=lambda event: event[1])


def write_flight_csv(result: FlightResult6DOF, path: Path | str) -> Path:
    """Write the time histories of a flight, one row per output sample.

    The file starts with comment lines (``#``) that give the summary values
    and the event times, then a title row and the data. Units are in the
    column titles.
    """
    target = Path(path)
    summary = [
        f"apogee_m = {result.apogee_altitude:.3f}",
        f"apogee_time_s = {result.apogee_time:.3f}",
        f"max_speed_m_s = {result.max_velocity:.3f}",
        f"max_mach = {result.max_mach:.4f}",
        f"max_acceleration_g = {result.max_acceleration:.3f}",
        f"max_dynamic_pressure_pa = {result.max_q:.1f}",
        f"flight_time_s = {result.flight_time:.3f}",
        f"frame = {result.reference_frame}",
    ]
    summary += [
        f"{name.lower().replace(' ', '_')}_time_s = {time:.3f}"
        for name, time in flight_events(result)
    ]
    for stage in result.spent_stages:
        if stage.ground_impact:
            label = stage.name.lower().replace(" ", "_")
            summary.append(
                f"{label}_landing = {stage.landing_x:.1f} m east, {stage.landing_y:.1f} m north "
                f"at {stage.impact_time:.3f} s"
            )
    columns = [np.asarray(getattr(result, attribute)) for _, attribute in CSV_COLUMNS]
    titles = [title for title, _ in CSV_COLUMNS]
    if result.reference_frame != "local_enu":
        titles += ["latitude_deg", "longitude_deg", "altitude_ellipsoid_m"]
        columns += [
            result.geodetic_latitude,
            result.geodetic_longitude,
            result.geodetic_altitude,
        ]
    with target.open("w", newline="", encoding="utf-8") as handle:
        handle.write("# EnSim flight\n")
        for line in summary:
            handle.write(f"# {line}\n")
        writer = csv.writer(handle)
        writer.writerow(titles)
        for row in zip(*columns, strict=True):
            writer.writerow([f"{value:.9g}" for value in row])
    return target


def flight_track(
    result: FlightResult6DOF,
    latitude_deg: float = 0.0,
    longitude_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latitude and longitude (deg) and height above the pad (m) along a flight.

    A flight on the round Earth carries its own coordinates. A flat-Earth
    flight is laid onto the ellipsoid at the given site: its east-north-up
    positions are taken in the tangent plane there, which is exact at the pad
    and off by the drop of the horizon, about 0.8 m at 3 km and 8 m at 10 km.
    """
    if result.reference_frame != "local_enu":
        height = result.geodetic_altitude - result.launch_altitude_m
        return result.geodetic_latitude.copy(), result.geodetic_longitude.copy(), height
    lat, lon = _on_the_ellipsoid(result.position_x, result.position_y, latitude_deg, longitude_deg)
    return lat, lon, result.position_z.copy()


def _on_the_ellipsoid(
    east: np.ndarray, north: np.ndarray, latitude_deg: float, longitude_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude (deg) of points in the tangent plane of a site."""
    if not -90.0 <= latitude_deg <= 90.0 or not -180.0 <= longitude_deg <= 180.0:
        raise ValueError("The site latitude or longitude is out of range")
    latitude = np.radians(latitude_deg)
    longitude = np.radians(longitude_deg)
    origin = geodetic_to_ecef(latitude, longitude, 0.0)
    lat = np.empty(east.size)
    lon = np.empty(east.size)
    for index in range(east.size):
        # Horizontal position only: the height is the flight's own
        offset = np.array([east[index], north[index], 0.0])
        lat[index], lon[index], _ = ecef_to_geodetic(
            origin + enu_to_ecef(offset, latitude, longitude)
        )
    return np.degrees(lat), np.degrees(lon)


def _placemark(name: str, text: str, lon: float, lat: float, height: float) -> str:
    return (
        f"<Placemark><name>{escape(name)}</name><description>{escape(text)}</description>"
        "<Point><altitudeMode>relativeToGround</altitudeMode>"
        f"<coordinates>{lon:.7f},{lat:.7f},{max(height, 0.0):.1f}</coordinates></Point></Placemark>"
    )


def _line(name: str, style: str, lon: np.ndarray, lat: np.ndarray, height: np.ndarray) -> str:
    coordinates = " ".join(
        f"{x:.7f},{y:.7f},{max(z, 0.0):.1f}" for x, y, z in zip(lon, lat, height, strict=True)
    )
    return (
        f"<Placemark><name>{escape(name)}</name><styleUrl>#{style}</styleUrl>"
        "<LineString><altitudeMode>relativeToGround</altitudeMode>"
        f"<coordinates>{coordinates}</coordinates></LineString></Placemark>"
    )


def write_flight_kml(
    result: FlightResult6DOF,
    path: Path | str,
    name: str = "EnSim flight",
    latitude_deg: float = 0.0,
    longitude_deg: float = 0.0,
) -> Path:
    """Write the trajectory as KML for Google Earth and other map viewers.

    The track is split into powered ascent, coast and descent, with a marker
    at each event. Heights are above the ground under the pad
    (``relativeToGround``). ``latitude_deg`` and ``longitude_deg`` place a
    flat-Earth flight; a round-Earth flight uses its own site. A staged flight
    also carries the fall of each dropped booster, and its powered ascent
    runs to the last burnout, coasts between the stages included.
    """
    target = Path(path)
    lat, lon, height = flight_track(result, latitude_deg, longitude_deg)
    time = result.time
    if time.size < 2:
        raise ValueError("The flight has no trajectory to export")

    def at(moment: float) -> int:
        return int(np.clip(np.searchsorted(time, moment), 0, time.size - 1))

    burnout = at(result.burnout_time)
    apogee = at(result.apogee_time) if result.apogee_reached else time.size - 1
    segments = [
        ("Powered ascent", "powered", 0, burnout),
        ("Coast", "coast", burnout, apogee),
        ("Descent", "descent", apogee, time.size - 1),
    ]
    body = []
    for label, style, first, last in segments:
        if last <= first:
            continue
        step = max(1, -(-(last - first) // _MAX_TRACK_POINTS))
        pick = np.unique(np.append(np.arange(first, last + 1, step), last))
        body.append(_line(label, style, lon[pick], lat[pick], height[pick]))
    for label, moment in flight_events(result):
        index = at(moment)
        text = (
            f"t = {time[index]:.1f} s, height {result.position_z[index]:.0f} m, "
            f"speed {result.velocity_magnitude[index]:.1f} m/s"
        )
        body.append(_placemark(label, text, lon[index], lat[index], height[index]))

    if result.reference_frame != "local_enu":
        latitude_deg = result.launch_latitude_deg or 0.0
        longitude_deg = result.launch_longitude_deg or 0.0
    for stage in result.spent_stages:
        if stage.time.size < 2:
            continue
        step = max(1, -(-stage.time.size // _MAX_TRACK_POINTS))
        pick = np.unique(np.append(np.arange(0, stage.time.size, step), stage.time.size - 1))
        s_lat, s_lon = _on_the_ellipsoid(
            stage.position_x[pick], stage.position_y[pick], latitude_deg, longitude_deg
        )
        body.append(_line(f"{stage.name}, dropped", "spent", s_lon, s_lat, stage.position_z[pick]))
        if stage.ground_impact:
            text = f"t = {stage.impact_time:.1f} s, speed {stage.impact_speed:.1f} m/s"
            body.append(_placemark(f"{stage.name} landing", text, s_lon[-1], s_lat[-1], 0.0))

    styles = "".join(
        f'<Style id="{style}"><LineStyle><color>{colour}</color><width>3</width></LineStyle></Style>'
        for style, colour in (
            # KML colours are alpha, blue, green, red
            ("powered", "ff3b74e8"),
            ("coast", "ffc9b38f"),
            ("descent", "ffb5c3c9"),
            ("spent", "ff8a8f93"),
        )
    )
    target.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<name>{escape(name)}</name>{styles}{''.join(body)}"
        "</Document></kml>\n",
        encoding="utf-8",
    )
    return target
