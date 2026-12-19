"""Reports and machine-readable exports of the current workspace."""

from __future__ import annotations

import base64
import html
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from ensim import __version__

from .workspace import Workspace

# A report is a list of blocks, written out as Markdown, HTML or PDF:
#   ("title", text)            ("meta", text)        ("heading", text)
#   ("text", text)             ("list", [text, ...])
#   ("table", [header, ...], [[cell, ...], ...])
#   ("figure", key, caption)   shown where a picture with that key was rendered
Block = tuple
Figures = dict[str, bytes]


def _plain(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "value") and type(value).__module__.startswith("ensim"):
        return value.value
    return value


def collect(workspace: Workspace) -> dict:
    """Inputs and every result computed in this session, as plain data."""
    out: dict = {
        "ensim_version": __version__,
        "written": datetime.now().isoformat(timespec="seconds"),
        "project": workspace.project.to_dict(),
    }
    if workspace.result is not None:
        out["engine"] = workspace.result.to_dict()
        # False if the inputs were edited after the run that produced these results
        out["engine_matches_project"] = workspace.engine_is_current()
    flight = workspace.results.get("flight")
    if flight is not None:
        out["flight"] = {
            "apogee_m": flight.apogee_altitude,
            "apogee_time_s": flight.apogee_time,
            "burnout_time_s": flight.burnout_time,
            "max_velocity_m_s": flight.max_velocity,
            "max_mach": flight.max_mach,
            "max_acceleration_g": flight.max_acceleration,
            "max_dynamic_pressure_pa": flight.max_q,
            "flight_time_s": flight.flight_time,
            "landing_east_m": flight.landing_x,
            "landing_north_m": flight.landing_y,
        }
        if flight.spent_stages:
            out["flight"]["stage_events"] = [asdict(event) for event in flight.stage_events]
            out["flight"]["boosters"] = [
                {
                    "name": stage.name,
                    "separation_time_s": stage.separation_time,
                    "mass_kg": stage.mass,
                    "drag_area_m2": stage.drag_area,
                    "apogee_m": stage.apogee_altitude,
                    "landing_east_m": stage.landing_x,
                    "landing_north_m": stage.landing_y,
                    "impact_time_s": stage.impact_time,
                    "impact_speed_m_s": stage.impact_speed,
                }
                for stage in flight.spent_stages
            ]
    dispersion = workspace.results.get("dispersion")
    if dispersion is not None:
        out["dispersion"] = {
            "runs": dispersion.num_simulations,
            "landed": dispersion.n_landed,
            "cep_m": dispersion.cep_radius,
            "ellipse_semi_major_m": dispersion.ellipse_semi_major,
            "ellipse_semi_minor_m": dispersion.ellipse_semi_minor,
            "apogee_mean_m": dispersion.apogee_mean,
            "apogee_std_m": dispersion.apogee_std,
        }
    cooling = workspace.results.get("cooling")
    if cooling:
        out["cooling"] = [_plain(asdict(station)) for station in cooling]
    return _plain(out)


def write_json(workspace: Workspace, path: Path) -> None:
    path.write_text(json.dumps(collect(workspace), indent=2) + "\n", encoding="utf-8")


def _vehicle_blocks(workspace: Workspace) -> list[Block]:
    from ensim.core.aero import analyze_rocket, stack_stability_margin
    from ensim.core.drag import DragBuildup
    from ensim.core.rocket import check_stack, stack_stations

    try:
        rocket = workspace.rocket()
        aero = analyze_rocket(rocket)
    except ValueError:
        return []
    empty_margin = (aero.cp_total - rocket.get_cg_from_propellant(0.0)) / rocket.reference_diameter
    if rocket.drag_model == "geometry":
        buildup = DragBuildup.from_rocket(rocket)
        drag = (
            f"from geometry: {buildup.coefficient(0.3):.3f} at Mach 0.3, "
            f"{buildup.coefficient(2.0):.3f} at Mach 2 (sea level)"
        )
    else:
        drag = f"{rocket.axial_drag_coefficient:g}, constant"
    fin = rocket.fins.fin
    rows = [
        ["Length", f"{rocket.total_length:.3f} m"],
        ["Diameter", f"{rocket.reference_diameter * 1e3:.1f} mm"],
        [
            "Nose",
            ("LD-Haack" if rocket.nose.shape.value == "haack" else rocket.nose.shape.value)
            + f", {rocket.nose.length:.3f} m",
        ],
        [
            "Fins",
            f"{rocket.fins.count}, root {fin.root_chord:.3f} m, tip {fin.tip_chord:.3f} m, "
            f"span {fin.span:.3f} m, sweep {fin.sweep_angle:g} deg",
        ],
        ["Liftoff mass", f"{rocket.wet_mass:.3f} kg"],
        ["Propellant", f"{rocket.engine.propellant_mass:.3f} kg"],
        ["Empty mass", f"{rocket.dry_mass:.3f} kg"],
        ["Static margin, full", f"{aero.stability_margin:.2f} cal"],
        ["Static margin, empty", f"{empty_margin:.2f} cal"],
        ["Drag coefficient", drag],
    ]
    blocks: list[Block] = [
        ("heading", f"Vehicle: {rocket.name}"),
        ("table", ["Property", "Value"], rows),
    ]
    try:
        boosters = workspace.boosters()
        check_stack(rocket, boosters)
    except ValueError:
        boosters = []
    if boosters:
        liftoff = rocket.wet_mass + sum(booster.wet_mass for booster in boosters)
        blocks.append(
            (
                "text",
                f"The table above is the vehicle after the last separation. It lifts off on "
                f"{len(boosters)} booster{'s' if len(boosters) > 1 else ''} at "
                f"{liftoff:.3f} kg, {stack_stations(rocket, boosters)[0] + boosters[0].body.length:.3f} m "
                f"long, with a static margin of "
                f"{stack_stability_margin(rocket, boosters, full=True):.2f} cal at liftoff and "
                f"{stack_stability_margin(rocket, boosters, full=False):.2f} cal when the first "
                "booster is empty. Boosters in firing order:",
            )
        )
        stage_rows = []
        for booster in boosters:
            fins = (
                f"{booster.fins.count}, span {booster.fins.fin.span:.3f} m"
                if booster.fins.count > 0
                else "none"
            )
            area = booster.descent_drag_area
            stage_rows.append(
                [
                    booster.name,
                    f"{booster.body.length:.3f}",
                    f"{booster.dry_mass:.3f}",
                    f"{booster.engine.propellant_mass:.3f}",
                    f"{booster.thrust_vac:.0f}",
                    f"{booster.isp_vac:.1f}",
                    f"{booster.burn_duration:.2f}",
                    fins,
                    f"{booster.tumbling_drag_area if area is None else area:.3f}",
                ]
            )
        blocks.append(
            (
                "table",
                [
                    "Booster",
                    "Length, m",
                    "Empty, kg",
                    "Propellant, kg",
                    "Thrust vac, N",
                    "Isp vac, s",
                    "Burn, s",
                    "Fins",
                    "Descent Cd A, m²",
                ],
                stage_rows,
            )
        )
    return [
        *blocks,
        ("figure", "vehicle", "Vehicle with the centres of gravity and pressure."),
        ("figure", "drag", "Drag coefficient against Mach number at sea level."),
    ]


def _flight_blocks(workspace: Workspace, data: dict) -> list[Block]:
    from ensim.core.flight_export import flight_events

    flight = workspace.results.get("flight")
    if flight is None:
        return []
    f = data["flight"]
    environment = workspace.data.environment
    if environment.wind_profile:
        top = environment.wind_profile[-1]
        wind = (
            f"wind table with {len(environment.wind_profile)} levels up to {top[0]:.0f} m "
            f"({top[1]:g} m/s there)"
        )
    else:
        wind = (
            f"surface wind {environment.wind_speed:g} m/s from {environment.wind_direction:g} deg"
        )
    earth = "round, rotating Earth (WGS-84, J2)" if environment.use_wgs84 else "flat Earth"
    blocks: list[Block] = [
        ("heading", "Flight"),
        (
            "text",
            f"Rail at {environment.launch_angle:g} deg elevation and "
            f"{environment.launch_azimuth:g} deg azimuth, {environment.rail_length:g} m long; "
            f"{wind}; site at {environment.launch_altitude:g} m; {earth}.",
        ),
        (
            "text",
            f"Apogee {f['apogee_m']:.1f} m at {f['apogee_time_s']:.1f} s; burnout at "
            f"{f['burnout_time_s']:.2f} s; maximum speed {f['max_velocity_m_s']:.1f} m/s "
            f"(Mach {f['max_mach']:.2f}); maximum acceleration "
            f"{f['max_acceleration_g']:.2f} g; maximum q "
            f"{f['max_dynamic_pressure_pa'] / 1e3:.2f} kPa.",
        ),
    ]
    if f["landing_east_m"] is not None:
        blocks.append(
            (
                "text",
                f"Landed {f['landing_east_m']:.1f} m east and {f['landing_north_m']:.1f} m "
                f"north of the pad after {f['flight_time_s']:.1f} s.",
            )
        )
    rows = []
    for name, moment in flight_events(flight):
        index = min(int(np.searchsorted(flight.time, moment)), flight.time.size - 1)
        rows.append(
            [
                name,
                f"{moment:.2f}",
                f"{flight.position_z[index]:.1f}",
                f"{flight.velocity_magnitude[index]:.1f}",
            ]
        )
    blocks.append(("table", ["Event", "Time, s", "Height, m", "Speed, m/s"], rows))
    landed = [stage for stage in flight.spent_stages if stage.ground_impact]
    if flight.spent_stages:
        sentences = [
            f"{stage.name} came down {stage.landing_x:.1f} m east and {stage.landing_y:.1f} m "
            f"north of the pad at {stage.impact_time:.1f} s, at {stage.impact_speed:.1f} m/s"
            for stage in landed
        ]
        sentences += [
            f"{stage.name} was still falling at the time limit"
            for stage in flight.spent_stages
            if not stage.ground_impact
        ]
        blocks.append(
            (
                "text",
                "Dropped boosters fall as point masses with a fixed drag area: "
                + "; ".join(sentences)
                + ".",
            )
        )
    blocks += [
        ("figure", "trajectory", "Flight profile and ground track."),
        ("figure", "histories", "Time histories of the flight."),
    ]
    return blocks


def report_blocks(workspace: Workspace) -> list[Block]:
    """The report of the current session as a list of blocks; SI units throughout."""
    data = collect(workspace)
    r = workspace.result
    i = r.inputs
    blocks: list[Block] = [
        ("title", workspace.project.project_name),
        ("meta", f"EnSim {__version__}, {data['written'].replace('T', ' ')}"),
        ("heading", "Engine"),
    ]
    if not data.get("engine_matches_project", True):
        blocks.append(
            (
                "text",
                "The engine inputs in the project were edited after this run; "
                "the table shows the inputs the results belong to.",
            )
        )
    blocks.append(
        (
            "table",
            ["Input", "Value"],
            [
                ["Propellants", f"{i.fuel} / {i.oxidizer}"],
                ["O/F (mass)", f"{i.of_ratio:g}"],
                ["Chamber pressure", f"{i.chamber_pressure / 1e5:g} bar"],
                ["Area ratio", f"{i.expansion_ratio:g}"],
                ["Throat area", f"{i.throat_area * 1e4:g} cm²"],
                ["c* and Cf efficiency", f"{i.eta_cstar:g}, {i.eta_cf:g}"],
                ["Divergence half-angle", f"{i.nozzle_half_angle_deg:g} deg"],
                [
                    "Nozzle expansion",
                    "shifting equilibrium" if i.nozzle_flow == "shifting" else "frozen composition",
                ],
            ],
        )
    )
    sl = r.sea_level
    rows = []
    for label, getter, scale, unit in (
        ("Isp", lambda p: p.isp, 1.0, "s"),
        ("Thrust", lambda p: p.thrust, 1e-3, "kN"),
        ("Thrust coefficient", lambda p: p.c_f, 1.0, ""),
        ("Exit pressure", lambda p: p.exit_pressure, 1e-3, "kPa"),
    ):
        vacuum = f"{getter(r.vacuum) * scale:.4g} {unit}".strip()
        sea = f"{getter(sl) * scale:.4g} {unit}".strip() if sl else "n/a"
        rows.append([label, vacuum, sea])
    blocks += [
        ("table", ["Result", "Vacuum", "Sea level"], rows),
        (
            "text",
            f"Chamber temperature {r.chamber_temperature:.1f} K, frozen gamma {r.gamma:.4f}, "
            f"molar mass {r.molecular_weight:.3f} g/mol, c* {r.vacuum.c_star:.1f} m/s, "
            f"mass flow {r.vacuum.mass_flow_rate:.4g} kg/s.",
        ),
        ("text", "Chamber composition (mole fraction):"),
        (
            "list",
            [
                f"{name}: {fraction:.5f}"
                for name, fraction in r.composition.items()
                if fraction >= 1e-4
            ],
        ),
        ("figure", "nozzle", "Nozzle contour."),
        (
            "figure",
            "nozzle_flow",
            "Flow along the nozzle, in shifting equilibrium."
            if i.nozzle_flow == "shifting"
            else "Flow along the nozzle, frozen composition.",
        ),
        ("figure", "altitude", "Thrust and specific impulse against altitude."),
        ("figure", "cooling", "Regenerative cooling along the chamber."),
    ]
    blocks += _vehicle_blocks(workspace)
    blocks += _flight_blocks(workspace, data)
    if "dispersion" in data:
        d = data["dispersion"]
        blocks += [
            ("heading", "Dispersion"),
            (
                "text",
                f"{d['runs']} runs, {d['landed']} landed. CEP {d['cep_m']:.1f} m; 99.7 % ellipse "
                f"{d['ellipse_semi_major_m']:.1f} x {d['ellipse_semi_minor_m']:.1f} m; apogee "
                f"{d['apogee_mean_m']:.1f} ± {d['apogee_std_m']:.1f} m.",
            ),
            ("figure", "dispersion", "Landing scatter and apogee spread."),
        ]
    blocks += [
        ("heading", "Model"),
        (
            "text",
            "Chamber equilibrium by Gibbs energy minimisation with NASA Glenn data; propellants "
            "enter in their storage state. The nozzle expands the gas "
            + (
                "in shifting chemical equilibrium, the upper bound of performance. "
                if i.nozzle_flow == "shifting"
                else "with the chamber composition frozen and temperature-dependent heat "
                "capacity, the lower bound of performance. "
            )
            + "Flight uses a rigid-body 6-DOF model with "
            "Barrowman aerodynamics and the US Standard Atmosphere 1976. See the model "
            "limitations page of the documentation before using these numbers for design "
            "decisions.",
        ),
    ]
    return blocks


def write_report(workspace: Workspace, path: Path) -> None:
    """Markdown summary for a design review or a lab notebook; text and tables only."""
    lines: list[str] = []
    for block in report_blocks(workspace):
        kind = block[0]
        if kind == "title":
            lines += [f"# {block[1]}", ""]
        elif kind == "heading":
            lines += [f"## {block[1]}", ""]
        elif kind in ("meta", "text"):
            lines += [block[1], ""]
        elif kind == "list":
            lines += [f"- {item}" for item in block[1]] + [""]
        elif kind == "table":
            lines.append("| " + " | ".join(block[1]) + " |")
            lines.append("|" + "---|" * len(block[1]))
            lines += ["| " + " | ".join(row) + " |" for row in block[2]]
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


_PAGE_STYLE = """
:root { --paper: #f4f1ea; --sheet: #fbf9f4; --ink: #1f2124; --muted: #6b6e72;
  --line: #ddd8cc; --signal: #c4561f; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
  font: 15px/1.55 "IBM Plex Sans", "Segoe UI", system-ui, sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 56px 32px 72px; }
h1 { font-size: 30px; font-weight: 600; margin: 0 0 4px; letter-spacing: -0.01em; }
.meta { color: var(--muted); font: 12px "IBM Plex Mono", Consolas, monospace; margin: 0 0 8px; }
h2 { font-size: 12px; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--signal); margin: 44px 0 14px; padding-top: 14px; border-top: 1px solid var(--line); }
p { margin: 0 0 12px; max-width: 68ch; }
ul { margin: 0 0 14px; padding: 0; list-style: none; columns: 3 150px;
  font: 13px "IBM Plex Mono", Consolas, monospace; }
table { border-collapse: collapse; margin: 0 0 18px; min-width: 56%; }
th { text-align: left; font-size: 11px; font-weight: 600; letter-spacing: 0.06em;
  text-transform: uppercase; color: var(--muted); padding: 6px 28px 6px 0;
  border-bottom: 1px solid var(--ink); }
td { padding: 6px 28px 6px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
td + td { font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13px; }
figure { margin: 22px 0 26px; }
figure img { display: block; width: 100%; height: auto; border: 1px solid var(--line); }
figcaption { color: var(--muted); font-size: 12px; margin-top: 7px; }
@media print { body { background: #fff; } main { padding: 0; max-width: none; }
  h2, figure, table { break-inside: avoid; } }
"""


def write_html(workspace: Workspace, path: Path, figures: Figures | None = None) -> None:
    """One self-contained HTML page: text, tables and the figures as embedded SVG.

    Args:
        workspace: The session to report.
        path: File to write.
        figures: SVG bytes by figure key; figures without a picture are left out.
    """
    figures = figures or {}
    body: list[str] = []
    for block in report_blocks(workspace):
        kind = block[0]
        if kind == "title":
            body.append(f"<h1>{html.escape(block[1])}</h1>")
        elif kind == "meta":
            body.append(f'<p class="meta">{html.escape(block[1])}</p>')
        elif kind == "heading":
            body.append(f"<h2>{html.escape(block[1])}</h2>")
        elif kind == "text":
            body.append(f"<p>{html.escape(block[1])}</p>")
        elif kind == "list":
            items = "".join(f"<li>{html.escape(item)}</li>" for item in block[1])
            body.append(f"<ul>{items}</ul>")
        elif kind == "table":
            head = "".join(f"<th>{html.escape(cell)}</th>" for cell in block[1])
            rows = "".join(
                "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
                for row in block[2]
            )
            body.append(f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>")
        elif kind == "figure" and block[1] in figures:
            encoded = base64.b64encode(figures[block[1]]).decode("ascii")
            caption = html.escape(block[2])
            body.append(
                f'<figure><img alt="{caption}" src="data:image/svg+xml;base64,{encoded}">'
                f"<figcaption>{caption}</figcaption></figure>"
            )
    title = html.escape(workspace.project.project_name)
    path.write_text(
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>{_PAGE_STYLE}</style></head>\n"
        f"<body><main>\n{chr(10).join(body)}\n</main></body></html>\n",
        encoding="utf-8",
    )


def write_pdf(workspace: Workspace, path: Path, figures: Figures | None = None) -> None:
    """An A4 PDF of the report; ``figures`` holds PNG bytes by figure key."""
    from PyQt6.QtCore import QMarginsF, QSizeF, QUrl
    from PyQt6.QtGui import QImage, QPageLayout, QPageSize, QPdfWriter, QTextDocument

    from . import theme

    figures = figures or {}
    p = theme.PAPER
    document = QTextDocument()
    body: list[str] = []
    for block in report_blocks(workspace):
        kind = block[0]
        if kind == "title":
            body.append(
                f'<h1 style="font-size:20pt; font-weight:600;">{html.escape(block[1])}</h1>'
            )
        elif kind == "meta":
            body.append(
                f"<p style=\"color:{p.muted}; font-family:'{theme.MONO}'; font-size:8pt;\">"
                f"{html.escape(block[1])}</p>"
            )
        elif kind == "heading":
            body.append(
                f'<h2 style="color:{p.signal}; font-size:9pt; font-weight:600; '
                f'margin-top:18pt;">{html.escape(block[1].upper())}</h2>'
            )
        elif kind == "text":
            body.append(f"<p>{html.escape(block[1])}</p>")
        elif kind == "list":
            body.append(
                f"<p style=\"font-family:'{theme.MONO}'; font-size:9pt;\">"
                + "<br>".join(html.escape(item) for item in block[1])
                + "</p>"
            )
        elif kind == "table":
            head = "".join(
                f'<th align="left" style="color:{p.muted}; font-size:8pt; '
                f'border-bottom:1px solid {p.text};">{html.escape(cell.upper())}</th>'
                for cell in block[1]
            )
            rows = "".join(
                "<tr>"
                + "".join(
                    f'<td style="border-bottom:1px solid {p.line};">{html.escape(cell)}</td>'
                    for cell in row
                )
                + "</tr>"
                for row in block[2]
            )
            body.append(
                f'<table cellspacing="0" cellpadding="5" width="80%"><tr>{head}</tr>{rows}</table>'
            )
        elif kind == "figure" and block[1] in figures:
            image = QImage.fromData(figures[block[1]], "PNG")
            document.addResource(
                QTextDocument.ResourceType.ImageResource, QUrl(f"figure://{block[1]}"), image
            )
            body.append(
                f'<p><img src="figure://{block[1]}" width="640"><br>'
                f'<span style="color:{p.muted}; font-size:8pt;">{html.escape(block[2])}</span></p>'
            )
    writer = QPdfWriter(str(path))
    writer.setTitle(workspace.project.project_name)
    writer.setCreator(f"EnSim {__version__}")
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(18, 18, 18, 18), QPageLayout.Unit.Millimeter)
    writer.setResolution(96)
    document.setDefaultStyleSheet(
        f"body {{ font-family: '{theme.SANS}'; font-size: 10pt; color: {p.text}; }}"
    )
    document.setHtml(f"<body>{''.join(body)}</body>")
    area = writer.pageLayout().paintRectPixels(writer.resolution())
    document.setPageSize(QSizeF(area.width(), area.height()))
    document.print(writer)
