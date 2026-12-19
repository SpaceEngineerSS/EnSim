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

from .i18n import core_text, language, tr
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
        drag = tr(
            "from geometry: {low:.3f} at Mach 0.3, {high:.3f} at Mach 2 (sea level)",
            low=buildup.coefficient(0.3),
            high=buildup.coefficient(2.0),
        )
    else:
        drag = tr("{cd:g}, constant", cd=rocket.axial_drag_coefficient)
    fin = rocket.fins.fin
    rows = [
        [tr("Length"), f"{rocket.total_length:.3f} m"],
        [tr("Diameter"), f"{rocket.reference_diameter * 1e3:.1f} mm"],
        [
            tr("Nose"),
            ("LD-Haack" if rocket.nose.shape.value == "haack" else rocket.nose.shape.value)
            + f", {rocket.nose.length:.3f} m",
        ],
        [
            tr("Fins"),
            tr(
                "{count}, root {root:.3f} m, tip {tip:.3f} m, span {span:.3f} m, sweep {sweep:g} deg",
                count=rocket.fins.count,
                root=fin.root_chord,
                tip=fin.tip_chord,
                span=fin.span,
                sweep=fin.sweep_angle,
            ),
        ],
        [tr("Liftoff mass"), f"{rocket.wet_mass:.3f} kg"],
        [tr("Propellant"), f"{rocket.engine.propellant_mass:.3f} kg"],
        [tr("Empty mass"), f"{rocket.dry_mass:.3f} kg"],
        [tr("Static margin, full"), f"{aero.stability_margin:.2f} cal"],
        [tr("Static margin, empty"), f"{empty_margin:.2f} cal"],
        [tr("Drag coefficient"), drag],
    ]
    blocks: list[Block] = [
        ("heading", tr("Vehicle: {name}", name=rocket.name)),
        ("table", [tr("Property"), tr("Value")], rows),
    ]
    try:
        boosters = workspace.boosters()
        check_stack(rocket, boosters)
    except ValueError:
        boosters = []
    if boosters:
        liftoff = rocket.wet_mass + sum(booster.wet_mass for booster in boosters)
        values = {
            "count": len(boosters),
            "mass": liftoff,
            "length": stack_stations(rocket, boosters)[0] + boosters[0].body.length,
            "full": stack_stability_margin(rocket, boosters, full=True),
            "empty": stack_stability_margin(rocket, boosters, full=False),
        }
        if len(boosters) > 1:
            summary = tr(
                "The table above is the vehicle after the last separation. It lifts off on "
                "{count} boosters at {mass:.3f} kg, {length:.3f} m long, with a static margin of "
                "{full:.2f} cal at liftoff and {empty:.2f} cal when the first booster is empty. "
                "Boosters in firing order:",
                **values,
            )
        else:
            summary = tr(
                "The table above is the vehicle after the last separation. It lifts off on "
                "{count} booster at {mass:.3f} kg, {length:.3f} m long, with a static margin of "
                "{full:.2f} cal at liftoff and {empty:.2f} cal when the first booster is empty. "
                "Boosters in firing order:",
                **values,
            )
        blocks.append(("text", summary))
        stage_rows = []
        for booster in boosters:
            fins = (
                tr(
                    "{count}, span {span:.3f} m",
                    count=booster.fins.count,
                    span=booster.fins.fin.span,
                )
                if booster.fins.count > 0
                else tr("none")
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
                    tr("Booster"),
                    tr("Length, m"),
                    tr("Empty, kg"),
                    tr("Propellant, kg"),
                    tr("Thrust vac, N"),
                    tr("Isp vac, s"),
                    tr("Burn, s"),
                    tr("Fins"),
                    tr("Descent Cd A, m²"),
                ],
                stage_rows,
            )
        )
    return [
        *blocks,
        ("figure", "vehicle", tr("Vehicle with the centres of gravity and pressure.")),
        ("figure", "drag", tr("Drag coefficient against Mach number at sea level.")),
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
        wind = tr(
            "wind table with {levels} levels up to {height:.0f} m ({speed:g} m/s there)",
            levels=len(environment.wind_profile),
            height=top[0],
            speed=top[1],
        )
    else:
        wind = tr(
            "surface wind {speed:g} m/s from {direction:g} deg",
            speed=environment.wind_speed,
            direction=environment.wind_direction,
        )
    earth = tr("round, rotating Earth (WGS-84, J2)") if environment.use_wgs84 else tr("flat Earth")
    blocks: list[Block] = [
        ("heading", tr("Flight")),
        (
            "text",
            tr(
                "Rail at {elevation:g} deg elevation and {azimuth:g} deg azimuth, "
                "{rail:g} m long; {wind}; site at {site:g} m; {earth}.",
                elevation=environment.launch_angle,
                azimuth=environment.launch_azimuth,
                rail=environment.rail_length,
                wind=wind,
                site=environment.launch_altitude,
                earth=earth,
            ),
        ),
        (
            "text",
            tr(
                "Apogee {apogee:.1f} m at {apogee_time:.1f} s; burnout at {burnout:.2f} s; "
                "maximum speed {speed:.1f} m/s (Mach {mach:.2f}); maximum acceleration "
                "{acceleration:.2f} g; maximum q {q:.2f} kPa.",
                apogee=f["apogee_m"],
                apogee_time=f["apogee_time_s"],
                burnout=f["burnout_time_s"],
                speed=f["max_velocity_m_s"],
                mach=f["max_mach"],
                acceleration=f["max_acceleration_g"],
                q=f["max_dynamic_pressure_pa"] / 1e3,
            ),
        ),
    ]
    if f["landing_east_m"] is not None:
        blocks.append(
            (
                "text",
                tr(
                    "Landed {east:.1f} m east and {north:.1f} m north of the pad after {time:.1f} s.",
                    east=f["landing_east_m"],
                    north=f["landing_north_m"],
                    time=f["flight_time_s"],
                ),
            )
        )
    rows = []
    for name, moment in flight_events(flight):
        index = min(int(np.searchsorted(flight.time, moment)), flight.time.size - 1)
        rows.append(
            [
                core_text(name),
                f"{moment:.2f}",
                f"{flight.position_z[index]:.1f}",
                f"{flight.velocity_magnitude[index]:.1f}",
            ]
        )
    blocks.append(("table", [tr("Event"), tr("Time, s"), tr("Height, m"), tr("Speed, m/s")], rows))
    landed = [stage for stage in flight.spent_stages if stage.ground_impact]
    if flight.spent_stages:
        sentences = [
            tr(
                "{name} came down {east:.1f} m east and {north:.1f} m north of the pad "
                "at {time:.1f} s, at {speed:.1f} m/s",
                name=stage.name,
                east=stage.landing_x,
                north=stage.landing_y,
                time=stage.impact_time,
                speed=stage.impact_speed,
            )
            for stage in landed
        ]
        sentences += [
            tr("{name} was still falling at the time limit", name=stage.name)
            for stage in flight.spent_stages
            if not stage.ground_impact
        ]
        blocks.append(
            (
                "text",
                tr(
                    "Dropped boosters fall as point masses with a fixed drag area: {stages}.",
                    stages="; ".join(sentences),
                ),
            )
        )
    blocks += [
        ("figure", "trajectory", tr("Flight profile and ground track.")),
        ("figure", "histories", tr("Time histories of the flight.")),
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
        ("heading", tr("Engine")),
    ]
    if not data.get("engine_matches_project", True):
        blocks.append(
            (
                "text",
                tr(
                    "The engine inputs in the project were edited after this run; "
                    "the table shows the inputs the results belong to."
                ),
            )
        )
    blocks.append(
        (
            "table",
            [tr("Input"), tr("Value")],
            [
                [tr("Propellants"), f"{i.fuel} / {i.oxidizer}"],
                [tr("O/F (mass)"), f"{i.of_ratio:g}"],
                [tr("Chamber pressure"), f"{i.chamber_pressure / 1e5:g} bar"],
                [tr("Area ratio"), f"{i.expansion_ratio:g}"],
                [tr("Throat area"), f"{i.throat_area * 1e4:g} cm²"],
                [tr("c* and Cf efficiency"), f"{i.eta_cstar:g}, {i.eta_cf:g}"],
                [tr("Divergence half-angle"), f"{i.nozzle_half_angle_deg:g} deg"],
                [
                    tr("Nozzle expansion"),
                    tr("shifting equilibrium")
                    if i.nozzle_flow == "shifting"
                    else tr("frozen composition"),
                ],
            ],
        )
    )
    sl = r.sea_level
    rows = []
    for label, getter, scale, unit in (
        ("Isp", lambda p: p.isp, 1.0, "s"),
        (tr("Thrust"), lambda p: p.thrust, 1e-3, "kN"),
        (tr("Thrust coefficient"), lambda p: p.c_f, 1.0, ""),
        (tr("Exit pressure"), lambda p: p.exit_pressure, 1e-3, "kPa"),
    ):
        vacuum = f"{getter(r.vacuum) * scale:.4g} {unit}".strip()
        sea = f"{getter(sl) * scale:.4g} {unit}".strip() if sl else tr("n/a")
        rows.append([label, vacuum, sea])
    blocks += [
        ("table", [tr("Result"), tr("Vacuum"), tr("Sea level")], rows),
        (
            "text",
            tr(
                "Chamber temperature {temperature:.1f} K, frozen gamma {gamma:.4f}, "
                "molar mass {molar_mass:.3f} g/mol, c* {c_star:.1f} m/s, "
                "mass flow {mass_flow:.4g} kg/s.",
                temperature=r.chamber_temperature,
                gamma=r.gamma,
                molar_mass=r.molecular_weight,
                c_star=r.vacuum.c_star,
                mass_flow=r.vacuum.mass_flow_rate,
            ),
        ),
        ("text", tr("Chamber composition (mole fraction):")),
        (
            "list",
            [
                f"{name}: {fraction:.5f}"
                for name, fraction in r.composition.items()
                if fraction >= 1e-4
            ],
        ),
        ("figure", "nozzle", tr("Nozzle contour.")),
        (
            "figure",
            "nozzle_flow",
            tr("Flow along the nozzle, in shifting equilibrium.")
            if i.nozzle_flow == "shifting"
            else tr("Flow along the nozzle, frozen composition."),
        ),
        ("figure", "altitude", tr("Thrust and specific impulse against altitude.")),
        ("figure", "cooling", tr("Regenerative cooling along the chamber.")),
    ]
    blocks += _vehicle_blocks(workspace)
    blocks += _flight_blocks(workspace, data)
    if "dispersion" in data:
        d = data["dispersion"]
        blocks += [
            ("heading", tr("Dispersion")),
            (
                "text",
                tr(
                    "{runs} runs, {landed} landed. CEP {cep:.1f} m; 99.7 % ellipse "
                    "{major:.1f} x {minor:.1f} m; apogee {mean:.1f} ± {std:.1f} m.",
                    runs=d["runs"],
                    landed=d["landed"],
                    cep=d["cep_m"],
                    major=d["ellipse_semi_major_m"],
                    minor=d["ellipse_semi_minor_m"],
                    mean=d["apogee_mean_m"],
                    std=d["apogee_std_m"],
                ),
            ),
            ("figure", "dispersion", tr("Landing scatter and apogee spread.")),
        ]
    if i.nozzle_flow == "shifting":
        model = tr(
            "Chamber equilibrium by Gibbs energy minimisation with NASA Glenn data; propellants "
            "enter in their storage state. The nozzle expands the gas "
            "in shifting chemical equilibrium, the upper bound of performance. "
            "Flight uses a rigid-body 6-DOF model with "
            "Barrowman aerodynamics and the US Standard Atmosphere 1976. See the model "
            "limitations page of the documentation before using these numbers for design "
            "decisions."
        )
    else:
        model = tr(
            "Chamber equilibrium by Gibbs energy minimisation with NASA Glenn data; propellants "
            "enter in their storage state. The nozzle expands the gas "
            "with the chamber composition frozen and temperature-dependent heat "
            "capacity, the lower bound of performance. "
            "Flight uses a rigid-body 6-DOF model with "
            "Barrowman aerodynamics and the US Standard Atmosphere 1976. See the model "
            "limitations page of the documentation before using these numbers for design "
            "decisions."
        )
    blocks += [
        ("heading", tr("Model")),
        ("text", model),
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
        '<!DOCTYPE html>\n<html lang="' + language() + '"><head><meta charset="utf-8">'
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
