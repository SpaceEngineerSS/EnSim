"""Command-line interface.

ensim                     open the desktop application (needs ensim[gui])
ensim engine ...          one engine operating point
ensim run project.ensim   evaluate a saved project, optionally fly it
ensim check               installation self-test
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ensim import __version__

GUI_HINT = 'The desktop application needs the GUI extra: pip install "ensim[gui]"'


def _rows(rows: Sequence[tuple[str, str]]) -> str:
    width = max(len(label) for label, _ in rows)
    return "\n".join(f"  {label:<{width}}  {value}" for label, value in rows)


def _format_engine(result: Any) -> str:
    inputs = result.inputs
    lines = [
        f"{inputs.fuel}/{inputs.oxidizer}  O/F {inputs.of_ratio:g}  "
        f"Pc {inputs.chamber_pressure / 1e5:g} bar  eps {inputs.expansion_ratio:g}",
        "",
        "Chamber",
        _rows(
            [
                ("temperature", f"{result.chamber_temperature:8.1f} K"),
                ("gamma (frozen)", f"{result.gamma:8.4f}"),
                ("molecular weight", f"{result.molecular_weight:8.3f} g/mol"),
                ("c*", f"{result.vacuum.c_star:8.1f} m/s"),
            ]
        ),
        "",
        "Nozzle, shifting equilibrium" if inputs.nozzle_flow == "shifting" else "Nozzle, frozen",
    ]
    rows = [("Isp vacuum", f"{result.vacuum.isp:8.1f} s")]
    if result.sea_level is not None:
        rows.append(("Isp sea level", f"{result.sea_level.isp:8.1f} s"))
    else:
        rows.append(("Isp sea level", "     n/a  (flow cannot stay choked at 1 atm)"))
    rows += [
        ("exit Mach", f"{result.vacuum.exit_mach:8.3f}"),
        ("exit pressure", f"{result.vacuum.exit_pressure / 1e3:8.2f} kPa"),
        ("Cf vacuum", f"{result.vacuum.c_f:8.4f}"),
    ]
    if inputs.throat_area is not None:
        rows += [
            ("thrust vacuum", f"{result.vacuum.thrust / 1e3:8.2f} kN"),
            ("mass flow", f"{result.vacuum.mass_flow_rate:8.3f} kg/s"),
        ]
    lines.append(_rows(rows))
    lines += ["", "Composition (mole fraction)"]
    lines.append(
        _rows(
            [
                (name, f"{fraction:8.5f}")
                for name, fraction in result.composition.items()
                if fraction >= 1e-3
            ]
        )
    )
    return "\n".join(lines)


def _write_json(data: dict[str, Any], target: str | None) -> None:
    text = json.dumps(data, indent=2)
    if target in (None, "-"):
        print(text)
    else:
        Path(target).write_text(text + "\n", encoding="utf-8")


def cmd_engine(args: argparse.Namespace) -> int:
    from ensim.core.engine import EngineInputs, analyze_engine

    inputs = EngineInputs(
        fuel=args.fuel,
        oxidizer=args.oxidizer,
        of_ratio=args.of,
        chamber_pressure=args.pc * 1e5,
        expansion_ratio=args.eps,
        throat_area=args.throat_area * 1e-4 if args.throat_area else None,
        ambient_pressure=args.pa * 1e5,
        eta_cstar=args.eta_cstar,
        eta_cf=args.eta_cf,
        nozzle_half_angle_deg=args.half_angle,
        nozzle_flow=args.nozzle,
    )
    result = analyze_engine(inputs)
    if args.json is not None:
        _write_json(result.to_dict(), args.json)
    else:
        print(_format_engine(result))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from ensim.core.engine import EngineInputs, analyze_engine
    from ensim.core.project_manager import ProjectManager

    project = ProjectManager()
    data = project.load(args.project)
    engine = data.engine
    inputs = EngineInputs(
        fuel=engine.fuel,
        oxidizer=engine.oxidizer,
        of_ratio=engine.of_ratio,
        chamber_pressure=engine.chamber_pressure_bar * 1e5,
        expansion_ratio=engine.expansion_ratio,
        throat_area=engine.throat_area_cm2 * 1e-4,
        ambient_pressure=engine.ambient_pressure_bar * 1e5,
        eta_cstar=engine.eta_cstar,
        eta_cf=engine.eta_cf,
        nozzle_half_angle_deg=engine.alpha_deg,
        nozzle_flow=engine.nozzle_flow,
    )
    result = analyze_engine(inputs)
    output: dict[str, Any] = {"project": str(args.project), "engine": result.to_dict()}
    text = [_format_engine(result)]

    if args.flight:
        from ensim.core.flight_6dof import simulate_flight_6dof
        from ensim.core.project_manager import flight_arguments

        # The same arguments the desktop application flies the project with
        rocket = project.build_rocket()
        flight = simulate_flight_6dof(
            **flight_arguments(data, rocket, result), max_time=args.max_time
        )
        if args.trajectory is not None:
            from ensim.core.flight_export import write_flight_csv, write_flight_kml

            if args.trajectory.suffix.lower() == ".kml":
                write_flight_kml(
                    flight,
                    args.trajectory,
                    rocket.name,
                    data.environment.latitude,
                    data.environment.longitude,
                )
            else:
                write_flight_csv(flight, args.trajectory)
        summary = {
            "apogee_m": flight.apogee_altitude,
            "apogee_time_s": flight.apogee_time,
            "max_velocity_m_s": flight.max_velocity,
            "max_mach": flight.max_mach,
            "max_acceleration_g": flight.max_acceleration,
            "max_dynamic_pressure_pa": flight.max_q,
            "burnout_time_s": flight.burnout_time,
            "flight_time_s": flight.flight_time,
            "landed": flight.ground_impact,
            "landing_east_m": flight.landing_x,
            "landing_north_m": flight.landing_y,
        }
        boosters = flight_arguments(data, rocket, result)["boosters"]
        if boosters:
            summary["stage_events"] = [
                {
                    "name": event.name,
                    "time_s": event.time,
                    "altitude_m": event.altitude,
                    "speed_m_s": event.speed,
                }
                for event in flight.stage_events
            ]
            summary["boosters"] = [
                {
                    "name": stage.name,
                    "separation_time_s": stage.separation_time,
                    "mass_kg": stage.mass,
                    "drag_area_m2": stage.drag_area,
                    "apogee_m": stage.apogee_altitude,
                    "landed": stage.ground_impact,
                    "landing_east_m": stage.landing_x,
                    "landing_north_m": stage.landing_y,
                    "impact_time_s": stage.impact_time,
                    "impact_speed_m_s": stage.impact_speed,
                }
                for stage in flight.spent_stages
            ]
        output["flight"] = summary
        rows = [
            ("apogee", f"{flight.apogee_altitude:10.1f} m at {flight.apogee_time:.1f} s"),
            ("max velocity", f"{flight.max_velocity:10.1f} m/s (Mach {flight.max_mach:.2f})"),
            ("max acceleration", f"{flight.max_acceleration:10.2f} g"),
            ("max q", f"{flight.max_q / 1e3:10.2f} kPa"),
        ]
        for event in flight.stage_events:
            rows.append(
                (
                    event.name.lower(),
                    f"{event.time:10.2f} s at {event.altitude:.0f} m, {event.speed:.1f} m/s",
                )
            )
        rows.append(
            ("main engine burnout" if boosters else "burnout", f"{flight.burnout_time:10.2f} s")
        )
        if flight.ground_impact:
            rows.append(
                (
                    "landing",
                    f"{flight.landing_x:10.1f} m E, {flight.landing_y:.1f} m N "
                    f"after {flight.flight_time:.1f} s",
                )
            )
        else:
            rows.append(("landing", f"   still airborne at {flight.flight_time:.0f} s"))
        for stage in flight.spent_stages:
            if stage.ground_impact:
                rows.append(
                    (
                        f"{stage.name.lower()} landing",
                        f"{stage.landing_x:10.1f} m E, {stage.landing_y:.1f} m N "
                        f"after {stage.impact_time:.1f} s at {stage.impact_speed:.1f} m/s",
                    )
                )
            else:
                rows.append((f"{stage.name.lower()} landing", "   still falling at the time limit"))
        liftoff = rocket.wet_mass + sum(booster.wet_mass for booster in boosters)
        stages = f", {len(boosters) + 1} stages" if boosters else ""
        text += ["", f"Flight ({rocket.name}, {liftoff:.2f} kg{stages})", _rows(rows)]

    if args.json is not None:
        _write_json(output, args.json)
    else:
        print("\n".join(text))
    return 0


def cmd_check(_: argparse.Namespace) -> int:
    """Short end-to-end check of an installation."""
    from ensim.core.engine import EngineInputs, analyze_engine
    from ensim.core.thermodynamics import calculate_cp
    from ensim.utils.nasa_parser import load_default_database

    database = load_default_database()
    cp = calculate_cp(1000.0, database["H2O"])
    if not 40.0 <= cp <= 43.0:
        raise RuntimeError(
            f"H2O heat capacity at 1000 K is {cp:.4g} J/(mol K), expected about 41.3"
        )
    result = analyze_engine(
        EngineInputs("LH2", "LOX", of_ratio=6.0, chamber_pressure=68.9476e5, expansion_ratio=40.0)
    )
    # NASA CEA 3.3.2 gives 3483.4 K for this case
    if abs(result.chamber_temperature - 3483.4) > 5.0 or result.vacuum.isp <= 0.0:
        raise RuntimeError("Equilibrium and nozzle results are outside physical bounds")
    print(f"EnSim {__version__}")
    print(
        _rows(
            [
                ("species", str(len(database))),
                ("H2O Cp(1000 K)", f"{cp:.3f} J/(mol K)"),
                ("LH2/LOX Tc, O/F 6, 68.9 bar", f"{result.chamber_temperature:.1f} K"),
                ("Isp vacuum, eps 40", f"{result.vacuum.isp:.1f} s"),
            ]
        )
    )
    print("OK")
    return 0


def cmd_smoke_test(args: argparse.Namespace) -> int:
    """Smoke test of a packaged build: the installation check, then worker processes.

    Worker processes start by re-entering the frozen executable, so a
    dispersion on two of them is where a broken bundle fails first.
    """
    status = cmd_check(args)
    if status:
        return status
    from ensim.core.engine import EngineInputs, analyze_engine
    from ensim.core.monte_carlo import DispersionConfig, run_monte_carlo
    from ensim.core.rocket import create_default_rocket

    motor = analyze_engine(
        EngineInputs("RP-1", "LOX", 2.3, 20e5, 4.0, throat_area=1.4e-4, eta_cstar=0.95, eta_cf=0.97)
    )
    rocket = create_default_rocket()
    study = run_monte_carlo(
        rocket,
        motor.vacuum.thrust,
        motor.vacuum.isp,
        rocket.engine.propellant_mass / motor.vacuum.mass_flow_rate,
        exit_area=motor.effective_exit_area,
        config=DispersionConfig(num_simulations=4, seed=1, n_workers=2),
        launch_angle_deg=87.0,
        chute_diameter=1.5,
        deploy_at_apogee=False,
        flight_options={"drogue_diameter": 0.45, "main_deploy_altitude_m": 300},
        max_time=600.0,
    )
    if study.n_landed != 4 or not 3000.0 < study.apogee_mean < 9000.0:
        raise RuntimeError(
            f"Dispersion on worker processes gave {study.n_landed} landings of 4, "
            f"mean apogee {study.apogee_mean:.0f} m"
        )
    print(f"worker processes: 4 flights on 2 processes, mean apogee {study.apogee_mean:.0f} m")
    print("OK")
    return 0


def cmd_gui(_: argparse.Namespace | None = None) -> int:
    try:
        from ensim.ui.app import run
    except ImportError as error:
        print(GUI_HINT if "PyQt6" in str(error) else f"{GUI_HINT}\n({error})", file=sys.stderr)
        return 2
    return run()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ensim",
        description="Liquid rocket engine analysis and 6-DOF flight simulation.",
    )
    parser.add_argument("--version", action="version", version=f"EnSim {__version__}")
    parser.add_argument("--test", action="store_true", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", metavar="command")

    commands.add_parser("gui", help="open the desktop application")

    engine = commands.add_parser("engine", help="analyse one engine operating point")
    engine.add_argument("--fuel", required=True, help="fuel, e.g. LH2, LCH4, RP-1, MMH")
    engine.add_argument("--oxidizer", default="LOX", help="oxidizer, e.g. LOX, NTO (default LOX)")
    engine.add_argument("--of", type=float, required=True, help="oxidizer/fuel mass ratio")
    engine.add_argument("--pc", type=float, required=True, help="chamber pressure, bar")
    engine.add_argument("--eps", type=float, required=True, help="nozzle area ratio Ae/At")
    engine.add_argument("--pa", type=float, default=0.0, help="ambient pressure, bar (default 0)")
    engine.add_argument("--throat-area", type=float, help="throat area, cm² (enables thrust)")
    engine.add_argument("--eta-cstar", type=float, default=1.0, help="c* efficiency")
    engine.add_argument("--eta-cf", type=float, default=1.0, help="thrust coefficient efficiency")
    engine.add_argument("--half-angle", type=float, default=15.0, help="nozzle half-angle, deg")
    engine.add_argument(
        "--nozzle",
        choices=("frozen", "shifting"),
        default="frozen",
        help="composition frozen at the chamber (default) or shifting equilibrium",
    )
    engine.add_argument(
        "--json", nargs="?", const="-", metavar="FILE", help="write JSON (to stdout without FILE)"
    )

    run = commands.add_parser("run", help="evaluate a saved .ensim project")
    run.add_argument("project", type=Path)
    run.add_argument("--flight", action="store_true", help="also fly the project's rocket")
    run.add_argument("--max-time", type=float, default=600.0, help="flight time limit, s")
    run.add_argument("--json", nargs="?", const="-", metavar="FILE", help="write JSON")
    run.add_argument(
        "--trajectory",
        type=Path,
        metavar="FILE",
        help="with --flight: write the time histories as CSV, or the track as KML for a .kml name",
    )

    commands.add_parser("check", help="run a short installation self-test")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "engine": cmd_engine,
        "run": cmd_run,
        "check": cmd_check,
        "gui": cmd_gui,
        "smoke test": cmd_smoke_test,
    }
    if args.test:
        args.command = "smoke test"
    if args.command is None:
        return cmd_gui()
    try:
        return handlers[args.command](args)
    except (ValueError, KeyError, RuntimeError, OSError) as error:
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"ensim {args.command}: {message}", file=sys.stderr)
        return 1
    except Exception as error:  # ProjectFileError, ConvergenceError and friends
        if type(error).__module__.startswith("ensim."):
            print(f"ensim {args.command}: {error}", file=sys.stderr)
            return 1
        raise


def gui_main() -> int:
    """Entry point for the ``ensim-gui`` launcher."""
    return cmd_gui()


if __name__ == "__main__":
    raise SystemExit(main())
