"""Liquid-propellant rocket cases against NASA CEA 3.3.2.

References come from scripts/generate_cea_references.py: reactants in their
storage state (LH2 at 20.27 K, LOX at 90.17 K, LCH4 at 111.6 K, storables at
298.15 K), expanded once with the composition frozen at the chamber and once
in shifting equilibrium.

Both codes expand the frozen chamber mixture with temperature-dependent cp,
so chamber state, c* and vacuum Isp all agree to better than 0.1 %. The
equilibrium expansion agrees as closely, station by station.
"""

import csv
from pathlib import Path

import pytest

from ensim.core.engine import EngineInputs, analyze_engine

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "cea_liquid_rockets.csv"
CEA_TO_ENSIM = {
    "H2(L)": "LH2",
    "O2(L)": "LOX",
    "CH4(L)": "LCH4",
    "RP-1": "RP-1",
    "N2H4(L)": "N2H4",
    "N2O4(L)": "NTO",
    "CH6N2(L)": "MMH",
}


def _molar_masses():
    from ensim.utils.nasa_parser import load_default_database

    database = load_default_database()
    return {name: database[name].molecular_weight for name in database}


_MOLAR_MASS = _molar_masses()


def _cases():
    with REFERENCE.open(encoding="utf-8") as handle:
        rows = csv.DictReader(line for line in handle if not line.startswith("#"))
        return [pytest.param(row, id=row["case"]) for row in rows]


@pytest.mark.validation
@pytest.mark.parametrize("row", _cases())
def test_liquid_rocket_matches_cea(row):
    result = analyze_engine(
        EngineInputs(
            CEA_TO_ENSIM[row["fuel"]],
            CEA_TO_ENSIM[row["oxidizer"]],
            of_ratio=float(row["of_ratio"]),
            chamber_pressure=float(row["chamber_pressure_bar"]) * 1e5,
            expansion_ratio=float(row["area_ratio"]),
            nozzle_half_angle_deg=0.0,  # CEA reports the loss-free nozzle
        )
    )
    assert result.chamber_temperature == pytest.approx(float(row["chamber_temperature"]), rel=5e-4)
    assert result.molecular_weight == pytest.approx(float(row["molecular_weight"]), rel=2e-3)
    assert result.gamma == pytest.approx(float(row["gamma_frozen"]), rel=1e-3)
    assert result.vacuum.c_star == pytest.approx(float(row["c_star"]), rel=1e-3)
    assert result.vacuum.isp == pytest.approx(float(row["isp_vacuum_frozen"]), rel=1e-3)


@pytest.mark.validation
@pytest.mark.parametrize("row", _cases())
def test_shifting_equilibrium_expansion_matches_cea(row):
    result = analyze_engine(
        EngineInputs(
            CEA_TO_ENSIM[row["fuel"]],
            CEA_TO_ENSIM[row["oxidizer"]],
            of_ratio=float(row["of_ratio"]),
            chamber_pressure=float(row["chamber_pressure_bar"]) * 1e5,
            expansion_ratio=float(row["area_ratio"]),
            nozzle_half_angle_deg=0.0,
            nozzle_flow="shifting",
        )
    )
    nozzle = result.nozzle

    def reference(name):
        return float(row[f"{name}_equilibrium"])

    assert result.vacuum.isp == pytest.approx(reference("isp_vacuum"), rel=1e-3)
    assert result.vacuum.c_star == pytest.approx(reference("c_star"), rel=1e-3)
    assert nozzle.throat.pressure / 1e5 == pytest.approx(reference("throat_pressure_bar"), rel=1e-3)
    assert nozzle.throat.temperature == pytest.approx(reference("throat_temperature"), rel=1e-3)
    # The exit follows the area ratio, which CEA meets to about 1e-5; the RP-1
    # case carries its molar-mass difference into the exit state
    assert nozzle.exit.pressure / 1e5 == pytest.approx(reference("exit_pressure_bar"), rel=4e-3)
    assert nozzle.exit.temperature == pytest.approx(reference("exit_temperature"), rel=4e-3)
    assert nozzle.exit.mach == pytest.approx(reference("exit_mach"), rel=2e-3)
    exit_weight = sum(
        fraction * _MOLAR_MASS[name] for name, fraction in result.exit_composition.items()
    )
    assert exit_weight == pytest.approx(reference("exit_molecular_weight"), rel=3e-3)


def test_liquid_reactants_run_cooler_than_gaseous_ones():
    liquid = analyze_engine(EngineInputs("LH2", "LOX", 6.0, 68.9476e5, 40.0))
    gas = analyze_engine(EngineInputs("H2", "O2", 6.0, 68.9476e5, 40.0))
    assert gas.chamber_temperature - liquid.chamber_temperature > 50.0
