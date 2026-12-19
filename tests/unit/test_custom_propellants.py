"""Propellants defined by the user: checks, registry, engine and project files."""

import json

import pytest

from ensim.core import propellants
from ensim.core.engine import EngineInputs, analyze_engine
from ensim.core.project_manager import ProjectFileError, ProjectManager
from ensim.core.propellants import (
    custom_propellant,
    custom_propellants,
    propellant_from_record,
    propellant_record,
    register_propellant,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    for key in [key for key in propellants.PROPELLANTS if key not in propellants.BUILTIN]:
        del propellants.PROPELLANTS[key]


def test_definition_converts_to_the_mass_basis_and_back():
    ipa = custom_propellant("ipa", "fuel", "C3H8O", -318.1, name="Isopropanol")
    assert ipa.key == "IPA" and ipa.name == "Isopropanol"
    assert ipa.molar_mass == pytest.approx(0.060095, rel=1e-4)
    assert ipa.enthalpy == pytest.approx(-318.1e3 / ipa.molar_mass)
    assert ipa.molar_enthalpy == pytest.approx(-318.1e3)
    again = propellant_from_record(json.loads(json.dumps(propellant_record(ipa))))
    assert again.formula == ipa.formula and again.enthalpy == pytest.approx(ipa.enthalpy)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("", "fuel", "CH4", 0.0), "key needs"),
        (("a key", "fuel", "CH4", 0.0), "key needs"),
        (("X", "propellant", "CH4", 0.0), "role must be"),
        (("X", "fuel", "ch4", 0.0), "not a formula"),
        (("X", "fuel", "C3H8O)", 0.0), "not a formula"),
        (("X", "fuel", "AlH3", 0.0), "Al cannot be used"),
        (("X", "fuel", "C0H4", 0.0), "positive count"),
        (("X", "fuel", "CH4", float("inf")), "enthalpy must be a finite"),
        (("X", "fuel", "CH4", "-74"), "enthalpy must be a finite"),
        (("X", "fuel", "CH4", 0.0, 0.0), "between 1 and 1000 K"),
    ],
)
def test_unusable_definitions_are_refused_with_the_reason(arguments, message):
    with pytest.raises(ValueError, match=message):
        custom_propellant(*arguments)


def test_builtin_and_database_names_cannot_be_redefined():
    for key in ("LOX", "rp-1", "H2", "H2O", "co2"):
        with pytest.raises(ValueError, match="built-in|species of the thermodynamic"):
            register_propellant(custom_propellant(key, "fuel", "CH4", 0.0))
    assert custom_propellants() == []
    first = register_propellant(custom_propellant("IPA", "fuel", "C3H8O", -318.1))
    second = register_propellant(custom_propellant("IPA", "fuel", "C3H8O", -300.0))
    assert custom_propellants("fuel") == [second] != [first]
    assert custom_propellants("oxidizer") == []


def test_a_custom_definition_of_a_tabulated_propellant_gives_the_same_engine():
    """Ethanol entered by hand must burn like the built-in ethanol."""
    builtin = propellants.PROPELLANTS["ETHANOL"]
    register_propellant(
        custom_propellant("MY-ETHANOL", "fuel", builtin.formula, builtin.molar_enthalpy / 1000.0)
    )
    reference = analyze_engine(EngineInputs("ETHANOL", "LOX", 1.5, 20e5, 8.0))
    mine = analyze_engine(EngineInputs("MY-ETHANOL", "LOX", 1.5, 20e5, 8.0))
    assert mine.chamber_temperature == pytest.approx(reference.chamber_temperature, rel=1e-9)
    assert mine.vacuum.isp == pytest.approx(reference.vacuum.isp, rel=1e-9)


def test_isopropanol_and_a_water_blend_behave_as_chemistry_says():
    register_propellant(custom_propellant("IPA", "fuel", "C3H8O", -318.1))
    neat = analyze_engine(EngineInputs("IPA", "LOX", 1.6, 20e5, 8.0))
    assert 3000.0 < neat.chamber_temperature < 3400.0
    assert 270.0 < neat.vacuum.isp < 310.0
    # 75 % ethanol with 25 % water by mass, per mole of mixture: x = 0.54 ethanol
    x = (0.75 / 46.068) / (0.75 / 46.068 + 0.25 / 18.015)
    formula = f"C{2 * x:.4f}H{6 * x + 2 * (1 - x):.4f}O{1.0:.4f}"
    enthalpy = x * -277.51 + (1 - x) * -285.83
    register_propellant(custom_propellant("ETH75", "fuel", formula, enthalpy))
    wet = analyze_engine(EngineInputs("ETH75", "LOX", 1.3, 20e5, 8.0))
    dry = analyze_engine(EngineInputs("ETHANOL", "LOX", 1.3 / 0.75, 20e5, 8.0))
    # Same ethanol-to-oxygen ratio; the water only soaks up heat
    assert wet.chamber_temperature < dry.chamber_temperature - 150.0
    assert wet.vacuum.isp < dry.vacuum.isp


def test_a_project_carries_the_custom_propellants_it_uses(tmp_path):
    register_propellant(custom_propellant("IPA", "fuel", "C3H8O", -318.1, name="Isopropanol"))
    register_propellant(custom_propellant("UNUSED", "fuel", "CH4O", -239.2))
    manager = ProjectManager()
    manager.new_project()
    assert "propellants" not in manager.to_dict()
    manager.data.engine.fuel = "IPA"
    path = manager.save(tmp_path / "ipa")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [record["key"] for record in saved["propellants"]] == ["IPA"]
    assert saved["propellants"][0]["enthalpy_kj_mol"] == pytest.approx(-318.1)

    # Another session: nothing registered until the project is opened
    del propellants.PROPELLANTS["IPA"]
    data = ProjectManager().load(path)
    assert data.engine.fuel == "IPA"
    assert propellants.PROPELLANTS["IPA"].name == "Isopropanol"
    result = analyze_engine(EngineInputs("IPA", data.engine.oxidizer, 1.6, 20e5, 8.0))
    assert result.vacuum.isp > 250.0


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ("IPA", "'propellants' must be a list"),
        (["IPA"], "propellants: a propellant must be an object"),
        ([{"key": "IPA", "role": "fuel"}], "propellants: a propellant needs formula"),
        (
            [{"key": "LOX", "role": "oxidizer", "formula": "O2", "enthalpy_kj_mol": 0.0}],
            "propellants: LOX is a built-in",
        ),
        (
            [{"key": "X", "role": "fuel", "formula": "B2H6", "enthalpy_kj_mol": 36.4}],
            "propellants: B cannot be used",
        ),
        (
            [{"key": "X", "role": "fuel", "formula": 5, "enthalpy_kj_mol": 36.4}],
            "propellants: key, role and formula",
        ),
    ],
)
def test_bad_propellant_records_are_refused_at_load(tmp_path, records, message):
    manager = ProjectManager()
    manager.new_project()
    raw = manager.to_dict()
    raw["propellants"] = records
    path = tmp_path / "bad.ensim"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ProjectFileError, match=message):
        ProjectManager().load(path)
