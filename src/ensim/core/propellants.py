"""Propellants as they are loaded into a vehicle.

A liquid propellant enters the chamber with the enthalpy of the liquid at its
storage temperature, not that of the gas at 298 K. For liquid hydrogen and
oxygen the difference is several percent of chamber temperature, so reactants
carry an assigned enthalpy, the same convention NASA CEA uses for its
reactant list.

Enthalpies are mass-specific (J/kg) and come from the reactant entries of the
NASA Glenn thermodynamic database distributed with CEA 3.3.2 (McBride, Zehe &
Gordon, NASA/TP-2002-211556); `scripts/generate_cea_references.py` reproduces
them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .formula import parse_formula
from .types import ELEMENTS


@dataclass(frozen=True)
class Propellant:
    """A fuel or oxidizer in its storage state."""

    key: str  # identifier used by EngineInputs, e.g. "LOX"
    name: str  # display name
    role: str  # "fuel" or "oxidizer"
    formula: str  # elemental formula; may be fractional (RP-1 is CH1.9423)
    temperature: float  # K, storage temperature at which `enthalpy` applies
    enthalpy: float  # J/kg at `temperature`
    phase: str = "liquid"
    note: str = ""

    @property
    def molar_mass(self) -> float:
        """kg/mol, from the elemental formula."""
        grams = sum(
            ELEMENTS[symbol].atomic_weight * count
            for symbol, count in parse_formula(self.formula).items()
        )
        return grams / 1000.0

    @property
    def molar_enthalpy(self) -> float:
        """J/mol at the storage temperature."""
        return self.enthalpy * self.molar_mass


_TABLE = (
    Propellant(
        "LH2", "Liquid hydrogen", "fuel", "H2", 20.27, -4_470_504.2, note="normal boiling point"
    ),
    Propellant(
        "LCH4", "Liquid methane", "fuel", "CH4", 111.643, -5_562_301.5, note="normal boiling point"
    ),
    Propellant(
        "RP-1",
        "RP-1 kerosene",
        "fuel",
        "CH1.9423",
        298.15,
        -1_768_558.7,
        note="CEA surrogate formula CH1.9423",
    ),
    Propellant("N2H4", "Hydrazine", "fuel", "N2H4", 298.15, 1_572_156.3),
    Propellant("MMH", "Monomethylhydrazine", "fuel", "CH6N2", 298.15, 1_176_426.2),
    Propellant("UDMH", "Unsymmetrical dimethylhydrazine", "fuel", "C2H8N2", 298.15, 813_666.7),
    Propellant("ETHANOL", "Ethanol", "fuel", "C2H6O", 298.15, -6_023_863.7),
    Propellant(
        "LOX", "Liquid oxygen", "oxidizer", "O2", 90.17, -405_609.0, note="normal boiling point"
    ),
    Propellant("NTO", "Nitrogen tetroxide", "oxidizer", "N2O4", 298.15, -190_727.2),
    Propellant("HTP", "Hydrogen peroxide (100 %)", "oxidizer", "H2O2", 298.15, -5_520_557.6),
    Propellant(
        "N2O", "Nitrous oxide (vapour)", "oxidizer", "N2O", 298.15, 1_854_006.1, phase="gas"
    ),
)

PROPELLANTS: dict[str, Propellant] = {p.key: p for p in _TABLE}
FUELS = tuple(p.key for p in _TABLE if p.role == "fuel")
OXIDIZERS = tuple(p.key for p in _TABLE if p.role == "oxidizer")

# Names written by EnSim 3.x, which modelled every reactant as a gas at 298 K
LEGACY_NAMES = {
    "H2": "LH2",
    "CH4": "LCH4",
    "RP1": "RP-1",
    "O2": "LOX",
    "N2O4": "NTO",
    "H2O2": "HTP",
    "C2H5OH": "ETHANOL",
}


BUILTIN = frozenset(PROPELLANTS)

# The product set of the packaged database is complete enough for these only
CUSTOM_ELEMENTS = ("C", "H", "N", "O")
_KEY_PATTERN = re.compile(r"[A-Z0-9][A-Z0-9+%._-]{0,15}")


def custom_propellant(
    key: str,
    role: str,
    formula: str,
    enthalpy_kj_mol: float,
    temperature: float = 298.15,
    name: str = "",
    phase: str = "liquid",
) -> Propellant:
    """A propellant of your own, checked and ready to register.

    Args:
        key: Short identifier, e.g. ``"IPA"``; letters, digits and ``+ % . _ -``.
        role: ``"fuel"`` or ``"oxidizer"``.
        formula: Elemental formula of one mole, e.g. ``"C3H8O"``. Counts may
            be fractional, which is how a blend is written: one mole of
            ``C1.6H5.2O1.2`` for a water-ethanol mixture.
        enthalpy_kj_mol: Enthalpy of that mole as loaded, kJ/mol, on the scale
            where the elements in their reference states at 298.15 K are
            zero. For a liquid stored at 298 K this is its standard enthalpy
            of formation; for a colder liquid subtract the heat needed to
            warm it to 298 K.
        temperature: Storage temperature, K.
        name: Display name; the key if empty.
        phase: ``"liquid"`` or ``"gas"``; for display only.

    Raises:
        ValueError: With the reason, for anything that cannot be used.
    """
    key = key.strip().upper()
    if not _KEY_PATTERN.fullmatch(key):
        raise ValueError(
            "The propellant key needs 1 to 16 letters, digits or + % . _ - "
            "and must start with a letter or digit"
        )
    if role not in ("fuel", "oxidizer"):
        raise ValueError("The propellant role must be fuel or oxidizer")
    formula = formula.strip()
    if not re.fullmatch(r"(?:[A-Z][a-z]?(?:\d+\.?\d*|\.\d+)?)+", formula):
        raise ValueError(f"'{formula}' is not a formula; write it like C3H8O or CH1.9423")
    counts = parse_formula(formula)
    unknown = [symbol for symbol in counts if symbol not in CUSTOM_ELEMENTS]
    if unknown:
        raise ValueError(
            f"{', '.join(unknown)} cannot be used: the combustion products in the database "
            f"cover {', '.join(CUSTOM_ELEMENTS)} only"
        )
    if any(count <= 0.0 for count in counts.values()):
        raise ValueError("Every element of the formula needs a positive count")
    for label, value in (("enthalpy", enthalpy_kj_mol), ("storage temperature", temperature)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"The {label} must be a finite number")
    if not 1.0 <= temperature <= 1000.0:
        raise ValueError("The storage temperature must be between 1 and 1000 K")
    if phase not in ("liquid", "gas"):
        raise ValueError("The phase must be liquid or gas")
    molar_mass = sum(ELEMENTS[symbol].atomic_weight * n for symbol, n in counts.items()) / 1000.0
    return Propellant(
        key=key,
        name=name.strip() or key,
        role=role,
        formula=formula,
        temperature=float(temperature),
        enthalpy=float(enthalpy_kj_mol) * 1000.0 / molar_mass,
        phase=phase,
        note="user-defined",
    )


def register_propellant(propellant: Propellant) -> Propellant:
    """Make a propellant available by its key to every calculation in this process.

    A propellant registered before under the same key is replaced. The
    built-in propellants and the species names of the thermodynamic database
    cannot be redefined.
    """
    key = propellant.key.upper()
    if key in BUILTIN or key in LEGACY_NAMES:
        raise ValueError(f"{key} is a built-in propellant and cannot be redefined")
    from ensim.utils.nasa_parser import load_default_database

    if any(key == species.upper() for species in load_default_database()):
        raise ValueError(f"{key} is a species of the thermodynamic database; choose another key")
    PROPELLANTS[key] = propellant
    return propellant


def custom_propellants(role: str | None = None) -> list[Propellant]:
    """The propellants registered in this process, optionally of one role."""
    return [
        p
        for key, p in PROPELLANTS.items()
        if key not in BUILTIN and (role is None or p.role == role)
    ]


def propellant_record(propellant: Propellant) -> dict:
    """A custom propellant as it is written into a project file."""
    return {
        "key": propellant.key,
        "name": propellant.name,
        "role": propellant.role,
        "formula": propellant.formula,
        "enthalpy_kj_mol": propellant.molar_enthalpy / 1000.0,
        "temperature": propellant.temperature,
        "phase": propellant.phase,
    }


def propellant_from_record(record: dict) -> Propellant:
    """The inverse of :func:`propellant_record`; raises ValueError for a bad record."""
    if not isinstance(record, dict):
        raise ValueError("a propellant must be an object")
    try:
        key, role, formula = record["key"], record["role"], record["formula"]
        enthalpy = record["enthalpy_kj_mol"]
    except KeyError as missing:
        raise ValueError(f"a propellant needs {missing.args[0]}") from None
    if not all(isinstance(text, str) for text in (key, role, formula)):
        raise ValueError("key, role and formula of a propellant must be text")
    return custom_propellant(
        key,
        role,
        formula,
        enthalpy,
        record.get("temperature", 298.15),
        str(record.get("name", "")),
        record.get("phase", "liquid"),
    )


def get_propellant(key: str) -> Propellant:
    """Look up a propellant by key (case-insensitive)."""
    try:
        return PROPELLANTS[key.upper()]
    except KeyError:
        known = ", ".join(PROPELLANTS)
        raise KeyError(f"Unknown propellant '{key}'. Known: {known}") from None
