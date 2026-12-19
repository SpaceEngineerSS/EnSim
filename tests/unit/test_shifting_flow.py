"""Nozzle expansion in shifting chemical equilibrium."""

import numpy as np
import pytest

from ensim.core.constants import GAS_CONSTANT
from ensim.core.engine import EngineInputs, analyze_engine, expand_nozzle
from ensim.core.frozen_flow import frozen_nozzle, frozen_profile
from ensim.core.shifting_flow import (
    _EquilibriumGas,
    _ShiftingIsentrope,
    shifting_nozzle,
    shifting_profile,
)
from ensim.core.types import ConvergenceError
from ensim.utils.nasa_parser import load_default_database


@pytest.fixture(scope="module")
def database():
    return load_default_database()


@pytest.fixture(scope="module")
def hydrolox(database):
    return analyze_engine(EngineInputs("LH2", "LOX", 6.0, 70e5, 40.0), database).equilibrium


def test_element_potentials_reproduce_the_chamber_composition(hydrolox, database):
    gas = _EquilibriumGas(hydrolox, database)
    n, _ = gas.composition(hydrolox.temperature, hydrolox.pressure)
    assert gas.a @ n == pytest.approx(gas.b, rel=1e-11)
    fractions = n / n.sum()
    for name, mine, theirs in zip(gas.names, fractions, hydrolox.mole_fractions, strict=True):
        if theirs > 1e-6:
            assert mine == pytest.approx(theirs, rel=2e-5), name


def test_composition_is_a_minimum_of_the_gibbs_energy(hydrolox, database):
    """Any allowed shift of atoms between species raises G."""
    gas = _EquilibriumGas(hydrolox, database)
    temperature, pressure = 2400.0, 5e5
    n, _ = gas.composition(temperature, pressure)

    def gibbs(amounts):
        g_rt = gas._thermo(temperature)[0]
        total = amounts.sum()
        return float(amounts @ (g_rt + np.log(amounts / total) + np.log(pressure / 1e5)))

    names = gas.names
    reactions = [({"H2": -1}, {"H": 2}), ({"H2O": -1}, {"OH": 1, "H": 1}), ({"O2": -1}, {"O": 2})]
    for left, right in reactions:
        step = np.zeros(len(names))
        for name, count in {**left, **right}.items():
            step[names.index(name)] = count
        assert gas.a @ step == pytest.approx(0.0, abs=1e-12)
        size = 1e-4 * min(n[names.index(name)] for name in left)
        assert gibbs(n + size * step) > gibbs(n)
        assert gibbs(n - size * step) > gibbs(n)


def test_entropy_and_energy_are_conserved_along_the_expansion(hydrolox, database):
    isentrope = _ShiftingIsentrope(hydrolox, database)
    gas = isentrope.gas
    for pressure in (40e5, 5e5, 0.2e5):
        temperature, n, _ = isentrope._solve(pressure)
        enthalpy, entropy, _ = gas.properties(temperature, pressure, n)
        assert entropy == pytest.approx(isentrope._s_c, rel=1e-8)
        station, _ = isentrope.station(pressure)
        assert enthalpy + 0.5 * gas.mass * station.velocity**2 == pytest.approx(
            isentrope._h_c, rel=1e-9, abs=1e-6 * abs(isentrope._h_c)
        )
        assert gas.a @ n == pytest.approx(gas.b, rel=1e-10)


def test_throat_is_sonic_for_the_equilibrium_speed_of_sound(hydrolox, database):
    nozzle = shifting_nozzle(hydrolox, database, 40.0)
    assert nozzle.throat.mach == pytest.approx(1.0, abs=2e-4)
    assert nozzle.exit.mach > 3.5
    # Continuity closes: the area ratio is the ratio of the mass fluxes
    assert nozzle.throat.mass_flux / nozzle.exit.mass_flux == pytest.approx(40.0, rel=1e-8)
    assert nozzle.c_star == pytest.approx(nozzle.chamber_pressure / nozzle.throat.mass_flux)


@pytest.mark.parametrize(
    ("fuel", "oxidizer", "of_ratio", "pressure", "area_ratio"),
    [
        ("LH2", "LOX", 6.0, 70e5, 60.0),
        ("RP-1", "LOX", 2.6, 100e5, 25.0),
        ("MMH", "NTO", 2.0, 10e5, 80.0),
    ],
)
def test_recombination_makes_shifting_the_upper_bound(
    database, fuel, oxidizer, of_ratio, pressure, area_ratio
):
    frozen = analyze_engine(EngineInputs(fuel, oxidizer, of_ratio, pressure, area_ratio), database)
    shifting = analyze_engine(
        EngineInputs(fuel, oxidizer, of_ratio, pressure, area_ratio, nozzle_flow="shifting"),
        database,
    )
    assert shifting.chamber_temperature == frozen.chamber_temperature
    assert 1.02 < shifting.vacuum.isp / frozen.vacuum.isp < 1.12
    assert shifting.vacuum.c_star > frozen.vacuum.c_star
    # The heat of recombination keeps the gas hotter at the same area ratio
    assert shifting.nozzle.exit.temperature > frozen.nozzle.exit.temperature + 100.0
    # Radicals are gone at the exit; the chamber composition is what the frozen flow keeps
    assert shifting.exit_composition.get("H", 0.0) < 0.1 * shifting.composition["H"]
    assert frozen.exit_composition == frozen.composition
    assert sum(shifting.exit_composition.values()) == pytest.approx(1.0, abs=1e-4)


def test_a_cool_undissociated_gas_expands_the_same_either_way(database):
    """Very fuel-rich hydrogen-oxygen is about 1100 K: nothing to recombine."""
    equilibrium = analyze_engine(EngineInputs("LH2", "LOX", 1.0, 30e5, 10.0), database).equilibrium
    assert equilibrium.temperature < 1300.0
    frozen = frozen_nozzle(equilibrium, database, 10.0)
    shifting = shifting_nozzle(equilibrium, database, 10.0)
    assert shifting.isp() == pytest.approx(frozen.isp(), rel=2e-4)
    assert shifting.exit.temperature == pytest.approx(frozen.exit.temperature, rel=2e-3)
    assert shifting.throat.pressure == pytest.approx(frozen.throat.pressure, rel=1e-3)


def test_profile_passes_through_chamber_throat_and_exit(hydrolox, database):
    nozzle = shifting_nozzle(hydrolox, database, 40.0)
    areas = np.array([6.0, 2.0, 1.0, 1.0, 5.0, 40.0])
    supersonic = np.array([False, False, False, True, True, True])
    profile = shifting_profile(hydrolox, database, areas, supersonic)
    assert profile["mach"][0] < profile["mach"][1] < 1.0
    assert profile["mach"][2] == pytest.approx(1.0, abs=5e-3)
    assert profile["pressure"][3] == pytest.approx(nozzle.throat.pressure, rel=5e-3)
    assert profile["pressure"][-1] == pytest.approx(nozzle.exit.pressure, rel=5e-3)
    assert profile["temperature"][-1] == pytest.approx(nozzle.exit.temperature, rel=2e-3)
    assert profile["velocity"][-1] == pytest.approx(nozzle.exit.velocity, rel=2e-3)
    assert np.all(np.diff(profile["pressure"]) <= 0.0)
    # Hotter than the frozen flow everywhere downstream of the throat
    frozen = frozen_profile(hydrolox, database, areas, supersonic)
    assert np.all(profile["temperature"][4:] > frozen["temperature"][4:])


def test_inputs_are_checked(hydrolox, database):
    with pytest.raises(ValueError, match="greater than one"):
        shifting_nozzle(hydrolox, database, 1.0)
    with pytest.raises(ValueError, match="nozzle flow"):
        EngineInputs("LH2", "LOX", 6.0, 70e5, 40.0, nozzle_flow="kinetic")
    with pytest.raises(ValueError, match="nozzle flow"):
        expand_nozzle(hydrolox, database, 40.0, "kinetic")
    assert isinstance(
        expand_nozzle(hydrolox, database, 40.0, "shifting"),
        type(shifting_nozzle(hydrolox, database, 40.0)),
    )


def test_an_exit_colder_than_the_data_is_refused_with_the_reason(database):
    equilibrium = analyze_engine(EngineInputs("LH2", "LOX", 1.0, 30e5, 10.0), database).equilibrium
    with pytest.raises(ValueError, match="below 200 K"):
        shifting_nozzle(equilibrium, database, 5000.0)


def test_newton_failure_is_reported_as_a_convergence_error(hydrolox, database):
    gas = _EquilibriumGas(hydrolox, database)
    with pytest.raises(ConvergenceError, match="did not converge"):
        gas.composition(2500.0, 1e5, start=np.full(gas.b.size + 1, np.nan))


def test_ideal_gas_density_and_station_fields(hydrolox, database):
    nozzle = shifting_nozzle(hydrolox, database, 40.0)
    exit_weight = sum(
        fraction * database[name].molecular_weight
        for name, fraction in nozzle.exit_mole_fractions.items()
    )
    density = nozzle.exit.pressure * exit_weight / 1000.0 / (GAS_CONSTANT * nozzle.exit.temperature)
    assert nozzle.exit.density == pytest.approx(density, rel=1e-4)
    assert nozzle.thrust_coefficient(0.0) > nozzle.thrust_coefficient(1e5)
