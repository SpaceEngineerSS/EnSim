"""Coolant property tables and the cooling march that follows them."""

from __future__ import annotations

import numpy as np
import pytest

from ensim.core.coolant_properties import coolant_table
from ensim.core.cooling import (
    COOLANT_DATABASE,
    CoolantType,
    CoolingChannel,
    CoolingSystemDesign,
    analyze_cooling_system,
)
from ensim.core.types import CalculationError

# Density, cp, conductivity, viscosity and speed of sound from the reference
# equations of state (CoolProp 8.1), at states a cooling channel sees
REFERENCE = [
    ("LH2", 20.0, 100e5, (79.9074, 7566.47, 0.118077, 2.362e-05, 1466.78)),
    ("LH2", 150.0, 100e5, (14.9965, 17217.4, 0.143567, 5.99384e-06, 1015.88)),
    ("LOX", 90.0, 80e5, (1158.7, 1664.12, 0.156793, 2.11203e-04, 941.802)),
    ("LOX", 300.0, 80e5, (106.941, 1051.71, 0.0303525, 2.25568e-05, 335.902)),
    ("LCH4", 110.0, 60e5, (429.921, 3411.44, 0.192387, 1.29763e-04, 1407.13)),
    ("LCH4", 250.0, 100e5, (112.426, 4168.48, 0.0467078, 1.41e-05, 392.218)),
    ("WATER", 293.15, 101325.0, (998.207, 4184.05, 0.598012, 1.0016e-03, 1482.35)),
    ("WATER", 500.0, 100e5, (838.025, 4602.23, 0.646408, 1.19828e-04, 1271.28)),
]
PROFILE = [(0.0, 0.16), (0.12, 0.16), (0.2, 0.08), (0.25, 0.07), (0.3, 0.09), (0.55, 0.22)]
GAS = {
    "T_chamber": 3500.0,
    "P_chamber": 60e5,
    "gamma": 1.18,
    "c_star": 1800.0,
    "molecular_weight": 22.0,
}


def design(coolant: CoolantType, **changes) -> CoolingSystemDesign:
    values = {
        "channels": CoolingChannel(1.5e-3, 3e-3, 1e-3, 1e-3, 120, 0.55),
        "coolant": coolant,
        "coolant_inlet_temp": COOLANT_DATABASE[coolant].reference_inlet_temperature,
        "coolant_inlet_pressure": 120e5,
        "coolant_mass_flow": 6.0,
        "wall_material": "GRCop-84",
        "wall_thermal_conductivity": 300.0,
        "wall_melting_point": 1356.0,
    }
    values.update(changes)
    return CoolingSystemDesign(**values)


@pytest.mark.parametrize("name, temperature, pressure, expected", REFERENCE)
def test_tables_reproduce_the_reference_equations(name, temperature, pressure, expected):
    state = coolant_table(name).state(temperature, pressure)
    got = (
        state.density,
        state.specific_heat,
        state.thermal_conductivity,
        state.dynamic_viscosity,
        state.sound_speed,
    )
    assert got == pytest.approx(expected, rel=0.01)


def test_rp1_is_scaled_n_dodecane():
    table = coolant_table("RP1")
    assert "n-Dodecane" in table.source and "scaled to RP-1" in table.source
    constant = COOLANT_DATABASE[CoolantType.RP1]
    room = table.state(293.15, 101325.0)
    assert room.density == pytest.approx(constant.density, rel=2e-3)
    assert room.specific_heat == pytest.approx(constant.specific_heat, rel=2e-3)
    assert room.thermal_conductivity == pytest.approx(constant.thermal_conductivity, rel=2e-3)
    assert room.dynamic_viscosity == pytest.approx(constant.dynamic_viscosity, rel=5e-3)
    # Away from there it moves as n-dodecane does: 450 K and 50 bar against 293 K and 1 atm
    hot = table.state(450.0, 50e5)
    assert hot.density / room.density == pytest.approx(638.251 / 749.437, rel=5e-3)
    assert hot.specific_heat / room.specific_heat == pytest.approx(2779.34 / 2196.37, rel=5e-3)
    assert hot.dynamic_viscosity / room.dynamic_viscosity == pytest.approx(
        2.85628e-4 / 1.48853e-3, rel=0.02
    )


def test_the_constant_database_agrees_with_the_tables_at_its_own_state():
    """The constants are the saturated liquid at one atmosphere, or room temperature."""
    for coolant, temperature in (
        (CoolantType.LH2, 20.2),
        (CoolantType.LOX, 90.1),
        (CoolantType.LCH4, 111.6),
        (CoolantType.WATER, 293.15),
    ):
        constant = COOLANT_DATABASE[coolant]
        state = coolant_table(coolant.name).state(temperature, 101325.0)
        assert state.density == pytest.approx(constant.density, rel=0.01)
        assert state.specific_heat == pytest.approx(constant.specific_heat, rel=0.02)
        assert state.thermal_conductivity == pytest.approx(constant.thermal_conductivity, rel=0.05)
        assert state.dynamic_viscosity == pytest.approx(constant.dynamic_viscosity, rel=0.1)


def test_boiling_points_and_the_critical_pressure():
    assert coolant_table("LCH4").saturation_temperature(20e5) == pytest.approx(165.873, rel=2e-3)
    assert coolant_table("LOX").saturation_temperature(10e5) == pytest.approx(119.621, rel=2e-3)
    assert coolant_table("WATER").saturation_temperature(101325.0) == pytest.approx(
        373.124, rel=2e-3
    )
    assert coolant_table("LH2").saturation_temperature(5e5) == pytest.approx(27.112, rel=2e-3)
    methane = coolant_table("LCH4")
    assert methane.critical_pressure == pytest.approx(45.99e5, rel=1e-3)
    assert methane.saturation_temperature(46.5e5) is None
    # Below the critical pressure the table keeps the liquid, also past the boiling point
    assert methane.state(200.0, 20e5).density == pytest.approx(
        methane.state(165.9, 20e5).density, rel=5e-3
    )


def test_enthalpy_and_temperature_are_inverse():
    for name, pressure in (("LH2", 80e5), ("LCH4", 60e5), ("LCH4", 20e5), ("WATER", 50e5)):
        table = coolant_table(name)
        low, high = table.temperature_range
        top = table.saturation_temperature(pressure) or high
        # A few kelvin above the bottom of the table, clear of the melting line
        for temperature in np.linspace(low + 4.0, top - 1.0, 7):
            enthalpy = table.state(temperature, pressure).enthalpy
            assert table.temperature_at(enthalpy, pressure) == pytest.approx(temperature, abs=1e-6)
    # More heat than the liquid can take below the critical pressure: the boiling point
    methane = coolant_table("LCH4")
    enthalpy = methane.state(165.0, 20e5).enthalpy + 5e5
    assert methane.temperature_at(enthalpy, 20e5) == pytest.approx(165.873, rel=2e-3)


def test_states_outside_the_tables_are_refused():
    hydrogen = coolant_table("LH2")
    with pytest.raises(CalculationError, match="outside the property table"):
        hydrogen.state(900.0, 50e5)
    with pytest.raises(CalculationError, match="melting line"):
        hydrogen.state(27.2, 521e5)
    with pytest.raises(CalculationError, match="positive"):
        hydrogen.state(30.0, 0.0)
    with pytest.raises(CalculationError, match="heats beyond 800 K"):
        hydrogen.temperature_at(1e9, 50e5)
    with pytest.raises(CalculationError, match="is colder than 14 K"):
        hydrogen.temperature_at(-1e9, 50e5)
    assert coolant_table("N2H4") is None and coolant_table("MMH") is None
    # Pressures beyond the tabulated range use the nearest isobar
    assert hydrogen.state(100.0, 900e5).density == pytest.approx(
        hydrogen.state(100.0, 600e5).density
    )


@pytest.mark.parametrize(
    "coolant", [CoolantType.LH2, CoolantType.LOX, CoolantType.LCH4, CoolantType.RP1]
)
def test_the_heat_taken_up_is_the_enthalpy_rise(coolant):
    table = coolant_table(coolant.name)
    stations = analyze_cooling_system(design(coolant), PROFILE, GAS, num_stations=60)[::-1]
    x = np.array([s.axial_position for s in stations])
    flux = np.array([s.heat_flux for s in stations])
    diameter = np.interp(x, [p[0] for p in PROFILE], [p[1] for p in PROFILE])
    heat = float(np.sum(flux[:-1] * np.pi * diameter[:-1] * np.abs(np.diff(x))))
    first, last = stations[0], stations[-1]
    rise = (
        table.state(last.coolant_temp, last.coolant_pressure).enthalpy
        - table.state(first.coolant_temp, first.coolant_pressure).enthalpy
    )
    assert 6.0 * rise == pytest.approx(heat, rel=1e-9)
    # The coolant warms, thins and speeds up along the channel
    assert last.coolant_temp > first.coolant_temp
    assert last.coolant_density < first.coolant_density
    assert last.coolant_velocity > first.coolant_velocity
    assert last.coolant_reynolds > first.coolant_reynolds
    assert 0.0 < first.coolant_mach < last.coolant_mach


def test_variable_properties_change_the_answer_where_they_should():
    def run(coolant, model):
        return analyze_cooling_system(
            design(coolant, property_model=model), PROFILE, GAS, num_stations=60
        )[::-1]

    # Hydrogen expands several times over: more pressure loss than a constant density gives
    constant, variable = run(CoolantType.LH2, "constant"), run(CoolantType.LH2, "variable")
    loss = [flow[0].coolant_pressure - flow[-1].coolant_pressure for flow in (constant, variable)]
    assert loss[1] > 2.0 * loss[0]
    assert variable[-1].coolant_density < 0.5 * variable[0].coolant_density
    assert constant[0].coolant_mach == 0.0
    # A coolant without a table is the same either way
    for a, b in zip(
        run(CoolantType.N2H4, "constant"), run(CoolantType.N2H4, "variable"), strict=True
    ):
        assert (a.coolant_temp, a.wall_temp_gas_side, a.coolant_pressure) == (
            b.coolant_temp,
            b.wall_temp_gas_side,
            b.coolant_pressure,
        )
    with pytest.raises(ValueError, match="property model"):
        run(CoolantType.WATER, "tabulated")


def test_a_coolant_that_would_boil_stops_the_analysis():
    boiling = design(CoolantType.WATER, coolant_inlet_pressure=8e5, coolant_mass_flow=1.5)
    with pytest.raises(ValueError, match="boiling point of 4"):
        analyze_cooling_system(boiling, PROFILE, GAS, num_stations=60)
    # The same flow at a pressure above the critical one is single-phase throughout
    dense = design(CoolantType.WATER, coolant_inlet_pressure=260e5, coolant_mass_flow=1.5)
    stations = analyze_cooling_system(dense, PROFILE, GAS, num_stations=60)
    assert max(s.coolant_temp for s in stations) > 450.0
    # An inlet colder than the table is named as such
    cold = design(CoolantType.LCH4, coolant_inlet_temp=60.0)
    with pytest.raises(CalculationError, match="outside the property table"):
        analyze_cooling_system(cold, PROFILE, GAS, num_stations=20)


def test_liquid_oxygen_has_the_heat_capacity_of_the_liquid():
    assert COOLANT_DATABASE[CoolantType.LOX].specific_heat == pytest.approx(1699.0)
