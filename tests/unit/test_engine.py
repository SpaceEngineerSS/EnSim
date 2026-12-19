import json

import pytest

from ensim.core.constants import P_ATM
from ensim.core.engine import EngineInputs, analyze_engine


@pytest.fixture(scope="module")
def kerolox():
    return analyze_engine(
        EngineInputs(
            "RP-1",
            "LOX",
            of_ratio=2.6,
            chamber_pressure=7e6,
            expansion_ratio=25.0,
            throat_area=0.01,
            ambient_pressure=P_ATM,
        )
    )


def test_kerolox_operating_point_is_physical(kerolox):
    assert 3400.0 < kerolox.chamber_temperature < 3800.0
    assert 1.1 < kerolox.gamma < 1.3
    assert kerolox.vacuum.isp > kerolox.sea_level.isp > 0.0
    assert kerolox.operating.isp == pytest.approx(kerolox.sea_level.isp)
    assert kerolox.vacuum.thrust > kerolox.sea_level.thrust
    assert kerolox.vacuum.mass_flow_rate == pytest.approx(kerolox.sea_level.mass_flow_rate)
    assert sum(kerolox.composition.values()) == pytest.approx(1.0, abs=1e-4)
    assert {"H2O", "CO2", "CO"} <= set(kerolox.composition)


def test_result_serialises_to_json(kerolox):
    text = json.dumps(kerolox.to_dict())
    data = json.loads(text)
    assert data["chamber"]["temperature"] == pytest.approx(kerolox.chamber_temperature)
    assert data["vacuum"]["isp"] == pytest.approx(kerolox.vacuum.isp)


def test_low_pressure_vacuum_engine_has_no_sea_level_point():
    result = analyze_engine(
        EngineInputs("H2", "O2", of_ratio=6.0, chamber_pressure=1.5e5, expansion_ratio=80.0)
    )
    assert result.sea_level is None
    assert result.vacuum.isp > 400.0


def test_unknown_propellant_is_reported():
    with pytest.raises(KeyError, match="Unobtainium"):
        analyze_engine(EngineInputs("Unobtainium", "LOX", 2.0, 5e6, 20.0))


@pytest.mark.parametrize(
    "kwargs",
    [{"of_ratio": 0.0}, {"chamber_pressure": -1.0}, {"expansion_ratio": 1.0}, {"throat_area": 0.0}],
)
def test_invalid_inputs_are_rejected(kwargs):
    values = {"of_ratio": 2.0, "chamber_pressure": 5e6, "expansion_ratio": 20.0}
    values.update(kwargs)
    with pytest.raises(ValueError):
        EngineInputs("LCH4", "LOX", **values)


@pytest.mark.parametrize(
    ("of_ratio", "low", "high"),
    [(0.5, 470.0, 520.0), (0.8, 760.0, 820.0)],
)
def test_cool_fuel_rich_chambers_converge(of_ratio, low, high):
    """Gas-generator mixtures burn at a few hundred kelvin, where radicals all but vanish.

    The window follows from an energy balance by hand: the water formed heats
    the excess hydrogen from its 20 K liquid state.
    """
    result = analyze_engine(EngineInputs("LH2", "LOX", of_ratio, 30e5, 20.0))
    assert low < result.chamber_temperature < high
    # Only hydrogen and steam are left at these temperatures
    assert result.composition["H2"] + result.composition["H2O"] == pytest.approx(1.0, abs=1e-6)
    assert result.equilibrium.converged
    assert result.equilibrium.element_balance_error < 1e-8
    assert abs(result.equilibrium.enthalpy_error) < 1.0  # J, out of megajoules
    # Oxygen atoms end up in water: n(H2O) / n(H2) from the mixture ratio alone
    hydrogen, oxygen = 1.0 / 2.01588, of_ratio / 31.9988  # mol H2, mol O2 per kg of fuel
    expected = 2.0 * oxygen / (hydrogen - 2.0 * oxygen)
    assert result.composition["H2O"] / result.composition["H2"] == pytest.approx(expected, rel=1e-4)


def test_flame_temperature_below_the_first_scan_point_is_found():
    """A kerosene mixture far too rich to burn well: the root sits near 290 K."""
    result = analyze_engine(EngineInputs("RP-1", "N2O", 0.5, 250e5, 60.0))
    assert 250.0 < result.chamber_temperature < 350.0
    assert result.equilibrium.converged
