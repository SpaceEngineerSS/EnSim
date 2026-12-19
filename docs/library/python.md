# Python API

`pip install ensim` gives you the models without any GUI packages. Everything
below runs in a plain interpreter or a notebook; all inputs and outputs are SI.

## An engine

```python
from ensim.core.engine import EngineInputs, analyze_engine

inputs = EngineInputs(
    fuel="LCH4", oxidizer="LOX", of_ratio=3.4,
    chamber_pressure=100e5,      # Pa
    expansion_ratio=35,
    throat_area=0.02,            # m², optional: without it there is no thrust or mass flow
)
engine = analyze_engine(inputs)

engine.chamber_temperature       # 3598.0 K
engine.gamma, engine.molecular_weight   # 1.1955, 21.770 g/mol
engine.vacuum.c_star             # 1809.2 m/s
engine.vacuum.isp, engine.sea_level.isp  # 337.7 s, 272.2 s
engine.vacuum.thrust             # 366.0e3 N
engine.vacuum.mass_flow_rate     # 110.55 kg/s
engine.composition               # {'H2O': 0.4931, 'CO': 0.1782, 'CO2': 0.1302, ...}
```

`fuel` and `oxidizer` name [propellants](../reference/propellants.md) in their
storage state: `LH2`, `LCH4`, `RP-1`, `N2H4`, `MMH`, `UDMH`, `ETHANOL`, `LOX`,
`NTO`, `HTP`, `N2O`. Any other name is looked up in the thermodynamic database
and treated as a gas at 298.15 K (or at `fuel_temperature`).

A propellant of your own is registered once and then used by its key:

```python
from ensim.core.propellants import custom_propellant, register_propellant

register_propellant(custom_propellant(
    "IPA", "fuel", "C3H8O", enthalpy_kj_mol=-318.1, name="Isopropanol",
))
analyze_engine(EngineInputs("IPA", "LOX", 1.6, 20e5, 8.0)).vacuum.isp   # 289.6 s
```

The formula may hold C, H, N and O, with fractional counts for a blend. The
enthalpy is that of one mole as loaded, on the scale where the elements at
298.15 K are zero.

The result carries three operating points, `vacuum`, `sea_level` (or `None`
when the nozzle cannot run choked at one atmosphere) and `operating` at
`inputs.ambient_pressure`. `engine.to_dict()` gives plain JSON.

The nozzle keeps the chamber composition unless told otherwise. With
`nozzle_flow="shifting"` the gas stays in chemical equilibrium while it
expands, which is the upper bound of performance where frozen is the lower:

```python
from dataclasses import replace

inputs = EngineInputs("LH2", "LOX", 6.0, 70e5, 40.0)
frozen = analyze_engine(inputs)
shifting = analyze_engine(replace(inputs, nozzle_flow="shifting"))
frozen.vacuum.isp, shifting.vacuum.isp                 # 423.5 s, 444.3 s
frozen.nozzle.exit.temperature                         # 1082 K
shifting.nozzle.exit.temperature                       # 1440 K, kept up by recombination
frozen.composition["H"], shifting.exit_composition["H"]   # 0.034 in the chamber, 1e-5 at the exit
```

### Other back pressures

```python
from ensim.core.mission import atmosphere_properties

for h in (0, 5_000, 10_000, 20_000):
    p = engine.performance_at(atmosphere_properties(h)[1])
    print(f"{h/1000:5.0f} km  {p.thrust/1e3:7.1f} kN  {p.isp:6.1f} s")
```

```text
    0 km    295.1 kN   272.2 s
    5 km    328.2 kN   302.8 s
   10 km    347.5 kN   320.5 s
   20 km    362.2 kN   334.1 s
```

### A sweep

```python
import numpy as np
from ensim.core.analysis import sweep_engine

sweep = sweep_engine(inputs, "of_ratio", np.linspace(2.6, 4.2, 9))
sweep.values[np.argmax(sweep.isp_vacuum)]            # 2.8, highest Isp
sweep.values[np.argmax(sweep.chamber_temperature)]   # 3.8, hottest
```

Peak Isp sits on the fuel-rich side of peak temperature because the lighter
exhaust gains more than the cooler flame loses.

## A flight

```python
from ensim.core.engine import EngineInputs, analyze_engine
from ensim.core.flight_6dof import simulate_flight_6dof
from ensim.core.rocket import create_default_rocket

motor = analyze_engine(EngineInputs(
    "RP-1", "LOX", 2.3, 20e5, 4.0, throat_area=1.4e-4, eta_cstar=0.95, eta_cf=0.97,
))
rocket = create_default_rocket()            # 9 kg sounding rocket, 3.2 kg propellant
burn = rocket.engine.propellant_mass / motor.vacuum.mass_flow_rate   # 18.9 s

flight = simulate_flight_6dof(
    rocket,
    thrust_vac=motor.vacuum.thrust,
    isp_vac=motor.vacuum.isp,
    burn_time=burn,
    exit_area=motor.effective_exit_area,    # for the ambient-pressure thrust loss
    launch_angle_deg=87,
    wind_speed=4, wind_direction_deg=270,
    drogue_diameter=0.45, chute_diameter=1.5,
    deploy_at_apogee=False, main_deploy_altitude_m=300,
    max_time=600,
)
flight.apogee_altitude, flight.apogee_time   # 6279 m, 37.4 s
flight.max_mach                              # 1.14
flight.landing_x, flight.landing_y           # -826 m east, 1145 m north
```

`effective_exit_area` is the nozzle exit area times the thrust-coefficient
efficiency, so that the flight's thrust at any altitude is the engine's own:
`thrust_vac - p * motor.effective_exit_area` equals
`motor.performance_at(p).thrust`. `launch_altitude_m` raises the pad above sea
level; the air and the back pressure then start from that altitude.

By default the rocket flies its constant `axial_drag_coefficient`. To build
the drag up from the geometry against Mach and Reynolds number instead:

```python
from ensim.core.drag import DragBuildup

rocket.drag_model = "geometry"
rocket.surface_roughness = 20e-6            # m, ordinary paint
rocket.fins.fin.profile = "rounded"         # or "square", "airfoil"

drag = DragBuildup.from_rocket(rocket)
drag.coefficient(0.3)                       # 0.435
drag.components(1.05)                       # friction 0.247, nose 0.185, fins 0.117, base 0.238
drag.coefficient(0.3, exit_area=0.004)      # 0.389 with the engine burning
```

The flight above passes Mach 1, where the constant coefficient has no drag
rise. Flown again with the geometry model it reaches 5459 m and Mach 0.96
instead of 6279 m and Mach 1.14.

A measured wind replaces `wind_speed` and `wind_direction_deg`:

```python
from ensim.core.wind import WindProfile

sounding = WindProfile.from_csv("sounding.csv")     # height m, speed m/s, from deg
sounding = WindProfile.from_rows([(0, 3, 250), (1500, 12, 275), (9000, 34, 300)])
sounding.at(4000)                                   # (18.9 m/s, 289.7 deg)
flight = simulate_flight_6dof(rocket, ..., wind_profile=sounding)
```

A booster is a stage below the rocket that fires first and is dropped:

```python
from ensim.core.rocket import BodyTube, Booster, EngineMount, Fin, FinSet

booster = Booster(
    name="Booster",
    body=BodyTube(length=1.0, diameter=0.12, mass=1.6),      # the rocket's diameter
    fins=FinSet(fin=Fin(root_chord=0.30, tip_chord=0.12, span=0.20, sweep_angle=35),
                count=4, mass=0.8),
    engine=EngineMount(engine_mass_dry=2.4, fuel_mass=4.0, oxidizer_mass=0.0,
                       tank_length=0.6),
    thrust_vac=1500.0, isp_vac=240.0, exit_area=0.0028,
    separation_delay=0.5,           # s from its burnout to separation
    ignition_delay=1.0,             # s from separation to the next ignition
)
flight = simulate_flight_6dof(rocket, ..., boosters=[booster], max_time=900)
flight.apogee_altitude                       # 12710 m, against 6279 m alone
[(e.name, e.time) for e in flight.stage_events]
# Booster burnout 6.28 s, Booster separation 6.78 s, Main engine ignition 7.78 s
spent = flight.spent_stages[0]               # the booster, as a point mass
spent.landing_x, spent.landing_y, spent.impact_speed   # 196 m east, 133 m north, 29.4 m/s
```

The engine arguments of `simulate_flight_6dof` are then those of the last
stage, the rocket itself. Several boosters are given in firing order, the
first one at the bottom. `stack_stability_margin(rocket, [booster])` in
`ensim.core.aero` gives the static margin on the pad, 1.98 calibres here.

The result holds full time histories (`time`, `position_z`, `mach`,
`angle_of_attack`, `thrust`, …) at `output_dt` spacing.
`ensim.core.flight_export.write_flight_csv(flight, "flight.csv")` writes them
as a table, and `write_flight_kml(flight, "flight.kml", latitude_deg=39.0,
longitude_deg=33.0)` the track for a map viewer. Pass
`cancel=lambda: flag.is_set()` to stop a long run from another thread, and
`progress=` to receive the fraction completed.

## A dispersion study

```python
from ensim.core.monte_carlo import DispersionConfig, run_monte_carlo

study = run_monte_carlo(
    rocket, motor.vacuum.thrust, motor.vacuum.isp, burn,
    exit_area=motor.effective_exit_area,
    config=DispersionConfig(num_simulations=50, seed=1),
    launch_angle_deg=87, chute_diameter=1.5, deploy_at_apogee=False,
    flight_options={"drogue_diameter": 0.45, "main_deploy_altitude_m": 300},
    max_time=600,
)
study.n_landed, study.cep_radius            # 50, 1800 m
study.apogee_mean, study.apogee_std         # 5845 m, 918 m
```

`DispersionConfig(wind_profile=sounding, wind_profile_sigma=0.2,
wind_direction_sigma=15)` scatters a measured profile instead of the surface
wind: one speed factor and one turn per flight, applied to every level.

`n_workers` in the configuration sets the number of processes; `1` runs in the
current one. On Windows and macOS, call the study from inside
`if __name__ == "__main__":` when more than one process is used.

## Ideal delta-v

```python
from ensim.core.staging import create_medium_lift_reference

vehicle = create_medium_lift_reference()
vehicle.payload_mass = 10_000
vehicle.get_total_delta_v()     # 11492 m/s, rocket equation only
```

## Units

The library is SI throughout. For display or for data from elsewhere:

```python
from ensim.utils.units import Quantity, convert

convert(1.0, Quantity.FORCE, "kN", "lbf")    # 224.809
convert(3000.0, Quantity.PRESSURE, "psi", "bar")
```

## Lower level

`analyze_engine` is built from parts you can use on their own:

- `ensim.core.chemistry.CombustionProblem` for chamber equilibrium alone, with
  any reactant set, including your own formula and enthalpy;
- `ensim.core.frozen_flow.frozen_nozzle` and `frozen_profile` for the nozzle,
  and `ensim.core.shifting_flow.shifting_nozzle` and `shifting_profile` for
  the same in shifting equilibrium;
- `ensim.core.geometry.chamber_contour` for the wall;
- `ensim.core.cooling.analyze_cooling_system`, `ensim.core.instability`,
  `ensim.core.optimization` and `ensim.core.engine_uq` for the other studies.

The [reference](../reference/engine.md) pages list every public function.
