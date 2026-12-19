# Flight

The Flight page flies the project's vehicle with the last engine result, in six
degrees of freedom, from the launch rail to impact. If the engine has not been
run yet, or its inputs were edited since the last run, `F5` runs it first.

<figure markdown>
![Flight, trajectory view](../assets/screens/flight_trajectory.png)
</figure>

## Inputs

| Input | Notes |
|---|---|
| Rail elevation, azimuth | 90° is vertical; azimuth is clockwise from north. |
| Rail length | Attitude is held until the vehicle has travelled this far. |
| Surface wind, wind from | Speed 10 m above the ground and meteorological direction (where the wind comes from). Wind grows with height as a 1/7 power law up to 1 km and stays constant above. |
| Wind table | *Load table…* reads a measured or forecast profile from a text or CSV file and uses it in place of the surface wind; *Clear* goes back. See [wind tables](#wind-tables). |
| Site altitude | Height of the pad above sea level. Air density, ambient pressure and gravity start from there in both Earth models; altitudes in the results are above the pad. |
| Round, rotating Earth | Integrates in an Earth-centred inertial frame with WGS-84 and J2 gravity, at the given latitude and longitude. Off, the Earth is flat with inverse-square gravity, which is accurate for sounding-rocket ranges. |
| Integration | Fixed-step RK4 or adaptive Dormand-Prince 5(4), the step, and when to stop. |

## Wind tables

A wind table is a plain text file with three columns: height above the ground
in metres, wind speed in metres per second, and the direction the wind blows
from in degrees clockwise from north. Commas, semicolons, tabs or spaces
separate the columns; a first line of titles, empty lines and lines starting
with `#` are skipped.

```text
# balloon sounding, launch site, 06:00
height_m, speed_m_s, from_deg
0,     3.0, 250
500,   7.5, 262
1500, 12.0, 275
5000, 21.0, 290
9000, 34.0, 300
```

Heights must increase, and there can be up to 500 levels. Between levels the
wind is interpolated, turning smoothly through a change of direction; below
the first level and above the last it keeps that level's value. The file is
always in SI units, whichever units the application shows. The table is saved
inside the project, so the file does not have to travel with it.

## Views

**Summary.** Apogee, maximum speed and Mach number, maximum sensed
acceleration, maximum dynamic pressure and distance from the pad at landing,
followed by an event table: liftoff, burnout, apogee, parachute openings and
impact. A vehicle with [boosters](vehicle.md#boosters) adds the burnout and
separation of each, the ignition that follows, and where each one lands.

**Trajectory.** Altitude against ground distance, and the ground track seen
from above. Dashed lines are dropped boosters, from separation to the ground.

<figure markdown>
![Flight of a two-stage vehicle](../assets/screens/flight_staged.png)
<figcaption>The two-stage example: the booster separates at 1.3 km and falls
back near the pad while the vehicle climbs to 10 km.</figcaption>
</figure>

**Histories.** Altitude, Mach number, thrust and drag, and angle of attack
against time. The dashed line marks apogee.

## Exporting a flight

*File → Export flight* writes the last flight in one of two forms.

**CSV** holds every output sample: time, position and velocity in the
east-north-up frame of the pad, Mach number, dynamic pressure, thrust, drag,
mass, angles and rates, with the units in the column titles and all in SI. The
lines at the top that start with `#` repeat the summary values and the event
times. A round-Earth flight adds latitude, longitude and ellipsoidal height.

**KML** is the track for Google Earth and other map viewers: powered ascent,
coast and descent as three lines, with a marker at liftoff, burnout, apogee,
each parachute and landing. A flat-Earth flight is placed at the latitude and
longitude of the Site group, so set them before exporting. Heights are above
the ground under the pad.

## Dispersion

<figure markdown>
![Flight, dispersion view](../assets/screens/flight_dispersion.png)
</figure>

A Monte Carlo study repeats the flight with thrust, Isp, drag coefficient, rail
elevation, fin misalignment and wind drawn from the distributions on the left.
The result is the landing scatter with the circle that holds half of the
landings (CEP) and the 99.7 % covariance ellipse, plus the spread of apogee.

Every case uses the integration settings of the Flight page, so the nominal
case is the single flight. *Processes* above 1 runs the cases in parallel
worker processes; 1 keeps them inside the application. Only flights that reach the ground before the time
limit count as landings; the rest still contribute to the apogee statistics.

With a wind table loaded, the wind of each case is the table itself, with all
its speeds multiplied by one random factor (*Table speed 1-sigma*, as a
fraction) and all its directions turned by one random angle (*Table turn
1-sigma*). The mean wind and random direction inputs are then not used.

!!! note "Reading a dispersion"
    The scatter is only as good as the input distributions. Use measured
    motor-to-motor variation and a wind forecast for the launch day, not the
    defaults, before using an ellipse to set a recovery area.
