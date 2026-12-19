# Vehicle

The Vehicle page describes the airframe that the Flight page flies, and has a
separate calculator for multi-stage launch vehicles.

<figure markdown>
![Vehicle, design view](../assets/screens/vehicle_design.png)
</figure>

## Design

The drawing updates as you type. Circles mark the centre of gravity with full
tanks, with empty tanks, and the centre of pressure.

| Input | Notes |
|---|---|
| Nose | Shape (conical, tangent ogive, elliptical, parabolic, LD-Haack), length and mass. The nose diameter follows the body. |
| Body | Length, diameter and mass. |
| Drag | *Constant* flies one axial drag coefficient at every speed. *From geometry* builds the drag up from skin friction, nose, fins and base against Mach and Reynolds number, using the surface finish; see [drag](#drag). |
| Fins | Count, root and tip chord, span, leading-edge sweep, thickness, the shape of the edges and the mass of the whole set. Thickness and edges only enter the geometry drag model. |
| Propulsion | Dry mass of engine and tanks, tank length and propellant mass. The propellant is split into fuel and oxidizer at the engine's O/F. |
| Recovery | Main parachute diameter and drag coefficient, and with dual deployment a drogue that opens at apogee while the main waits for a set altitude. |

**Static margin** is the distance from CG to CP in body diameters (calibres),
for full and empty tanks. Between 1 and 2 calibres is a common target. Below 1
the rocket may not recover from a gust; well above 2 it turns strongly into the
wind. **Thrust / weight** uses the sea-level thrust of the last engine run, and
**burn time** the propellant mass over the engine mass flow.

The centre of pressure comes from the Barrowman equations, which hold for
small angles of attack at subsonic speed.

## Drag

<figure markdown>
![Vehicle, drag view](../assets/screens/vehicle_drag.png)
</figure>

The Drag tab plots the drag coefficient the flight will use against Mach
number at sea level. With the geometry model it shows each source, the total
while coasting and, once the engine has run, the total while burning, when the
jet fills part of the base. The numbers above the plot are the coefficient at
Mach 0.3, the transonic peak and where it lies, and the value at Mach 2.

Use the geometry model for any flight that passes about Mach 0.8: a constant
coefficient has no transonic drag rise and gives too much altitude. Keep the
constant model when you have a coefficient fitted to a flown trajectory of a
subsonic vehicle. The [method](../theory/flight.md#drag) leaves out launch
guides and other protrusions.

Projects made before 4.1 keep the constant model until you change it.

## Stages

<figure markdown>
![Vehicle, stages view](../assets/screens/vehicle_stages.png)
</figure>

Each row is a stage, bottom first: dry and propellant mass, number of engines,
vacuum thrust **per engine**, and sea-level and vacuum Isp. The breakdown gives
each stage's ideal delta-v, burn time, thrust-to-weight at ignition and mass
ratio; the bar shows the total against orbital velocity.

This is the rocket equation only. Gravity, drag and steering losses for a
launch to low Earth orbit are typically 1.5-2 km/s, which is why the second
reference line sits at 9.4 km/s.
