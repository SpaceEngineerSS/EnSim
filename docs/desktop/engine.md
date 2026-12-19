# Engine

The Engine page turns an operating point into chamber state and nozzle
performance. `F5` runs it; one point takes about a tenth of a second.

Results always belong to a run, not to the fields. After an input is edited the
header reads *Inputs changed, run again (F5)*, and the studies that build on
the engine (cooling, uncertainty, the nozzle optimiser, the dispersion) decline
to start until it has been run again; the Flight page runs it for you.

<figure markdown>
![Engine, performance view](../assets/screens/engine_performance.png)
</figure>

## Inputs

| Input | Meaning |
|---|---|
| Preset | Loads a reference operating point. Editing any field returns it to *Custom*. |
| Fuel, Oxidizer | Propellants in their storage state. LH2, LCH4 and LOX enter at their boiling points; RP-1, the hydrazines, NTO and HTP as liquids at 298 K. Hover a name for details. *Define…* at the end of each list adds a propellant of your own; see [your own propellants](#your-own-propellants). |
| O/F | Oxidizer-to-fuel **mass** ratio. |
| Chamber pressure | Stagnation pressure at the injector end. |
| Throat area | Sets thrust and mass flow. Isp and c* do not depend on it. |
| Contraction ratio, L* | Chamber geometry: chamber-to-throat area and characteristic length (chamber volume over throat area). They shape the contour, the cooling analysis and the acoustic modes. |
| Area ratio | Nozzle exit-to-throat area, ε. |
| Ambient pressure | Back pressure for the *Operating* column. Vacuum and sea level are always shown as well. |
| Expansion | *Frozen* keeps the chamber composition down the nozzle, the lower bound of performance. *Shifting* keeps the gas in chemical equilibrium, the upper bound, and takes a little longer. See [nozzle expansion](../theory/nozzle.md). |
| Divergence half-angle | Momentum thrust is multiplied by (1 + cos α) / 2. Set 0 for an ideal contoured nozzle. |
| c* and Cf efficiency | Multipliers on the ideal characteristic velocity and thrust coefficient. Typical values are 0.95-0.99. |

## Your own propellants

*Define…* in the fuel or oxidizer list opens a small form:

| Field | Meaning |
|---|---|
| Key | The short name shown in lists and written to files, such as `IPA`. |
| Formula | One mole of the propellant, from C, H, N and O: `C3H8O`. Counts may be fractional. |
| Enthalpy | Of that mole as loaded, in kJ/mol, on the scale where the elements at 298.15 K are zero. For a liquid stored at room temperature this is its standard enthalpy of formation. For a colder liquid, subtract the heat needed to bring it to 298 K. |
| Stored at | The temperature the enthalpy belongs to. |

The form shows the molar mass and the enthalpy per kilogram once the entry is
valid. The propellant then appears in the list for this session and is saved
inside every project that burns it. Choosing *Define…* while one of your own
is selected opens it for editing.

A blend is entered as one mole of the mixture. For 75 % ethanol and 25 % water
by mass the mole fraction of ethanol is 0.540, so the formula is
`C1.0797H4.1594O` and the enthalpy
0.540 × (−277.51) + 0.460 × (−285.83) = −281.34 kJ/mol.

Other elements are refused: the product species in the database cover
carbon, hydrogen, nitrogen and oxygen, and an equilibrium without the right
products would be wrong without saying so. Cooling uses the coolant table,
so a fuel of your own needs a coolant chosen by hand.

## Views

**Performance.** Vacuum and sea-level Isp, vacuum thrust, c*, chamber
temperature and mass flow. The plot follows pressure, temperature and Mach
number along the actual wall contour, from the injector face (left) to the
exit. The table lists the three back-pressure cases side by side; when the
operating point is strongly over-expanded (exit-to-ambient pressure below 0.4)
a note warns that the real nozzle would separate.

**Nozzle.** The wall contour: a cylindrical chamber sized from L*, a 30°
convergence with a 1.5 R<sub>t</sub> throat arc, and an 80 % Rao bell.
*Export contour* writes the coordinates as CSV or the surface of revolution as
an STL mesh. *3D view* opens an interactive model coloured by Mach number,
temperature or pressure (needs PyVista and OpenGL).

**Composition.** Mole fractions in the chamber on a logarithmic scale, down to
10<sup>-4</sup>.

**Altitude.** Thrust and Isp through the US Standard Atmosphere up to 80 km,
with the matched-expansion altitude marked and the band where flow separation
is likely shaded.

**Cooling.** Regenerative cooling of the current contour; see below.

**Stability.** Longitudinal, tangential and radial acoustic modes of the
chamber and an estimate of the feed-system (chug) frequency.

## Cooling

<figure markdown>
![Engine, cooling view](../assets/screens/engine_cooling.png)
</figure>

The coolant defaults to the fuel when it is in the coolant table. The channel
count defaults to as many channels as fit around the throat at the given width
and land. The jacket is the full chamber and nozzle length.

Read the result from left to right: peak hot-wall temperature, its margin to
the melting point of the chosen alloy, peak heat flux, coolant temperature
rise and pressure drop, and the coolant Reynolds number. A Reynolds number
below 2300 means laminar coolant flow, which removes heat poorly; small engines
need fewer, narrower channels than their size suggests. Below a few kilonewtons
the fuel flow is often too small to cool the chamber at all, which is why small
engines are usually film-cooled or ablative. The view above is the 100 bar
methalox example with 2 × 5 mm channels. The Reynolds number shown is the
lowest along the channel, which is at the cold inlet.

The coolant's properties follow its temperature and pressure along the
channel. Methane and hydrogen thin several times over as they warm, so they
need far more channel area than their liquid density suggests, and the
default channels are too small for a large engine. There is no result, and
the page says why, when the coolant would lose more pressure than it enters
with, reach the speed of sound in the channels, or boil. The remedies are in
the message: larger channels, a higher inlet pressure or more flow.

!!! warning "What the cooling model leaves out"
    There is no boiling, heat transfer near the critical point is not
    corrected, and wall conduction is one-dimensional. Hydrazine and MMH keep
    constant properties. Treat the result as a sizing estimate.
    [Theory](../theory/cooling.md) has the details.
