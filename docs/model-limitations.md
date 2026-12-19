# Model limitations

EnSim is built for the conceptual and preliminary stages of a design: comparing
propellants, sizing a chamber and its channels, checking that a sounding rocket
is stable and roughly where it will land. This page lists what the models leave
out, so you know when a result needs a better tool or a test.

A converged answer is not a safe design.

## Thermochemistry

- Ideal-gas products. No condensed phases (soot, metal oxides, liquid water),
  no ions. Very fuel-rich mixtures still solve, down to chamber temperatures of
  a few hundred kelvin, but a real kerosene mixture there would be full of
  soot and a real hydrogen mixture would condense its steam; below about
  600 K read the numbers as a gas-only idealisation.
- Only species in the packaged NASA Glenn set can form. That covers the C, H, O,
  N chemistry of the listed propellants.
- The chamber reaches equilibrium. Injector mixing, atomisation and
  finite-rate combustion are summarised by the c\* efficiency you enter.
- Reactant enthalpies are fixed at the storage temperatures in the propellant
  table. A propellant conditioned to another temperature can be entered
  through the library with its own enthalpy.
- The real-gas departure functions in `thermodynamics` (Pitzer, Redlich–Kwong)
  are single-phase gas corrections for feed-system estimates, not a property
  package for liquids near their critical point.

## Nozzle

- One-dimensional, steady, adiabatic and attached flow.
- The composition is either frozen at the chamber or in shifting equilibrium,
  the lower and the upper bound. For hot mixtures they differ by five to
  eight per cent of Isp. There are no reaction rates, so the model does not
  say where between the two an engine lies; large high-pressure engines run
  close to the shifting value.
- Shifting equilibrium considers gases only: no soot from a very fuel-rich
  hydrocarbon and no condensed water at a very cold exit, and it stops at an
  exit temperature of 200 K.
- Losses are the conical divergence factor and the two efficiencies. Boundary
  layer, two-phase flow, erosion and kinetic losses are not computed.
- No flow separation model. An over-expanded nozzle is reported with
  attached-flow thrust and a warning below $p_e/p_a=0.4$.
- The drawn bell uses fixed entry and exit angles; it is not an optimised Rao
  contour. The MOC tool is planar, sharp-cornered and inviscid.

## Cooling

- Steady, one-dimensional, single-phase coolant. Its properties follow the
  bulk temperature and pressure from tables for hydrogen, oxygen, methane and
  water; RP-1 uses n-dodecane scaled to RP-1 at room temperature, and
  hydrazine and MMH are constant. The tables are least accurate near the
  critical point, and the difference between bulk and wall properties is
  ignored.
- Bartz and Gnielinski are correlations; Bartz in particular can be off by tens
  of percent away from the throat. The gas transport properties are estimates
  unless supplied.
- Not modelled: film cooling, boiling (the analysis stops at the boiling
  point), deteriorated heat transfer near the pseudo-critical temperature,
  compressible coolant flow (it stops at Mach 1 and warns above 0.3), rough
  channels, coking, axial conduction, radiation, and thermal or mechanical
  stress. *Melt margin* is not a structural allowable.

## Combustion stability

- Mode frequencies of an ideal cylinder at the chamber sound speed.
- No growth prediction without driving and damping rates from elsewhere.
- Chug is a lumped single-frequency estimate.

## Flight

- One rigid body: no flexible modes, propellant slosh, roll from canted fins, or
  guidance and control.
- Drag is either a constant coefficient or a semi-empirical build-up from the
  geometry against Mach and Reynolds number. The build-up assumes a turbulent
  boundary layer everywhere, gives a tangent ogive the wave drag of the cone
  of the same proportions, leaves out launch guides and protrusions, and does
  not change the axial force with angle of attack. It is an estimate, good to
  some ten to twenty per cent, and not a substitute for a measured curve.
- Barrowman normal force and centre of pressure, valid at small angles of
  attack. Pitch and yaw damping use the same subsonic normal-force
  derivatives; roll is neither driven nor damped.
- Moments of inertia of a uniform cylinder.
- US Standard Atmosphere 1976 up to 86 km. Above, the temperature is held and
  pressure decays exponentially from the 86 km value, which keeps drag
  continuous but is not a model of the thermosphere. `get_atmosphere` marks
  such states with `within_model = False`.
- Wind is steady: a power-law profile up to 1 km, or a table of speed and
  direction against height loaded from a file. No gusts and no turbulence, and
  the same profile applies at any distance from the pad.
- Staged vehicles are serial stages of one diameter. Stages of a different
  diameter, strap-on boosters, interstages and hot staging are not modelled,
  separation gives no impulse, and the fins of one stage do not disturb the
  flow on the next.
- A dropped booster falls as a point mass with a fixed drag area. The default
  is a tumbling cylinder; how a real booster falls depends on whether it
  tumbles, and its landing point is uncertain by more than the wind alone
  would suggest.

## Uncertainty and optimisation

- Inputs are independent. Correlated scatter is not represented.
- The engine uncertainty study interpolates the full engine model in mixture
  ratio and chamber pressure. The interpolation error is checked on every run
  and reported; scatter above 15 % in either is refused.
- Optimisers search the objective they are given. They know nothing about
  manufacturability, stability, structures or range safety.

## Using results

Use EnSim to rank options, find trends and size first iterations. Before
hardware is built or flown, check the decisive numbers with an independent
method, add margin for what this page lists, and have a qualified person
review the result.
