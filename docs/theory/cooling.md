# Regenerative cooling

The cooling study answers an early design question: with these channels and
this much coolant, how hot does the wall run, and how much pressure does the
coolant lose? It is one-dimensional and steady, and meant for sizing channels.
It is not a thermal certification of a chamber.

<figure class="figure-svg">
--8<-- "docs/assets/figures/cooling.svg"
<figcaption>One station of the wall. Heat crosses three resistances in series; the coolant warms as it moves from station to station.</figcaption>
</figure>

## Along the wall

The wall is the chamber contour from the last engine run, divided into
stations. At each station the local area ratio gives a Mach number from the
one-dimensional relation with the chamber $\gamma_f$, subsonic upstream of the
throat and supersonic downstream. This is simpler than the variable-$c_p$
expansion behind the performance numbers. The two agree to better than 0.1 %
at the throat, where the heat flux peaks, and drift apart toward the exit: for
the methane example, at its area ratio of 35, the cooling model's static
temperature is 1352 K against 1210 K from the frozen expansion, and its Mach
number 4.12 against 4.23. The recovery temperature that drives the heat flux
moves by less than 2 % for that difference in Mach number, well inside the
uncertainty of the Bartz correlation. The gas drives heat into the wall at its
recovery temperature,

$$
T_{aw}=T\left(1+r\,\frac{\gamma-1}{2}M^2\right),\qquad r=Pr^{1/3},
$$

which sits just below the chamber temperature everywhere.

## Gas side: Bartz

$$
h_g=\frac{0.026}{D_t^{0.2}}\left(\frac{\mu^{0.2}c_p}{Pr^{0.6}}\right)
\left(\frac{p_c}{c^*}\right)^{0.8}\left(\frac{D_t}{R_c}\right)^{0.1}
\left(\frac{A_t}{A}\right)^{0.9}\sigma
$$

with the property correction

$$
\sigma=\left[\frac12\frac{T_{wg}}{T_c}\left(1+\frac{\gamma-1}{2}M^2\right)+\frac12\right]^{-0.68}
\left(1+\frac{\gamma-1}{2}M^2\right)^{-0.12}.
$$

$R_c$ is the throat radius of curvature, $1.5R_t$ for the EnSim contour. The
transport properties are the estimates Bartz recommends when nothing better is
known: Eucken's Prandtl number $Pr=4\gamma/(9\gamma-5)$ and
$\mu=1.184\times10^{-7}M^{0.5}T_c^{0.6}$ Pa·s with $M$ in g/mol. Both can be
supplied directly through the library.

$\sigma$ depends on the wall temperature, which depends on the heat flux, which
depends on $h_g$. Each station therefore iterates until the gas-side wall
temperature changes by less than 0.01 K; it stops with an error after 50 passes
rather than returning an unconverged number.

## Coolant side: Gnielinski

Density, heat capacity, conductivity and viscosity are those of the coolant at
its own temperature and pressure at each station; see
[coolant properties](#coolant-properties). The hydraulic diameter comes from
the channel width and height, and

$$
Nu=\frac{(f/8)(Re-1000)Pr}{1+12.7\sqrt{f/8}\,(Pr^{2/3}-1)},\qquad f=(0.79\ln Re-1.64)^{-2}
$$

for $Re\ge3000$. Below 2300 the flow is laminar and $Nu=3.66$; in between the
two are blended linearly. Laminar coolant is almost always a design error: the
coefficient drops by an order of magnitude and the wall overheats. The desktop
study warns when it happens, and its default channel count is as many channels
as fit around the throat at the chosen width and land, which keeps the flow
turbulent for engines of any size.

Pressure loss uses the smooth-channel Darcy factor
$f=[-1.8\log_{10}(6.9/Re)]^{-2}$ (Haaland) and $64/Re$ in laminar flow.

## Wall and coolant march

The three resistances add:

$$
q=\frac{T_{aw}-T_{cool}}{1/h_g+t_w/k+1/h_c}.
$$

The gas-side and coolant-side wall temperatures follow from $q$. Moving to the
next station, the coolant absorbs $q$ over the wetted perimeter and the station
length. What is carried along the channel is its enthalpy, and the temperature
follows from it at the local pressure:

$$
\Delta h_{cool}=\frac{q\,\pi D\,\Delta x}{\dot m_c},\qquad T_{cool}=T(h_{cool},\,p_{cool}).
$$

That keeps the energy balance exact where the heat capacity changes quickly,
as it does near the critical point. The pressure falls by friction and,
because a coolant that warms expands and speeds up, by its acceleration:

$$
\Delta p=-f\,\frac{\Delta x}{D_h}\,\frac{\rho v^2}{2}-G^2\,\Delta\!\left(\frac1\rho\right),\qquad G=\frac{\dot m_c}{A}.
$$

For liquid hydrogen or methane the second term and the growth of $v$ in the
first are several times the loss a constant density would give. The coolant
can enter at the exit and run toward the injector (the usual arrangement) or
the other way.

## Coolant properties

Liquid hydrogen, liquid oxygen, liquid methane and water have tables of
density, heat capacity, conductivity, viscosity, enthalpy and speed of sound
against temperature and pressure, from 0.5 to 600 bar. They are generated from
the reference equations of state and transport correlations collected in
CoolProp, by `scripts/generate_coolant_tables.py`; EnSim does not need
CoolProp to run. Values between the tabulated points are linear in temperature
and in the logarithm of pressure, which reproduces the equations to 0.2 % or
better in the median and to about 2 % in 99 of 100 states away from the
critical point. Close to the critical point no table of this size is accurate,
and neither is the Gnielinski correlation.

RP-1 is a mixture without an open reference equation of state. Its table is
n-dodecane, the usual single-component surrogate, with each property scaled
to equal RP-1's at 293 K and one atmosphere. RP-1 therefore changes with
temperature and pressure as n-dodecane does, and has n-dodecane's critical
point (658 K, 18.2 bar). Hydrazine and MMH have no table and keep constant
properties at 293 K.

Below its critical pressure a coolant can boil. The tables hold the liquid
only, and the analysis stops with a message when the bulk of the coolant
reaches its boiling point, because what follows is two-phase flow, which is
not modelled. A channel wall hotter than the boiling point, with the bulk
still below it, is reported as a warning. The analysis also stops when the
coolant reaches the speed of sound in the channels, and warns above Mach 0.3,
where the pressure loss of an incompressible flow no longer holds.

`CoolingSystemDesign(property_model="constant")` keeps the properties at their
single values for every coolant, which is what versions before 4.2 did.

## Reading the result

*Melt margin* is the difference between the material's melting point and
the hottest gas-side wall temperature. *Margin to critical temperature* compares
the coolant with its critical temperature. Both are temperature differences
for orientation. They are not safety factors: the wall loses strength long
before it melts, and near the critical point of the coolant both the property
tables and the heat-transfer correlation are at their weakest.

## Not modelled

Boiling, the change of properties between the bulk of the coolant and the
channel wall, the deterioration of heat transfer near the pseudo-critical
temperature, compressibility of the coolant flow, film cooling, rough or ribbed
channels, curvature effects on the coolant side, manifold maldistribution,
coking, axial conduction in the wall, radiation, and thermal stress.

## Sources

- D. R. Bartz, "A Simple Equation for Rapid Estimation of Rocket Nozzle
  Convective Heat Transfer Coefficients", *Jet Propulsion* 27(1), 1957.
- V. Gnielinski, "New Equations for Heat and Mass Transfer in Turbulent Pipe
  and Channel Flow", *International Chemical Engineering* 16, 1976.
- T. D. Smith, *A Comparison of Techniques for Predicting Local Heat-Transfer
  Coefficients for Rocket Engines*, NASA TM X-71817, 1975.
- Huzel and Huang, *Modern Engineering for Design of Liquid-Propellant Rocket
  Engines*, AIAA, 1992, chapter 4.
- I. H. Bell, J. Wronski, S. Quoilin and V. Lemort, "Pure and Pseudo-pure
  Fluid Thermophysical Property Evaluation and the Open-Source Thermophysical
  Property Library CoolProp", *Industrial & Engineering Chemistry Research*
  53(6), 2014 (source of the coolant tables, with the equations of state it
  implements for parahydrogen, oxygen, methane, water and n-dodecane).
