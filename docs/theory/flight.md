# Flight dynamics

The vehicle is one rigid body with a varying mass. Its state has fourteen
numbers: position, velocity, an attitude quaternion, body angular rates and the
propellant left on board.

<figure class="figure-svg">
--8<-- "docs/assets/figures/frames.svg"
<figcaption>Body axes and the stability lever arm. A centre of pressure behind the centre of gravity gives a restoring moment.</figcaption>
</figure>

## Equations of motion

$$
\dot{\mathbf r}=\mathbf v,\qquad
\dot{\mathbf v}=\frac{R(q)\,(\mathbf F_T+\mathbf F_A)}{m}+\mathbf g(\mathbf r),
$$

$$
\dot q=\tfrac12\,q\otimes(0,\boldsymbol\omega),\qquad
I\dot{\boldsymbol\omega}=\mathbf M-\boldsymbol\omega\times I\boldsymbol\omega,\qquad
\dot m_p=-\dot m.
$$

$R(q)$ turns body axes into the integration frame. Every stage of the
Runge–Kutta step re-evaluates thrust, aerodynamics, mass, centre of gravity,
inertia and gravity from that stage's own state, so the integrator delivers
the order it promises. Two integrators are available: classical RK4 with a
fixed step, and Dormand–Prince 5(4) with step-size control.

## Frames and gravity

By default the Earth is flat and still, the frame is local east–north–up at
the pad, and gravity falls off as $g_0\,[R_E/(R_E+h)]^2$. For a sounding rocket
that lands a few kilometres away this is accurate to well below the other
uncertainties.

*Round, rotating Earth* integrates in an Earth-centred inertial frame instead.
Gravity includes the $J_2$ oblateness term, the pad sits on the WGS-84
ellipsoid at the given latitude and longitude, and the air moves with the
rotating Earth, so the vehicle feels the correct relative wind and the
Coriolis effect appears without being added by hand. Results are reported back
in the pad's east–north–up axes.

## Mass properties

Structure, engine and tanks are fixed masses at their stations. Propellant
drains from the tank's centre, so the centre of gravity moves forward during
the burn. The moments of inertia are those of a uniform solid cylinder with the
vehicle's length, radius and current mass, which is enough for the slow
attitude motion of a stable rocket.

## Thrust

While propellant remains, thrust acts along the body axis:

$$
F_T=F_\text{vac}-p_a(h)\,A_e,
$$

with mass flow $\dot m=F_\text{vac}/(I_{sp,\text{vac}}g_0)$. For this to
reproduce the engine's thrust at every altitude, $A_e$ has to be the area the
engine model itself multiplies the back pressure with,
$A_e=\eta_{C_F}\,\varepsilon\,A_t$. The desktop application and `ensim run`
pass exactly that (`EngineResult.effective_exit_area`); 4.0.0 passed the
geometric exit area and lost up to 2 % of sea-level thrust for engines with
$\eta_{C_F}<1$. The ambient pressure $p_a$ is taken at the true altitude, pad
elevation included. The vehicle stays on
the pad until thrust exceeds the weight component along the rail; if it never
does, the run stops with the two numbers in the message.

## Aerodynamics

Forces come from the air-relative velocity, including wind, and the US
Standard Atmosphere 1976:

- **Axial drag** $D=\bar q\,A_\text{ref}\,C_D$, plus the drag area of any open
  parachute. $C_D$ is either the constant from the Vehicle page or built up
  from the geometry against Mach and Reynolds number; see [drag](#drag).
- **Normal force** from Barrowman's method: nose and fin normal-force
  derivatives summed to $C_{N\alpha}$, acting at the combined centre of pressure.
  It produces the restoring moment about the centre of gravity,
  $\mathbf M=(\mathbf x_{cg}-\mathbf x_{cp})\times\mathbf F_N$.
- **Fin misalignment** adds a small constant normal force at the fins'
  centre of pressure, a trim moment that bends the trajectory slightly.
- **Pitch and yaw damping.** A surface at distance $x_i-x_{cg}$ from the
  centre of gravity moves sideways at $\omega\,(x_i-x_{cg})$ when the vehicle
  rotates. That changes its angle of attack by $\omega\,(x_i-x_{cg})/V$, and
  the extra normal force acts on the same arm, against the rotation. The
  exhaust adds jet damping: it leaves carrying the sideways speed of the
  nozzle exit at $x_e$. Together

    $$
    M_\text{damp}=-\left[\tfrac12\rho V A_\text{ref}\sum_i C_{N\alpha,i}\,(x_i-x_{cg})^2
    +\dot m\,(x_e-x_{cg})^2\right]\omega ,
    $$

    with the sum over the nose-and-body group and the fin set, each at its own
    centre of pressure (Mandell, Caporaso and Bengen). Roll is not damped, and
    nothing in the model drives it.

## Drag

A vehicle carries one of two drag models.

**Constant.** One $C_D$ at every speed. It suits subsonic flights and
coefficients tuned to a flown trajectory. Near Mach 1 it misses the drag rise,
so a flight that goes transonic comes out too high.

**From geometry.** A component build-up after Barrowman, in the form Niskanen
collected for OpenRocket. All parts refer to the body cross-section
$A_\text{ref}$:

$$
C_D=C_{D,\text{friction}}+C_{D,\text{nose}}+C_{D,\text{fins}}
+\left(1-\frac{A_e}{A_\text{ref}}\right)_{\!\text{burning}}C_{D,\text{base}} .
$$

*Skin friction.* The boundary layer is taken as turbulent from the nose. With
the Reynolds number on the vehicle length, $Re=\rho V L/\mu$ (Sutherland
viscosity), and the roughness height $R_s$ of the finish,

$$
C_f=\max\left[\frac{1}{(1.50\ln Re-5.6)^2},\;0.032\left(\frac{R_s}{L}\right)^{0.2}\right],
$$

with the smooth-wall value held below $Re=10^4$. A painted airframe is
roughness-limited for most of a flight, and friction then no longer falls as
the Reynolds number grows. Compressibility lowers it: by $1-0.1M^2$ below
Mach 0.9, and above Mach 1.1 by $(1+0.15M^2)^{-0.58}$ on a smooth wall or
$(1+0.18M^2)^{-1}$ on a rough one, but never below the smooth-wall result. The
two are blended between Mach 0.9 and 1.1. Body and fins then contribute

$$
C_{D,\text{friction}}=C_f\,
\frac{\left(1+\dfrac{1}{2f_B}\right)A_\text{wet,body}
+\left(1+\dfrac{2t}{\bar c}\right)A_\text{wet,fins}}{A_\text{ref}},
$$

where $f_B$ is the fineness ratio of the vehicle, $t$ the fin thickness and
$\bar c$ its mean aerodynamic chord. The nose surface is integrated along its
profile.

*Nose.* A nose that meets the body smoothly has no pressure drag at low
speed; a cone has $0.8\sin^2\varepsilon$ from its half-angle
$\varepsilon$. Above Mach 1.3 a cone follows

$$
C_{D,\text{nose}}=2.1\sin^2\varepsilon+\frac{0.5\sin\varepsilon}{\sqrt{M^2-1}},
$$

and between Mach 1 and 1.3 a cubic that starts from $\sin\varepsilon$ with
slope $\tfrac{4}{\gamma+1}(1-0.5\sin\varepsilon)$ at Mach 1 and joins the
supersonic curve with its slope. A tangent ogive is given the drag of the cone
of the same length and diameter. Elliptical, parabolic and LD-Haack noses use
Stoney's free-flight measurements at fineness ratio 3, carried to the nose's
own fineness ratio $f_N$ towards the blunt cylinder $C_0$ at $f_N=0$:

$$
C_{D,\text{nose}}=C_0\left(\frac{C_3}{C_0}\right)^{\log_4(f_N+1)},\qquad
C_0=0.85\,\frac{q_\text{stag}}{q}.
$$

Below the first measured Mach number, and below Mach 1 for cones and ogives,
the curve is $aM^b$ above the low-speed value, matched in value and slope.

*Fins.* The leading edge is a cylinder in cross flow, turned by the sweep
angle $\Gamma$ of the leading edge; the trailing edge carries base drag. Per
fin frontal area $N\,t\,s$,

$$
C_{D,\text{LE}}=\cos^2\Gamma\begin{cases}
(1-M^2)^{-0.417}-1 & M<0.9\\
1-1.785\,(M-0.9) & 0.9\le M<1\\
1.214-0.502/M^2+0.1095/M^4 & M\ge 1 ,
\end{cases}
$$

for rounded and airfoil sections; a square edge takes the blunt-cylinder
value $C_0$. The trailing edge adds the full base coefficient for a square
section, half of it for a rounded one and nothing for an airfoil.

*Base.*

$$
C_{D,\text{base}}=\begin{cases}0.12+0.13M^2 & M<1\\ 0.25/M & M\ge 1 .\end{cases}
$$

While the engine burns, the jet fills the part $A_e/A_\text{ref}$ of the
base, and that part of the base drag is removed.

The build-up leaves out launch guides and other protrusions and the change of
axial force with angle of attack, and it treats a boundary layer that is
turbulent everywhere. Expect it within ten to twenty per cent of a measured
curve; the `cd_factor` argument and the drag scatter of the dispersion study
multiply it. For the documentation's sounding rocket it gives 0.44 at Mach
0.3, a peak of 0.79 at Mach 1.05 and 0.50 at Mach 2.

## Wind

Wind is given at 10 m and grows with height as a one-seventh power law up to
1 km, constant above that. The direction is meteorological, the direction the
wind blows from.

A measured profile can replace the power law: a table of speed and direction
against height above the ground. Each level is resolved into east and north
components, and the components are interpolated linearly in height,

$$
\mathbf{w}(h)=\mathbf{w}_i+\frac{h-h_i}{h_{i+1}-h_i}\,(\mathbf{w}_{i+1}-\mathbf{w}_i),
\qquad h_i\le h\le h_{i+1},
$$

so the wind turns smoothly between two levels with different directions and
its speed dips where they oppose each other, as the vector mean does. Outside
the table the nearest level is held. The profile is steady in time and the
same everywhere: there are no gusts and no drift of the sounding with
distance from the pad.

## Launch rail

On the rail the attitude is fixed and the velocity is projected onto the rail
direction after every step. Because that constraint acts between steps, steps on
the rail are limited to a tenth of the normal step. The vehicle leaves the rail
when it has travelled the rail length.

## Events and recovery

Apogee and impact are located inside a step by Hermite interpolation of the
solution, not by stepping until the sign changes, so their times do not depend
on the step size.

Recovery is single or dual deploy. In dual deploy the drogue opens at apogee
and the main at a set height above the pad; with single deploy the main opens
at apogee or at the set height. A canopy does not open instantly: its drag area
grows linearly over the fill time (1 s by default), which keeps the opening
load finite.

<figure class="figure-svg">
--8<-- "docs/assets/figures/timeline.svg"
<figcaption>Flight phases and the events between them.</figcaption>
</figure>

## Stages

The Stages view on the Vehicle page computes ideal delta-v with the rocket
equation and burn times from per-engine thrust, scaled between sea level and
vacuum with the US76 pressure. It is a sizing tool. Staged vehicles are not
flown in six degrees of freedom.

## Sources

- B. L. Stevens, F. L. Lewis and E. N. Johnson, *Aircraft Control and
  Simulation*, 3rd ed., Wiley, 2016.
- P. H. Zipfel, *Modeling and Simulation of Aerospace Vehicle Dynamics*,
  3rd ed., AIAA, 2014.
- J. S. Barrowman and J. A. Barrowman, *The Theoretical Prediction of the
  Center of Pressure*, NARAM-8, 1966.
- G. K. Mandell, G. J. Caporaso and W. P. Bengen, *Topics in Advanced Model
  Rocketry*, MIT Press, 1973 (corrective, aerodynamic damping and jet damping
  moments).
- S. Niskanen, *OpenRocket technical documentation*, 2013 (drag build-up,
  section 3.4 and appendix B), after J. S. Barrowman, *The Practical
  Calculation of the Aerodynamic Characteristics of Slender Finned Vehicles*,
  M.Sc. thesis, Catholic University of America, 1967.
- S. F. Hoerner, *Fluid-Dynamic Drag*, published by the author, 1965
  (roughness heights, cone wave drag, stagnation pressure).
- W. E. Stoney, *Collection of Zero-Lift Drag Data on Bodies of Revolution
  from Free-Flight Investigations*, NASA TR R-100, 1961 (nose pressure drag).
- *U.S. Standard Atmosphere, 1976*, NOAA/NASA/USAF.
- E. B. Jackson et al., *Assessment of Flight Simulation Accuracy and
  Consistency*, NASA/TM-2015-218675.
