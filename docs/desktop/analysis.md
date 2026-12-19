# Analysis

The Analysis page collects the studies that run many engine or vehicle
evaluations. Each tab has its own inputs and its own run button.

## Sweep

<figure markdown>
![Analysis, sweep view](../assets/screens/analysis_sweep.png)
</figure>

Vary O/F, chamber pressure or area ratio over a range; everything else comes
from the Engine page. The chamber equilibrium is solved again at every point,
so an O/F sweep shows the real shift of temperature and molar mass. The dashed
line marks the point of highest vacuum Isp.

## Optimise

Four problems behind one selector:

- **Nozzle area ratio** for a weighted mix of vacuum and lower-altitude thrust
  coefficient. It uses the Engine page's model: the chamber of the last run,
  the frozen nozzle and the efficiencies, expanded to each trial area ratio.
  The nozzle is assumed to flow full, so the result line warns when the exit
  pressure falls below 0.4 of the ambient pressure, where a real nozzle is
  likely to separate.
- **Engine design point**: the lowest chamber pressure and the O/F that reach
  a target vacuum Isp, and the throat area that then gives the target thrust.
  If the Isp is out of reach inside the bounds, the result says so and gives
  the best the bounds allow.
- **Stage propellant split** that maximises ideal delta-v for a fixed total
  propellant mass.
- **Gravity-turn ascent**: kick altitude, kick angle and pitch rate that bring
  a point-mass vehicle to a burnout altitude and flight path angle under a
  dynamic-pressure limit. Thrust is constant and all propellant is burned, so
  the burnout speed follows from the vehicle and is reported, not targeted.
  Altitude and angle cannot be chosen freely for a given vehicle; when a
  target or the limit is out of reach, the result line names it and the table
  shows the closest trajectory.

The line above the table states what was reached. The table lists the optimum
in the selected units; the plot shows how the objective converged.

## Uncertainty

Samples chamber pressure, throat area, O/F and the two efficiencies around the
last engine run and propagates them through the same model as the Engine
page, at that run's ambient pressure. Thrust and Isp histograms, means and
standard deviations follow; with a minimum thrust set, the share of samples
above it is reported as reliability. The line under the metrics repeats the
nominal values and states how closely the interpolation of the chemistry
matched direct solutions; [Uncertainty](../theory/uncertainty.md) explains the
method.

## MOC contour

<figure markdown>
![Analysis, MOC view](../assets/screens/analysis_moc.png)
</figure>

A minimum-length nozzle by the method of characteristics, for a given exit Mach
number and gamma (*Use engine exit Mach and gamma* fills them from the last
run). The contour is planar and two-dimensional: a design aid for studying the
expansion fan, not the axisymmetric bell the Engine page uses. Export the wall
as CSV or the characteristic net as VTK.

## Compare

*Pin current result* stores the last engine result under a label. With two or
more pinned, the table and the bar chart put them side by side.
