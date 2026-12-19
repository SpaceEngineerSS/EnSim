# First session

The first time EnSim starts it opens an example project, a small kerolox
sounding rocket, so that every page has something to show.

<figure markdown>
![The Engine page after a run](../assets/screens/engine_performance.png)
<figcaption>Engine page. Inputs on the left, results on the right, the
navigation rail at the far left.</figcaption>
</figure>

## The layout

- **Navigation rail.** Five pages: Engine, Vehicle, Flight, Analysis and Log.
  `Ctrl+1` to `Ctrl+5` jump between them.
- **Inputs.** Each page keeps its own inputs on the left. Values are stored in
  the project as soon as you leave a field.
- **Run.** The orange button at the bottom of the inputs, or `F5`, runs the
  page's main calculation. `Esc` cancels whatever is running.
- **Header.** Project name, a one-line summary of the last engine result and
  how long it took.
- **Status line.** Messages, and a thin progress line while something runs.

Calculations never block the window: you can switch pages, resize, or start
something else while a Monte Carlo study is running.

## Five minutes with the example

1. On **Engine**, press `F5`. The metrics fill in and the plots show pressure,
   temperature and Mach number along the wall contour.
2. Change *Chamber pressure* to 30 bar and run again. *Analysis → Compare*
   can pin both results side by side.
3. Open **Vehicle**. The drawing shows the centre of gravity with full and
   empty tanks and the centre of pressure. A static margin between 1 and 2
   calibres is a comfortable target.
4. Open **Flight** and press `F5`. With the example's 4 m/s westerly wind the
   rocket weathercocks to the west on the way up and drifts back east under
   its parachutes.
5. In **Flight → Dispersion**, run 100 cases to see where the rocket might land.

## Units and appearance

*View* switches between SI and US customary units, and between the dark and
light palettes. Values in the project are always stored in SI, so switching
units never changes a design. *View → Reduce motion* turns off the short
transitions.

## Files

Projects are `.ensim` files (plain JSON, see [project files](../library/project-files.md)).
*Edit → Undo* (Ctrl+Z) takes back the last change to an input of the project
and shows the page it was on; *Redo* is Ctrl+Y. The history covers the engine,
vehicle, recovery and site inputs since the project was opened, not the
settings of an analysis.

While a project has unsaved changes, EnSim keeps a copy of it and refreshes
the copy every 15 seconds. If the application or the computer stops without a
clean exit, the next start offers to restore that work. Saving, or closing
normally, removes the copy.
*File → Export report* writes the session as a web page or a PDF with its
figures, or as Markdown with text and tables only; *Export results as JSON*
writes every number the session computed. *Export flight* writes the time
histories of the last flight as CSV, or its track as KML. Right-click any plot to save it as
PNG or SVG, or to export its data as CSV.
