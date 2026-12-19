# Changelog

This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [4.3.0] - 2026-12-19

### Desktop

- The interface in nineteen languages: English, Czech, German, Greek,
  Spanish, French, Indonesian, Italian, Dutch, Polish, Brazilian Portuguese,
  Swedish, Turkish, Vietnamese, Russian, Ukrainian, Japanese, Korean and
  Simplified Chinese. EnSim starts in the language of the operating system
  when it has it; *View → Language* chooses another, from the next start.
  Menus, forms, tooltips, messages, plots and the HTML and PDF reports are
  translated. Units, symbols, propellant names and numbers are the same in
  every language, and numbers keep the decimal point. Project files and
  exports do not depend on the language.
- The translations were written with a language model against one glossary
  per language and have not been reviewed by native-speaking engineers yet.
  Corrections are welcome: a language is one JSON file, described on the
  Languages page of the documentation.
- Plots use a system typeface for Chinese, Japanese and Korean, which IBM
  Plex does not cover.

### Library

- No change in behaviour. The library, the command line and their messages
  stay in English.

## [4.2.0] - 2026-12-19

### Physics

- Shifting-equilibrium nozzle. The engine can now keep the gas in chemical
  equilibrium while it expands, the upper bound of performance, next to the
  frozen expansion that is the lower one. For the reference cases it is 5 to
  8 % higher in Isp and agrees with NASA CEA's equilibrium rocket problem to
  0.03 % or better. Choose *Expansion: Shifting* on the Engine page,
  `nozzle_flow="shifting"` in `EngineInputs`, or `ensim engine --nozzle
  shifting`. The default stays frozen, so existing results do not change.
  The Composition view marks where each species ends up at the exit, and
  results carry `exit_composition`.

- Staged vehicles in the 6-DOF flight. A vehicle can carry boosters below it:
  stages of the same diameter with their own fins, tanks and engine, which
  fire first and are dropped. The stack has its own mass, centre of gravity,
  Barrowman centre of pressure from every fin set, pitch damping and drag
  build-up; burnout, separation and ignition fall between integration steps;
  each dropped booster is followed to the ground as a point mass. In a
  drag-free vertical flight the speed at the last burnout matches the rocket
  equation to 0.02 %. Single-stage flights are unchanged to the last bit.

- Coolant properties follow temperature and pressure. Regenerative cooling
  now takes density, heat capacity, conductivity and viscosity from tables
  for hydrogen, oxygen, methane and water, generated from reference equations
  of state, and for RP-1 from n-dodecane scaled to RP-1 at room temperature.
  The coolant's enthalpy is carried along the channel, so the energy balance
  holds where the heat capacity changes quickly, and the pressure loss
  includes the acceleration of a coolant that expands. Cooling results change,
  most for hydrogen and methane, whose pressure loss was several times too
  low. The analysis stops with a message when the coolant would boil or reach
  the speed of sound. `property_model="constant"` gives the old behaviour.

### Fixed

- Liquid oxygen as a coolant had the heat capacity of the gas, 920 J/(kg K),
  in place of the liquid's 1699 J/(kg K), so its temperature rise was almost
  twice too large.

### Added

- Desktop: a Boosters tab on the Vehicle page to add, edit and remove
  boosters, with the liftoff mass, thrust to weight and static margin of the
  vehicle on the pad. The drawing shows the whole stack, the Flight page lists
  the stage events and draws the fall of each booster, and reports, the CSV
  and KML exports and dispersion studies include the stages. The delta-v
  calculator that was called Stages is now the Delta-v tab.
- Library: `Booster` in `ensim.core.rocket`, `boosters=` in
  `simulate_flight_6dof`, `stage_events` and `spent_stages` in the result,
  and `stack_stability_margin` and `calculate_stack_cp` in `ensim.core.aero`.
- Project files: an optional `boosters` list. Files without it are untouched,
  and versions before 4.2 open a staged file as the vehicle alone.
- `ensim run --flight` reports stage events and booster landings.
- Example project `two_stage_sounding_rocket.ensim`.

### Documentation

- The nozzle pages said the frozen expansion is one or two per cent below the
  real value. That understated it: frozen from the chamber is the lower
  bound, five to eight per cent under shifting equilibrium for hot mixtures.

## [4.1.0] - 2026-12-19

Flight physics and the working tools around a project. Projects and scripts
from 4.0 run unchanged. Flights in wind come out slightly different because of
the damping moments; everything else changes only when the new options are
chosen.

### Physics

- Drag from the geometry. A vehicle can now build its drag coefficient up
  from skin friction, nose pressure and wave drag, fin edges and base drag,
  against Mach and Reynolds number, after Barrowman and Niskanen with
  Stoney's nose data. The transonic drag rise that the constant coefficient
  lacks lowers the apogee of a flight through Mach 1, by about a seventh in the
  flights tried. Choose *From geometry* under Drag on the Vehicle page, or set
  `rocket.drag_model = "geometry"`; existing projects and scripts keep the
  constant coefficient. The Vehicle page has a Drag tab with the curve and
  its parts, and new inputs for surface finish, fin thickness and fin edges.
  The kerolox sounding rocket example now uses the geometry model: its apogee
  is 5564 m, where the constant coefficient gave 6542 m.
- Pitch and yaw damping in the flight model: the aerodynamic damping moment
  from the Barrowman normal-force derivatives of body and fins, and jet
  damping while the engine burns. Oscillations after rail exit and after gusts
  die out faster, and a rocket leaving the rail into a crosswind turns into it
  more slowly: the documentation's sounding-rocket example in a 4 m/s wind
  reaches about 2 % more altitude. A vertical flight in still air is
  unchanged. `simulate_flight_6dof(..., pitch_damping=False)` gives the 4.0
  behaviour.

### Added

- Wind tables. The Flight page loads a measured or forecast profile (height,
  speed, direction) from a text or CSV file, and the flight uses it in place
  of the surface wind and its power law. The table is stored in the project
  (`environment.wind_profile`), `ensim run --flight` flies it, and the
  dispersion study scatters it with one speed factor and one turn per flight.
  In the library: `ensim.core.wind.WindProfile` and
  `simulate_flight_6dof(..., wind_profile=...)`.

- Propellants of your own. *Define…* in the fuel and oxidizer lists of the
  Engine page takes a key, a formula from C, H, N and O, an enthalpy and a
  storage temperature, checks them, and adds the propellant to the list. A
  project stores the definitions it uses. In the library:
  `custom_propellant` and `register_propellant` in `ensim.core.propellants`.
- Undo and redo for the inputs of a project (Ctrl+Z, Ctrl+Y), across the
  engine, vehicle, recovery and site pages. Quick steps of one field count as
  one change.
- Recovery of unsaved work. Unsaved changes are copied aside every 15 seconds,
  and after a crash or a power cut the next start offers to restore them.
  Project files are now replaced in one step when saving, so an interrupted
  save cannot leave half a file.
- Reports with figures. *File → Export report* now writes a self-contained
  web page or an A4 PDF with the nozzle, the vehicle, the drag curve, the
  trajectory, the time histories and the dispersion, next to the tables. The
  report also gained a vehicle section, the launch conditions and the flight
  events. Markdown stays available for text and tables only. Reports are in
  SI units and in the light palette, whatever the window shows.
- Flight export. *File → Export flight* writes the time histories of the
  last flight as CSV, or its track as KML with the events marked, for Google
  Earth and other map viewers. `ensim run --flight --trajectory FILE` does the
  same from the command line, and `ensim.core.flight_export` from Python. The
  site latitude and longitude can now be set without the round-Earth model,
  to place the track.

## [4.0.1] - 2026-12-19

Corrections found by checking every result of the application against the
other places the same number appears. Projects and scripts from 4.0.0 run
unchanged; some results move slightly, as listed.

### Results that change

- **Flight thrust at altitude.** The flight subtracted back pressure times
  the geometric exit area, the engine model back pressure times
  `eta_cf * exit area`. Sea-level thrust in a flight was 0.5 % (kerolox
  example) to 1.8 % (hydrogen example) below the Engine page. Both now use
  `EngineResult.effective_exit_area`; the apogee of the documentation's
  sounding-rocket example rises from 6112 m to 6145 m (6146 m with the
  burnout correction below).
- **Burnout in fixed-step flights.** The last stage of the last powered
  Runge-Kutta step was evaluated at the burnout instant, saw a dead engine,
  and dropped a sixth of that step's impulse and propellant. With a 0.02 s
  step and a 1.5 kN engine on a 9 kg rocket that was 0.4 m/s of burnout
  speed. The integrator now switches the engine off between steps; the
  propellant burned is exact and fixed and adaptive steps agree to 1 mm/s.
  Long, gentle burns barely notice (the kerolox example gains 0.5 m of
  apogee); short, hard ones gain about a tenth of a percent of burnout speed.
- **Site altitude.** With the flat-Earth model the pad was always at sea
  level, whatever *Site altitude* said. Air density, ambient pressure and
  gravity now start from the site in both Earth models.
- **`ensim run --flight`** ignored the project's azimuth, site altitude,
  latitude, longitude and Earth model. It now flies exactly what the desktop
  application flies (`ensim.core.project_manager.flight_arguments`).
- **Uncertainty tab.** It propagated the constant-gamma ideal relations
  without the efficiencies, so its nominal thrust and Isp were 3 to 9 % away
  from the Engine page. It now runs on the engine model itself
  (`propagate_engine_uncertainty`): mixture ratio, chamber pressure, throat
  area and both efficiencies scatter, results are at the engine's ambient
  pressure, and zero scatter returns the Engine page's numbers exactly.
- **Nozzle area-ratio optimiser** in the application uses the engine model
  (frozen nozzle, divergence loss, `eta_cf`) through the new
  `optimize_expansion_ratio`, and says when the optimum would separate.
- **Dispersion** flew every case with a fixed 0.02 s step. It now uses the
  step and integrator chosen on the Flight page.

### Fixed

- Cool, fuel-rich chambers (below about 900 K, for instance LH2/LOX at
  O/F 0.5 to 0.8) failed with "no root in the thermodynamic range". Trace
  radicals were held above a mole fraction of 1e-35, which no equilibrium at
  those temperatures satisfies. Results above 900 K are unchanged. A sweep of
  840 operating points over every propellant pair (O/F 0.5 to 12, 2 to
  250 bar) now solves without a failure.
- Editing an engine input left the old result in place, and the flight,
  cooling, uncertainty and optimisation studies went on using it without a
  word. The header now says *Inputs changed, run again (F5)*, those studies
  wait for a new run, the Flight page starts one itself, and reports and JSON
  exports state when their engine results predate the inputs.
- Project files are checked when opened. Text in a numeric field, NaN, a
  negative mass or an impossible ratio is refused with the name of the field
  and never reaches a solver as a `TypeError`.
- Gravity-turn optimiser: the search started from one guess and stopped at
  "positive directional derivative" with limits violated. It now scans the
  parameter box first, finishes with a derivative-free polish, places the
  pitch kick continuously in time, and reports in plain words what was
  reached and which target or limit is out of reach. In the application the
  problem is posed as burnout altitude and flight path angle under a
  dynamic-pressure limit; the hidden 7.8 km/s and 6 g requirements are gone.
- Engine design-point optimiser: stopped after 35 evaluations and reported
  "did not fully converge" next to "optimization complete". It now runs to
  convergence and says whether the target Isp is reachable inside the bounds.
- A WGS-84 launch from exactly 90° latitude ended after two steps as a
  "landing": within metres of the polar axis the ellipsoidal height was
  computed as a ratio of two vanishing numbers. The height now comes from
  the well-conditioned coordinate everywhere.
- `simulate_flight_6dof` refuses NaN and infinite inputs by name. A NaN
  thrust used to be reported as "did not lift off".
- Both radial acoustic modes were listed as "0R"; they are 1R and 2R.
- The engine design-point and gravity-turn searches can be cancelled (Esc);
  `optimize_engine_parameters` and `optimize_gravity_turn` take `cancel=`.
- Imperial units: cooling margins, the stage table and breakdown, sweep and
  comparison tables, flight events, optimiser results, the status line and
  chamber dimensions now follow the selected system. Large masses read
  `1 239 000 lb`, not `1.239e+06 lb`.

### Interface

- Optimiser results have names and units; the propellant list uses the same
  names as the Engine page.
- Chamber and nozzle dimensions are shown in millimetres or inches.
- The flight summary notes when a flight passes Mach 0.8, where the constant
  drag coefficient and the Barrowman centre of pressure are extrapolated.
- The Vehicle page distinguishes "engine not run" from "no choked flow at
  sea level".
- Smaller things: the dispersion legend draws lines for CEP and ellipse, the
  angle-of-attack axis is no longer stretched by the last metre before
  touchdown, orbit reference lines no longer cross the stage labels, coolant
  names match the propellant names.

### Packaging

- The smoke test every desktop bundle must pass before it is published now
  also flies a small dispersion on two worker processes, the part of the
  application most likely to break when frozen.

### Library

- New: `EngineResult.effective_exit_area`,
  `ensim.core.project_manager.flight_arguments`,
  `ensim.core.engine_uq.propagate_engine_uncertainty` and
  `EngineUncertainty`, `ensim.core.optimization.optimize_expansion_ratio`.
- `TrajectoryConstraints.target_velocity` and `target_flight_path_angle`
  accept `None` to leave that quantity free.
- `simulate_flight_6dof` rejects a launch altitude that is not finite or is
  below -500 m.
- `EngineUQAnalyzer` and `optimize_nozzle_expansion_ratio`, the
  constant-gamma versions, are unchanged and still available.

## [4.0.0] - 2026-10-13

A rebuild. The physics was checked line by line against its sources, the
desktop application was redrawn from scratch, and the library can now be
installed without any GUI packages. Projects from 3.x open unchanged, but
results differ: see [Moving to 4.0](https://spaceengineerss.github.io/EnSim/migrating/).

### Breaking changes

- `pip install ensim` installs the library only. The desktop application
  needs `pip install "ensim[gui]"`.
- Propellants are named by their storage state (`LH2`, `LOX`, `LCH4`,
  `RP-1`, `NTO`, `HTP`, …) and enter the chamber with CEA's liquid
  enthalpies. 3.x names still load from project files.
- `StageEngine.thrust_sl` and `thrust_vac` are now `thrust_sl_per_engine`
  and `thrust_vac_per_engine`. 3.x multiplied an already clustered thrust by
  the engine count.
- `simulate_flight_6dof` takes `exit_area=0.0` by default (was 0.01 m²),
  which removed most of the thrust of small rockets at sea level.
- `run_monte_carlo` no longer prints or plots; `plot_dispersion` and
  `print_dispersion_summary` are gone. Landing statistics count only flights
  that reached the ground (`n_landed`).
- `ensim.utils.units` was rewritten around `Quantity`; `UnitCategory`,
  `UnitConverter` and `get_unit_symbol` were removed.
- The command line has subcommands: `ensim engine`, `ensim run`,
  `ensim check`, `ensim gui`.
- Project files are written as format 4.0.
- The legacy equilibrium solver, `get_atmosphere_table` and the 3.x GUI
  modules were removed.

### Physics

- Engine performance uses a frozen isentrope with temperature-dependent heat
  capacity, as CEA does. Against NASA CEA 3.3.2 for five liquid propellant
  pairs: chamber temperature within 0.01 %, vacuum Isp within 0.05 %.
- Standard state is 1 bar, matching the NASA Glenn data.
- Staging thrust was overstated by the engine count (9 and 5 times for the
  reference vehicles).
- The US Standard Atmosphere now converts geometric to geopotential altitude.
  3.x skipped the conversion and underestimated pressure by 1 % at 20 km,
  5 % at 50 km and 16 % at 80 km. Above 86 km the atmosphere continues
  smoothly.
- The 6-DOF derivative is evaluated from the full state at every Runge-Kutta
  stage, so thrust, drag, mass and inertia change within a step. The
  adaptive integrator keeps its step controller between steps and reports
  steps forced at the minimum size.
- Apogee and impact are interpolated within the step; landing points no
  longer depend on the output interval.
- Dual deploy with drogue and main, and a canopy fill time.
- Liftoff waits until thrust exceeds weight along the rail, and the run says
  so when it never does. Steps on the rail are a tenth of the normal step.
- The stability margin at liftoff used the dry centre of gravity.
- Monte Carlo ignored the user's drag coefficient and parachute.
- Pitzer departure enthalpy was wrong by a factor of 1/Tr.
- Haack nose cones had no centre-of-pressure coefficient.
- Cooling: wall temperature converges to 0.01 K, Bartz uses Eucken's Prandtl
  number and Bartz's viscosity estimate by default, N2H4 and MMH coolant data,
  and invalid inputs raise instead of returning numbers.

### Desktop application

- New interface: a test-stand console with one accent colour, IBM Plex type
  and its own icon set, in dark and light versions.
- Four sections (Engine, Vehicle, Flight, Analysis) instead of three levels of
  tabs. Every long calculation runs in the background and can be cancelled
  with Esc.
- The window is usable in about half a second; heavy parts load when first
  shown.
- SI and Imperial units throughout.
- Chamber contour from L\*, contraction ratio and an 80 % bell, exported as
  CSV or STL.
- A Markdown report and a JSON export of the whole workspace; every plot
  saves as PNG, SVG or CSV.
- The first start opens an example project.

### Library and tools

- `analyze_engine` returns vacuum, sea-level and operating-point
  performance in one call; `performance_at` evaluates any back pressure.
- `sweep_engine` for parametric studies.
- `ensim engine` and `ensim run` work without Qt and write JSON.
- Example projects ship inside the package.
- Documentation rebuilt as a site with theory, validation and API reference.


## [3.0.1] - 2026-08-20

### Distribution

- Added self-contained desktop downloads for Windows x64, Linux x86-64, and
  macOS on both Apple Silicon and Intel.
- Added release-time smoke tests and SHA-256 checksum files for every desktop
  bundle.

## [3.0.0] - 2026-08-13

### Scientific models

- Reworked packaged thermochemistry and NASA-format parsing with explicit
  conservation and CEA 3.3.2 reference comparisons.
- Corrected frozen ideal-nozzle operating-point reporting and removed hidden
  geometry changes and empirical separation penalties.
- Made thrust, mass flow, `c*` efficiency and specific impulse mutually
  consistent and removed the single-threshold flow-separation verdict.
- Removed the heuristic shifting-equilibrium API; equilibrium nozzle flow remains
  out of scope until energy, entropy, chemistry and element conservation are
  solved together at each station.
- Corrected Bartz inputs, added Gnielinski coolant convection, counterflow energy
  balance, pressure loss and explicit correlation-domain validation.
- Replaced heuristic cooling-channel auto-sizing with explicit geometry, mass
  flow and coolant inlet-state inputs.
- Replaced geometry-only combustion-stability verdicts with acoustic modes and
  user-supplied growth/damping classification.
- Added WGS-84 geodesy, ECEF/ECI transforms, J2 gravity and NASA NESC case 1/2
  reference subsets.
- Removed the undocumented synthetic transonic drag curve; trajectory drag now
  uses an explicit user-supplied axial coefficient and RK stages use depleted mass.
- Replaced proxy optimization objectives with reproducible reduced-order physics.
- Added positive-support uncertainty sampling, explicit seeds, failure accounting
  and correctly labelled confidence ellipses.

### Application and package

- Migrated the installed namespace to `ensim` and packaged data/assets with the
  wheel.
- Rebuilt the advanced panel around MOC design and engine uncertainty analysis.
- Fixed propellant identifier mapping and mass-to-mole conversion in the GUI.
- Removed nonfunctional replay, unit-toggle and duplicate optimization controls.
- Replaced unsourced hardware replicas and static propellant-performance previews
  with three reproducible, neutral engine input cases.
- Added safe headless 3-D fallback and GUI workflow/smoke tests.
- Rewrote scientific documentation around reproducible evidence and limitations.

## [2.0.0] - 2026-01-02

- Added the initial multi-stage, cooling, optimization, materials, mission,
  propellant-preset and desktop analysis modules.
- Published the `ensim` package and trusted-publishing workflow.

## [1.0.0] - 2026-01-02

- Initial open-source release with thermochemistry, ideal nozzle performance,
  PyQt6 interface, plotting and project export.

[Unreleased]: https://github.com/SpaceEngineerSS/EnSim/compare/v4.3.0...HEAD
[4.3.0]: https://github.com/SpaceEngineerSS/EnSim/compare/v4.2.0...v4.3.0
[4.2.0]: https://github.com/SpaceEngineerSS/EnSim/compare/v4.1.0...v4.2.0
[4.1.0]: https://github.com/SpaceEngineerSS/EnSim/compare/v4.0.1...v4.1.0
[4.0.1]: https://github.com/SpaceEngineerSS/EnSim/compare/v4.0.0...v4.0.1
[4.0.0]: https://github.com/SpaceEngineerSS/EnSim/compare/v3.0.1...v4.0.0
[3.0.1]: https://github.com/SpaceEngineerSS/EnSim/compare/v3.0.0...v3.0.1
[3.0.0]: https://github.com/SpaceEngineerSS/EnSim/compare/v2.0.0...v3.0.0
[2.0.0]: https://github.com/SpaceEngineerSS/EnSim/releases/tag/v2.0.0
[1.0.0]: https://github.com/SpaceEngineerSS/EnSim/releases/tag/v1.0.0
