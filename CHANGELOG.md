# Changelog

All notable changes to PyNetDesign will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `das_record_response`, the gauge response of a DAS channel for the pulse of an event, which interpolates a table that ships with the package, and `das_record_table`, which computes the table again (#13). Also `das_gauge_lengths`, the option `return_fiber_cosines` of `get_phase_station_directionality`, and the optional arguments `gauge_length` and `apparent_slowness` of `calculate_M0`
- `stress_drop`, an option of `DetectionParameters` and `mag_sensitivity_grid` with which the corner frequencies of the P and S waves follow the seismic moment of the event, with the source model of Madariaga (1976) and the omega-squared source spectrum (#17). The detectable magnitude of a receiver is then that of the event whose own corner frequency gives it the detection amplitude. Also `calculate_corner_frequency`, `check_stress_drop` and `solve_threshold_moment`, the optional argument `omega_squared` of `calculate_M0`, and example 11, which explains the option on a station and a DAS channel and maps how it changes the magnitude sensitivity of a station network and of a DAS cable
- `detection_phases`, an option of `DetectionParameters`, `mag_sensitivity_grid` and `mag_detectable` that sets the phases with which an event must be detected: `'P'`, `'S'`, `'P and S'` or `'P or S'` (#18). With `'P or S'`, the detectable magnitude is the smaller of those of the P and S waves, so that an event is also detected where only one phase reaches enough receivers, for example on the axis of a vertical DAS cable, where no channel records the S wave. By default, the phases of the wave mode decide, as before. Also `detection_thresholds`, which gives the detectable magnitudes of all choices from one computation of the magnitudes of the receivers, `normalize_detection_phases`, and example 12, which explains the option on a vertical DAS cable
- `gd_mode`, an option of `DetectionParameters`, `detection_thresholds` and `mag_detectable` that sets which geometries of a combined geometry must detect an event: `'single'`, the default, where the receivers of all geometries form one network, as before, `'any'`, where at least one geometry must detect it, or `'all'`, where every geometry must detect it (#19). With `'any'` and `'all'`, each geometry uses its own numbers of receivers, which `set_parameters_geometry` stores and `combine_geometry` keeps, so that a cable with hundreds of channels and a network of three stations can require different numbers. A geometry used alone also uses its own numbers, and `get_mag_sensitivity` checks the numbers of receivers of each geometry before the computation. Also `get_station_indices_from_combined_geometry`, `normalize_gd_mode`, and example 13, which compares the three modes for surface stations and two vertical DAS cables
- `plot_sensitivity_comparison`, which draws several maps of the same slice side by side or one below the other, with the same colours and one colorbar, each as `plot_sensitivity_slice` draws it (#19). Example 13 compares the maps of the three modes of `gd_mode` with it
- `fs_factor`, an experimental option of `DetectionParameters`, `mag_sensitivity_grid` and `compute_free_surface_coefficients` that selects the free-surface factor: `'constant'`, the default, 2 on the surface and 1 below it, as before, or `'plane_wave'`, where each receiver gets the factor of a plane wave with the pulse of the event, for its depth, the phase and the angle of incidence (#20). This factor is the peak of the record of the incident and the reflected waves together, divided by the peak of the record of the incident wave alone, on a station or a DAS channel. With it, the detectable magnitude of P decreases by up to 1.17 beside the DAS cable of example 3, whose upper channels record more of the P waves that arrive from the side, and increases by up to 0.45 far from the surface stations of example 1. Also `free_surface_pulse_factors`, `normalize_fs_factor`, the options `guard` and `strict` of `solve_threshold_moment`, and example 14, which explains the option on surface stations and a vertical DAS cable. The option may change in a later release
- `get_geometry_names` and `recover_geometry`, which give the names of the geometries of a combined geometry and one of these geometries, also for a copy, a part or a sorted version of it (#34)
- a warning if a receiver is above the free surface level, for example for a network at an elevation of 1000 m with the default `fs_level` of 0 (#37). Grid points in the ground above this level get no magnitude, and the receivers no free-surface factor, which makes the detectable magnitudes 0.20 too high. The warning gives the smallest value that `fs_level` needs. Another one tells if `fs_mode='on'` finds no receiver at the free surface. The results do not change. Also `warn_free_surface_level`
- `numba`, a new runtime dependency that compiles the core of the plane-wave factor (#20). It is imported only with `fs_factor='plane_wave'`

### Changed

- `compute_free_surface_coefficients` returns a dictionary with the coefficients of the P, SV and SH waves instead of a pair of arrays for P and S (#20)
- `pyproject.toml` declares `requires-python = ">=3.10"` without the upper limit `<3.13`, so PyNetDesign also installs on Python 3.13, 3.14 and 3.15, and the tests run on Python 3.10 to 3.15
- examples 2 to 6 and 8 to 10 use the peak frequency of each arrival instead of the fixed frequency of 10 Hz, as examples 1 and 7 already did, so that they can also run with `stress_drop` (#17). Their detectable magnitudes change by -0.47 to +0.26: the peak frequency is above 10 Hz close to the receivers and below it far from them
- `pyproject.toml` requires `matplotlib>=3.7` and `pandas>=1.5` (#39). The colorbar of `plot_sensitivity_slice` and the writer of `save_geometry` already needed these versions
- the `docs` extra requires Sphinx 9.1.1 or newer, and with it Python 3.12 or newer. This version builds the tables of the PDF with the June 2026 LaTeX release ([sphinx-doc/sphinx#14465](https://github.com/sphinx-doc/sphinx/issues/14465)), so `conf.py` no longer contains a workaround
- the formulas on the documentation pages no longer get the speech data that MathJax 4 prepares for each of them by default, so the methodology page with its 350 formulas is ready after about 2 s instead of 10 s. Screen readers get the formulas as hidden MathML
- the reference list at the end of the PDF documentation is titled References, as on the web pages
- each example has a title that names its network or its option, for example "05.1 DAS cable in an inclined borehole", instead of the number of its test case

### Removed

- support for Python 3.9, which reached its end of life in October 2025

### Fixed

- `plot_sensitivity_slice` with `plt_style='imshow'` now centres each pixel on its grid node (#9). The image extent ran from the first to the last node, so the pixels were narrower than the node spacing and the outer ones sat up to half a step inside their nodes, out of line with the contours and the stations. Descending coordinate vectors were also drawn reversed. The new `get_imshow_extent` places the extent half a step beyond the first and last nodes, and the axis limits stay at the grid limits
- `plot_sensitivity_slice` with `plt_style='imshow'` now applies `clb_range` to the image and its colorbar (#10). The range was assigned to `ax.set_clim`, which `Axes` does not have, so the assignment only created an attribute, and `imshow` received no `vmin` or `vmax`. The colour scale therefore always followed the data
- `combine_geometry`, `read_geometry` and `read_velocity` no longer pass `inplace=True` to `DataFrame.set_index` and `DataFrame.rename`. pandas 3.1 deprecates the keyword, and pandas 4 removes it, which would make these functions fail
- the wheel holds only the `pynetdesign` package (#11). The package discovery in `pyproject.toml` excluded `data` and `docs` by their top-level names only, so their subfolders were found as namespace packages, and `pip install` put the example inputs and the documentation sources into `site-packages` as top-level `data` and `docs` folders. The discovery now includes only `pynetdesign*`
- a DAS channel gets the free surface factor 2 only if its cable stays within `fs_deviation` of the free surface over the whole gauge length of the channel (#12). A DAS channel records the strain along the fibre, which the free surface doubles along a horizontal fibre, but not along a fibre that leaves the surface. The top channel of a vertical cable that starts at the surface got the factor 2 nevertheless, so its detection threshold was 0.20 magnitude units too low. `compute_free_surface_coefficients` takes the geometry for this rule through the new optional argument `geometry_df`, which `mag_sensitivity_grid` passes
- the minimum amplitude of a DAS channel is divided by its gauge response (#13). A DAS channel records the strain along the fibre averaged over its gauge length. Times the gauge length, this is the difference of the motion along the fibre between the two ends of the gauge, but the channel was treated as a geophone along the fibre. The gauge response compares the record of the channel with that of a geophone along the fibre, for the pulse of the event with the corner frequency `f_p_corner` or `f_s_corner`: records of the displacement for strain data, and of the particle velocity for strain-rate data. This raises the median detectable magnitude of P on the slices of examples 3, 5, 6 and 8 to 10, with strain data, by 0.50 to 0.93, and that of example 7, with strain-rate data, by 0.05. A channel cannot record a wave that arrives perpendicular to its fibre, for example SV perpendicular to a vertical cable, which now gives no magnitude
- grid points above the free surface level get no magnitude, and `plot_sensitivity_slice` draws the cells without a magnitude in gray and warns about them (#14). `mag_sensitivity_grid` gave a magnitude also to grid points above the free surface, as if the rock continued above it. The plot left the cells without a magnitude unfilled or transparent, so they showed the white background of the axes, which is also the colour of the highest magnitudes in the default colour map `cmc.bilbao`. In the S and PS maps of examples 3 and 7 to 10, the cells on the axis of the vertical cable are now gray
- `plot_sensitivity_slice` with `plt_style='contourf'` and `clb_range` fills the cells outside the range with the end colours of the colour map, as `imshow` does, and with `clb_range` the colorbar of both plot styles shows a triangle at each end (#15). `contourf` left these cells unfilled, so they showed the background of the axes: white, which is the colour of the highest magnitudes in `cmc.bilbao`, also below the range, or gray, the colour of the cells without a magnitude, if the map had such cells
- `mag_sensitivity_grid` raises a `ValueError` for a combined geometry, and `get_phase_station_directionality` and `geometry_requires_receiver_projection` take each geometry of a combined geometry on its own (#16). A combined geometry has no noise type and no gauge length of its own, so `mag_sensitivity_grid` gave its DAS channels the coefficient 1 of a three-component station instead of the projection onto their fibre, and a gauge response from records of the particle velocity also for strain data. With the peak frequency, it stopped with an unclear error. `get_mag_sensitivity`, which computes each geometry on its own, and the examples were not affected
- the gauge response of a DAS channel is correct also close to the event, where the wave takes longer than 30 `t*` to travel along the gauge (#21). `das_record_response` kept the value at the edge of its table there, which is too small for strain data, so the detectable magnitude next to a DAS cable was too high: for P on the cable of example 3 and a stress drop of 1 MPa by 0.23, and by 0.63 with `Qp` = 300. It now takes the value for the same product of corner frequency and travel time along the gauge. In the maps of the examples, only a few cells next to the cable change by more than 0.005, and by 0.04 at most
- the maps of the combined geometry in example 4 show the whole network instead of only its second DAS cable. The magnitudes were correct
- `plot_stations_view` and `plot_sensitivity_slice` draw each station name at its station, whatever the order and the labels of the rows of the geometry (#23). They took the names in the order of the rows, but looked up the coordinates by the label of the row. The names were therefore at the wrong stations for a sorted geometry, and the plots stopped with a `KeyError` for a part of a geometry and, with pandas 3, for a combined geometry. Receivers without a name, such as DAS channels, now get none in both plots, and `plot_sensitivity_slice` no longer draws the names of stations outside the map, which could cover the title
- a combined geometry of which only some geometries have a `Surface` column gets the magnitudes of all its receivers (#24). The receivers of the other geometries had an empty weight and no magnitude, so the magnitude of the network was missing or too high. They now follow their depths, as without the column
- `DetectionParameters` accepts `None` for one of `min_stations_p` and `min_stations_s`, for example for a run with P waves only (#25). Every run stopped with a `TypeError`
- `read_velocity` adds the S-wave velocity as the column `Vs`, as the documentation says (#26)
- `fs_factor='plane_wave'` gives the correct factor of SV beyond the critical angle for receivers that the evanescent P wave reaches long after SV (#27). For a DAS channel with strain data, the values at the two ends of the gauge could come from different parts of the table of the pulse, although the channel records their small difference, and beyond the start of the table the wave was missing. Single channels change by up to 0.03 magnitude units, the maps of the examples by less than 0.001
- with `fs_factor='plane_wave'`, the waves that the free surface reflects have the angle of incidence of the ray to the surface above the receiver, and only the incident wave has that of the ray to the receiver (#28). All waves had the angle at the receiver. For a buried receiver near the depth of the event, this ray is almost horizontal, so the reflected waves cancelled P although they arrive much later: a geophone in a well got no magnitude for P from an event at its depth, and one that was too high from events a few metres deeper. The magnitudes of receivers at the surface do not change, and those of the DAS cables of the examples change by up to 0.14 for P and 0.24 for S. `free_surface_pulse_factors` takes the slowness of the ray to the surface through the new optional argument `p_surface`
- `plot_sensitivity_slice` raises the `ValueError` of its documentation if one or three coordinate vectors are given (#19). It stopped with an `IndexError` or an `UnboundLocalError`
- a receiver at the position of an event records nothing for this event, also if their coordinates differ only by rounding (#29). Such a receiver counted with a distance of almost zero, so the detectable magnitude of the grid point was far too small, which happens easily with DAS channels on the lines of the grid. A distance below 1e-6 m now counts as zero
- `read_geometry` no longer reads wrong values without a message (#32). In a row with another number of values than the header has columns, for example because of a station name with a space or an empty name, the values moved to other columns, so that an elevation of 120 m became a noise level of 120 m/s. Such a row now raises a `ValueError` with the number of its line, also in `read_velocity`. An unknown unit of the coordinates, which counted as metres, and a noise level or a gauge length that is not positive, with which the receiver disappeared from the maps, raise a `ValueError` too. `GaugeLength=` can stand at any place of the header, not only at its end, and the rows can repeat its value. A noise level `NaN`, for example of a dead DAS channel, and values that look like degrees below the combined headers `Latitude(WGS84)/Northing(m)` and `Longitude(WGS84)/Easting(m)`, which hold metres, give a warning. The files are UTF-8 on every system, with or without a byte order mark. `save_geometry` rejects names that `read_geometry` cannot read, and writes a missing value as `NaN`
- `combine_geometry` puts geometries in latitude and longitude at their right positions (#33). `read_geometry` gives each of them local coordinates relative to its own mean position, so all of them got the same centre: a well 8 km from the stations came to lie in the middle of them. They now get the origin of the first one. A geometry in local coordinates can only be combined with them if its attributes `reference_latitude` and `reference_longitude` give the position of its origin, else `combine_geometry` raises a `ValueError`
- a copy, a part or a sorted version of a combined geometry can be used like the combined geometry itself (#34). pandas does not pass on the methods that `combine_geometry` attaches, so a run stopped with `'DataFrame' object has no attribute 'get_names'`. The rows of the geometries can also be mixed
- `combine_geometry` raises a `ValueError` for equal names (#34). Geometries with the same name all got the data type and the gauge length of the last one, without a message
- the first channel of every further cable in a DAS geometry with several cables gets the direction of its own cable (#35). It got the direction of the jump from the cable before. For two vertical wells 500 m apart in one file, the detectable magnitude with one channel was wrong by up to 0.96 for S, and with three channels by at most 0.01. A geometry with one cable does not change
- `strict_nan_check=True` raises an error only if the result has an undefined value (#36). It also stopped runs with one phase, because the other phase has no magnitudes then, and runs with a vertical DAS cable, which never records SH, although their maps were complete
- the parameters of a `DetectionParameters` object can change after a run (#36). The run wrote the default corner frequencies of 100 Hz and the mode of `free_surface` into the object, so a later `stress_drop` or another `free_surface` raised a `ValueError`, as if both had been given
- only the phases that decide the detection need a possible number of receivers (#36). A run with two receivers and `detection_phases='P'` raised a `ValueError`, because the number for S, 3 by default, exceeds the number of receivers. `detection_thresholds` takes `detection_phases` for this check
- `clb_range` accepts the integers of numpy (#36)
- `plt_style='imshow'` of `plot_sensitivity_slice` and `plot_sensitivity_comparison` shows each magnitude at its node also if the steps of a coordinate vector are uneven (#38). All cells had the same size, so a map with nodes at the depths of 50, 100, 200, 400, 800 and 1600 m showed the magnitude of 200 m at 800 m. Maps with even steps do not change
- `plot_stations_view` shows a vertical cable or a line of stations without grid points (#38). The margin of the axes was 10 % of the range of the coordinate, which is zero there, so the figure was empty
- a source archive of GitHub or Zenodo, which has no git data, can be installed and computes DAS cases (#39). The build stopped because the version was unknown, and with a version set by hand, the package lacked the table of the gauge response, so every run with a DAS cable stopped with a `FileNotFoundError`

## [v1.1.0] - 2026-10-12

Feature release: phase-resolved wave modes, per-receiver free surface and receiver
projection, synthetic geometry builders, a documentation site in HTML and PDF, and
branding.

### Added

- phase-resolved wave modes: `wave_mode` accepts `'P'`, `'SV'`, `'SH'`, `'S'` and `'PS'`, where `'S'` is a composite mode keeping the more detectable of the SV and SH branches
- root-mean-square radiation-pattern magnitudes per phase, `R_P = sqrt(4/15) ~ 0.52`, `R_SV = sqrt(7/30) ~ 0.48` and `R_SH = sqrt(1/6) ~ 0.41`, averaged over the focal sphere of a double-couple source after Boore and Boatwright (1984) and Hallo and Eisner (2013), exposed through `phase_radiation_pattern`
- `rad_pattern_p`, `rad_pattern_s` and `rad_patterns` overrides on `mag_sensitivity_grid`, so that results computed with another convention stay reproducible; pass `rad_pattern_s=0.63` to use the combined S-wave value
- receiver projection from the arriving polarization vectors, through `get_phase_station_directionality`, which is correct for inclined and curved cables rather than only for a vertical one
- projection of single vertical-component stations onto the vertical axis, driven by a `Components` column; three-component stations record the full vector and are unaffected
- per-station free surface amplification through `compute_free_surface_coefficients`, with `fs_mode`, `fs_level` and `fs_deviation` parameters and an optional `Surface` column carrying per-station weights
- helpers `normalize_wave_mode`, `wave_mode_phases`, `wave_mode_has_p`, `wave_mode_has_s`, `wave_mode_s_phases`, `resolve_radiation_pattern`, `check_min_stations` and `geometry_requires_receiver_projection`
- `pynetdesign.modelling.geometry`, a module of synthetic geometry builders: `generate_geometry` dispatches to `generate_borehole_geometry` for vertical, inclined and deviated boreholes, to `generate_surface_geometry` for line, zigzag, L, square and double-line layouts, and to `generate_darkfiber_geometry` for a continuous dark-fibre path with turns. Each returns geometry text lines that `read_geometry` can read back, including a depth-dependent noise profile for boreholes
- `save_geometry`, writing either generated text lines or a geometry DataFrame back to the `read_geometry` format, with `Z` restored to an elevation so that a round trip is lossless
- `decimate_geometry`, keeping every n-th channel while preserving the metadata, for studying the effect of channel spacing on a dense array
- `read_geometry` reads the optional `Surface` and `Components` columns, so the per-station free surface weights and the single vertical component stations introduced above can be described in a geometry file
- `read_geometry` records the path it read in `attrs['file_path']`
- test modules covering wave modes and radiation patterns, receiver projection, the free surface correction, network detectability, and phase-resolved sensitivity end to end
- `test_magnitude_consistency.py`, which builds the forward displacement spectrum independently of the package and checks that `calculate_M0` inverts it exactly, that the spectral conversion `S(f)` is applied once and not twice across `retrieve_min_amps` and `calculate_M0`, and that an event at the threshold magnitude records exactly the requested signal-to-noise ratio for each of the five amplitude types, gauge-length bridge included
- Sphinx documentation under `docs/`, published to GitHub Pages at <https://danikiev.github.io/PyNetDesign/>, with an overview whose quick-link panels lead to every section and to the PDF edition, a getting-started guide covering installation and the input file formats, a methodology chapter, an example gallery and a generated API reference
- `methodology.rst` documenting the theory actually implemented: spectral conventions, the attenuation operator, the peak frequency, the detection threshold and its conversion coefficients, the free surface correction, receiver projection and DAS directionality, the radiation pattern with the full root-mean-square derivation, the homogeneous seismic moment relation with a standalone derivation from the far-field point source, and the network detectability criterion
- `docs/source/references.bib` with the seven works cited from the docstrings and the methodology, so the `:cite:` roles added earlier now resolve
- `citing`, `contributing` and `credits` documentation pages, plus a changelog page that is generated from `CHANGELOG.md` when the documentation is built, so the changelog has a single source and the generated page is not committed. On that page each version links to its changes on GitHub. These pages follow the main chapters in the order Citing, Contributing, Changelog, Credits
- `docs.yml` workflow building the documentation on every push and deploying it to GitHub Pages from `main`, including a check that the built version matches the tag and, after each deployment, a check that the live site shows the deployed version
- `push-tag.yml` workflow, so that pushing a `vX.Y.Z` tag validates it and starts a `docs.yml` run on `main` that publishes the documentation of that tag. The run is on `main` because GitHub Pages ignores a deployment made from a tag when `main` has already deployed the same commit ([actions/deploy-pages#383](https://github.com/actions/deploy-pages/issues/383))
- `build-docs.bat` and `build-docs.sh` for building the documentation, and `serve-docs.bat` and `serve-docs.sh` for viewing it locally. `serve-docs` rebuilds incrementally before serving, so only the pages that changed are regenerated, and accepts `--port` and `--no-build`. Both accept `SPHINXOPTS`, and neither needs `make`: they call `python -m sphinx -M` directly. Both also take `--pdf`, which builds the PDF edition and places it where the documentation links to it
- a PDF edition of the documentation, produced from the same sources through lualatex and linked from the site header and the front page, so the whole manual can be read offline as one file. Each web page keeps its own reference list, while the PDF lists the cited works once, in a bibliography at its end that its citations link to. `docs.yml` builds it on every run, publishes it with the site and keeps a copy as a workflow artifact
- `install.sh` and `uninstall.sh`, the Linux and macOS counterparts of the existing Windows scripts. `install.sh` takes `--dev` or `--no-dev` to answer the development-tools question in advance, and `uninstall.sh` takes `--yes`
- branding from the PyNetDesign brand package: the logo in the documentation header and the README, and the full browser icon set, comprising `favicon.ico`, a scalable `favicon.svg`, an Apple touch icon and a web app manifest. Both themes serve the same transparent logo, the one the README uses, so the mark keeps its own clear space and is never filtered or recoloured by the theme, because the brand gray is fixed and must not be inverted. Hovering the header logo swaps in the brand's own orange-only lockup, which carries the same geometry at the same viewBox and differs only in colour, so the mark neither moves nor resizes and no filter is involved
- brand colours in the documentation stylesheet. Signal Orange reaches only 2.87:1 against white, so link text in light mode is darkened to `#B84806`, which measures 4.81:1 against the light page surface, while the unmodified orange is used on the dark surfaces where it measures 5.17:1

### Changed

- **S-wave results differ from 1.0.x.** The S branch now uses the phase-resolved radiation patterns instead of the combined value 0.63, which raises S-wave thresholds by `2/3*log10(0.63/sqrt(7/30))`, about 0.077 magnitude units. Pass `rad_pattern_s=0.63` to recover the previous behaviour
- **the free surface correction is applied per receiver.** In 1.0.x `free_surface=True` amplified every receiver irrespective of its depth; it now applies only to receivers at the free surface, so geometries mixing surface and downhole receivers are treated correctly. The default mode is `'auto'`, which derives the indicator from the receiver depths or from the `Surface` column when present
- `DetectionParameters` takes `fs_mode`, `fs_level` and `fs_deviation`; the `free_surface` flag is deprecated but still accepted, mapping to `fs_mode='on'` or `'off'`
- `mag_detectable` accepts the phase-resolved wave modes
- **example 7 is now the 1-km DAS array benchmark.** It models a 1-km-long vertical fibre with 1 m channel spacing, so 1000 channels, a constant strain-rate noise level of 1.95e-9 1/s and a 10 m gauge length, in a homogeneous medium with Vp = 2370 m/s, Vp/Vs = 2, Qp = Qs = 100 and rho = 2500 kg/m^3, requiring detection on at least 60 channels. It shows the three features that follow from a fibre recording only the strain along itself: the threshold magnitude grows with offset, P-wave sensitivity is worst at the array mid-depth once the offset exceeds half the array length, and S-wave sensitivity vanishes on the cable axis and degrades below the array
- the methodology and credits pages close with a `References` section rather than a rubric, so the bibliography is reachable from the table of contents
- the credits page acknowledges the works the implementation rests on individually, adding Aki and Richards (2002) for the far-field point source, the radiation-pattern convention and the free surface, and Cerveny (2001) for the ray-theoretical global absorption factor
- receiver projection is decided from the geometry itself, so `use_station_directionality` is only needed to force tangent projection for a station geometry
- **a single environment file.** `environment.yml` now pins only the interpreter, and every dependency is declared in `pyproject.toml`, as runtime `dependencies` or in the `dev` and `docs` optional groups. Install with `conda env create -f environment.yml -n pnd` followed by `pip install -e .` or `pip install -e ".[dev,docs]"`. This removes the duplicated dependency lists, which had drifted: they advertised `scipy` and `plotly`, neither of which is imported, and omitted `cmcrameri`, which is required
- `pyproject.toml` declares `requires-python = ">=3.9,<3.13"`, the MIT license and its file, project URLs, and a fuller set of keywords and classifiers; Python 3.8 is no longer advertised, since it is not tested and the package needs 3.9
- `install.bat` creates one environment, `pnd`, from the single file and asks whether to add the development tools, rather than choosing between two conda files and two environment names
- the README documents the documentation site and the PDF download, corrects the Python range and the dependency list, and fixes the case of the clone URL

### Removed

- `environment-dev.yml`, superseded by the `dev` and `docs` optional dependency groups
- the empty `__init__.py` at the repository root, which made the repository root look like an importable package and confused setuptools flat-layout discovery
- the `rays_p` and `rays_s` arguments of `get_ray_station_directionality`, which could never be populated because the homogeneous package has no ray tracer. The function is deprecated in favour of `get_phase_station_directionality` and now emits a `DeprecationWarning`

### Fixed

- the `.. only:: html` blocks on the front page held their content at the wrong indentation, so the directive guarded nothing and the LaTeX build was asked to typeset icon cards it cannot render
- `examples/README.txt` promised a raytracing example that this package does not ship, and carried a stale product name
- a grid point that coincides with a receiver no longer emits a spurious divide-by-zero warning. Such a point gives `r = 0`, hence `t* = 0` and an infinite peak frequency, which the corner-frequency clamp already turned into the right answer; only the warning was wrong. Coincidence is ordinary with a dense DAS cable, where every channel sits on a grid line
- `pytest.ini` named `tests` as a directory to avoid, which does not exist here, and never named the directory that does. It now sets `testpaths = pytests`, so `examples` and `data` are not searched for tests
- `test_read_geometry.py` resolved its sample geometry files relative to the working directory, so it only passed when pytest was started from the repository root. The paths are now anchored to the test file
- the station-count guard in `mag_detectable` compared against the grid axis instead of the station axis, so a request for more receivers than the geometry has was not reported clearly
- the default dark-fibre turn distances are now fractions of the cable length, at one quarter, one half and three quarters, so that `generate_geometry(mode='darkfiber')` works for any cable. The previous fixed distances of 6, 12 and 18 km exceeded the default cable length and made the default call fail; for a 24 km cable the layout is unchanged
- `uninstall.bat` could never remove an environment. `ENV_NAME` and `CONFIRM` were assigned and read inside the same `for` block, so `cmd` substituted their pre-loop empty values: the script printed an empty environment name and always took the skip branch regardless of the answer. It now uses delayed expansion, and matches environment names anchored to the start of the line so that an unrelated environment cannot be matched through its path

## [v1.0.1] - 2026-09-10

Bugfix release correcting the seismic moment calculation.

### Fixed

- the seismic moment is no longer underestimated by a factor of `2*pi*f` (#3). `calculate_M0` applied the amplitude-to-displacement spectral conversion a second time, after `retrieve_min_amps` had already applied it through `get_scaling_displacement`. Minimum detectable moment magnitudes reported by v1.0.0 were therefore too low by `dMw = (2/3)*log10(2*pi*f_r)`, which is 1.20 at a representative frequency of 10 Hz and 1.87 at 100 Hz. Because the representative frequency `f_r = min(v*Q/(pi*r), f_c)` depends on the source-receiver distance, the correction varies across the grid and changes the shape of the sensitivity maps, not only their colour scale
- `pynetdesign.visualization` can be imported on Python 3.9 again; `plot_sensitivity_slice` used a `match` statement, which is syntax available only from Python 3.10 onwards

### Changed

- `calculate_M0` now documents the seismic moment relation it evaluates and states that the amplitudes it takes are the displacement amplitude spectrum, with units given for the remaining arguments

### Removed

- `loc_uncertainty_grid`, which called `calculate_pdf` and `get_uncertainty_from_pdf`. Neither function has ever been part of the package, so every call raised `NameError`. Location uncertainty will be reintroduced later together with the functions it depends on

### Added

- `pytests/test_magnitude.py`, covering the seismic moment relation, the moment magnitude conversion and its inverse, the amplitude-type scaling coefficients, the peak frequency and its corner-frequency clamp, and the DAS strain and strain-rate detection thresholds. The closed-form checks fail on the v1.0.0 formula and so guard against a recurrence of #3

## [v1.0.0] - 2025-04-01

Initial public release, archived on Zenodo as
[10.5281/zenodo.14945917](https://doi.org/10.5281/zenodo.14945917). This changelog was
added retroactively so that the release is documented alongside its archived record; the
code itself is unchanged from the deposited version.

### Added

- magnitude sensitivity modelling for a 3D elastic homogeneous medium with attenuation: the minimum moment magnitude of a microseismic event that is theoretically detectable on a given network, evaluated on a 3D grid of potential source locations
- `get_mag_sensitivity` and `get_mag_sensitivity_local` high-level drivers, dispatching on the velocity model type and handling combined geometries
- `mag_sensitivity_grid` vectorized homogeneous-medium engine computing per-station minimum detectable moment magnitudes
- seismic moment to moment magnitude conversion after Kanamori (1977), and its inverse
- peak frequency estimation after Eisner et al. (2013), limited by a corner frequency defaulting to 100 Hz
- conversion of station noise levels to minimum detectable amplitudes for displacement, particle velocity, particle acceleration, strain, and strain-rate inputs, scaled by the required signal-to-noise ratio
- distributed acoustic sensing (DAS) support: gauge length parsing from the geometry header with unit conversion, strain and strain-rate noise types, and a directionality correction accounting for sensitivity along the cable axis
- support for station networks, DAS cables, and combined geometries evaluated together
- free surface amplification correction for receivers recording at the daily surface
- network detectability criterion based on the minimum number of stations required for P-wave, S-wave, or joint P- and S-wave detection
- ASCII readers for network geometry in local and global (WGS84) coordinates, with conversion of geographic to local Cartesian coordinates
- ASCII reader for homogeneous velocity models
- `DetectionParameters` container with validation for signal-to-noise ratios, station counts, and frequencies
- station geometry visualization in map and side views, colour-coded by noise level
- magnitude sensitivity slice visualization with contour and image rendering
- ten worked examples covering surface station networks, vertical, inclined and twice-inclined borehole DAS, depth-varying DAS noise profiles, and combined station plus DAS networks
- conda environment files for user and development installations, and Windows installation scripts
- MIT license

[Unreleased]: https://github.com/danikiev/PyNetDesign/compare/v1.1.0...HEAD
[v1.1.0]: https://github.com/danikiev/PyNetDesign/compare/v1.0.1...v1.1.0
[v1.0.1]: https://github.com/danikiev/PyNetDesign/compare/v1.0.0...v1.0.1
[v1.0.0]: https://github.com/danikiev/PyNetDesign/releases/tag/v1.0.0
