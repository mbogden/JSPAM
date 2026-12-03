# JSPAM: SIMR fork

> **This is a modified fork of [jfwallin/JSPAM](https://github.com/jfwallin/JSPAM) by John Wallin and
> collaborators.** It is still licensed under the Academic Free License version 3.0. Please cite the
> original JSPAM, as described in the original README below.

This fork makes SPAM's Fortran version installable and callable from Python, for use by
[galactic_tidal_constraints](https://github.com/mbogden/galactic_tidal_constraints). Maintained by
Matthew Ogden.

## Changes from the original
Compare with the original code using the `upstream-d6a61db` tag:
`git diff upstream-d6a61db simr-branch`

- Added Python packaging: `pyproject.toml`, `meson.build` and `src/jspam/`.
- Added `fortran/simr_interface.f90`, which runs the original modules from Python.
- Removed two debug `write` statements from `fortran/setup_module.f90`. They wrote about 80 MB of
  files per run and don't affect results.
- `profile` in `fortran/setup_module.f90` subtracts `heat_offset` (new, in `parameters_module.f90`)
  from each heat kick. It's 0 by default, which gives the original results exactly; 0.5 centers the
  kicks so heated disks don't drift.
- `init_distribution` in `fortran/df_module.f90` reads the mass model (`lnl`, `rchalo`, `mhalo`,
  `mbulge`, `hbulge`, `hdisk`) from module variables instead of local constants, with Wallin's values as
  defaults, and divides by `norm` instead of the fixed 7.13333. `norm` is 7.13333 by default; with
  `mass_normalization = 1` it's the model's actual total mass, so the unit galaxy's mass is 1.
- `create_collision` in `fortran/init_module.f90` keeps what the start-time search found
  (`tstart_search`) and whether its -5 fallback was used (`tstart_fallback`), both new in
  `parameters_module.f90`, so they can be reported. The start time itself is unchanged.
- `getTStart` in `fortran/setup_module.f90` keeps its backward path of the secondary's center
  (`search_path`). A start time can be given (`start_override`, set by `set_start_time`), in which case
  `getTStart` isn't called; without one, the start is SPAM's, as in the original.
- The extended potential's table lookups go through two new routines in `fortran/df_module.f90`,
  `df_force` and `df_friction`, in `diffeq_nbi` (`integrator.f90`), `diffq_nbi` and `circular_velocity`
  (`setup_module.f90`). They add two options, both off by default, which gives the original results
  exactly:
  - A size for each galaxy (`size_scale1`, `size_scale2`; from Python, the half-mass radii `r_half1`
    and `r_half2`): the unit galaxy's profile stretched at the same total mass. The force, each disk's
    starting speeds and dynamical friction (which reads the primary's tables) follow it.
  - `far_force_mode = 1` (`far_force="inverse_square"`): past a galaxy's edge, where all its mass is
    inside, the force falls as 1/r². In the original it's read from the table, which ends at r = 10, so
    beyond that it stops falling.
  - `disk_power` (in `df_module`; used by `distrb` in `setup_module`): the disk particles' surface
    density falls as 1/r^`disk_power`. 1 keeps the original line, 1/r, so its runs are the same bit for
    bit; 0 is a uniform disk. The particles have no mass, so only where they start changes.

Only the Fortran is packaged. The `java/`, `js/`, `python/` and `archive/` folders are unchanged.

## Install
You need Python 3.12 or newer, git, `gfortran` and a C compiler. Linux and WSL are supported; native
Windows is not.
```bash
pip install git+https://github.com/mbogden/JSPAM.git@simr-branch
```

## Use
```python
import numpy as np
import jspam

# The first 22 values of a model in archive/data.txt
model = (
    "-9.93853,-4.5805,15.43348,-1.54025,-2.97899,4.69234,34.41671,29.49607,2.97913,4.2501,"
    "301.0,35.5,310.80745,321.98757,0.3,0.3,0.0,0.0,0.0,0.0,0.0,0.0"
)
params = np.array(model.split(","), dtype=float)

final = jspam.run_collision(params, n1=1000, n2=1000, seed=1)
print(final.shape)  # (2001, 6): x, y, z, vx, vy, vz for each particle
print(final[-1])  # the last row is the secondary galaxy's center
```
`seed` sets where the disk particles start, so the same seed gives the same particles. Without a
seed, they start from random positions that differ between runs, as in the original. The secondary
galaxy's orbit has no random numbers, so it's the same either way.

`heat1` and `heat2` add random motion to each disk's particles (0 by default, as in the original).
With `heat_mode="wallin"` (the default) each velocity component gets a kick in [0, heat), which is
always positive, so a heated disk drifts; `"centered"` gives kicks in [-heat/2, heat/2), with no drift.
`jspam.initial_state` takes the same arguments and returns the particles at the start, before any step.
`jspam.run_snapshots(params, times)` returns the particles at several moments of one run (the start, any
time in between, the end, and times after it), so one run shows the same encounter at many times.
`mass_model` (a dict of values to change from `jspam.MASS_MODEL_DEFAULTS`) and `normalization`
(`"wallin"` or `"total"`) set the unit galaxy both galaxies are built from; `jspam.mass_profile` returns
its tables.
`r_half1` and `r_half2` give each galaxy its own half-mass radius (the unit galaxy's is
`jspam.half_mass_radius()`, about 0.47), and `far_force="inverse_square"` makes the force fall as 1/r²
past a galaxy's edge; both are off by default, as in the original. `jspam.force` returns the pull at
any distance, as a run computes it.
`disk_power` (default 1, the original) sets how the disk particles are spread at the start: their
surface density falls as 1/r^`disk_power`, so a smaller value puts more of them in the outer disk.

`jspam.timing(params)` gives a run's start time and step count, whether the start fell back to -5,
and the closest approach the start-time search found. `jspam.run_orbit(params)` returns the secondary
galaxy's center at every step (x, y, z, vx, vy, vz, t), with no particles; its last row is where
`run_collision` leaves the secondary.
`jspam.search_orbit(params)` returns the path the start-time search integrates, from now back to
t = -30. Every run function takes `t_start` to start at a given time instead of SPAM's choice.
`jspam.initial_state(params, t_start=0)` gives the unperturbed galaxies: the same disks a run starts
with (same seed), placed at the galaxies' current positions without any steps.

## Tests
```bash
pip install pytest
pytest tests
```

---

# Original README

JSPAM
=====

Software for simulating interacting galaxies using a restricted three-body approximation.

The current version of the code is available in the various language sub directories.  A portion of the historic version of the code is available in the archive directory.  The archive directory includes instructions for running a script that will recreate all 62 best-fit models from the Galaxy Zoo: Mergers project.  The js directory contains a web page that can run the same models in your browser.

The current language implementations include:

1. Fortran
2. Java
3. JavaScript
4. Python

Citations
---------
Please cite the Astrophysics Source Code Library (ASCL) entry for JSPAM, [http://ascl.net/1511.002](http://ascl.net/1511.002). The ASCL is also indexed by the Astrophysics Data System (ADS), see the entry for [JSPAM](http://adsabs.harvard.edu/abs/2015ascl.soft11002W).

The pre-print of our code release paper is available on [arxiv](http://arxiv.org/abs/1511.05041).  We will update the citation guidance once it has been fully accepted.

LICENSE
-------
The JSPAM software is free software which can be redistributed and/or modified under the terms of the [Academic Free License (”AFL”) v. 3.0.](https://opensource.org/licenses/AFL-3.0)
