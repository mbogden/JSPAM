"""SPAM galaxy collision simulator (JSPAM), callable from Python."""

from functools import lru_cache

import numpy as np

from jspam._spam import simr_interface

N_PARAMS = 22
POINT_MASS = 0
EXTENDED = 1

# How heat is added to the disk velocities. See run_collision.
HEAT_MODES = {"wallin": 0, "centered": 1}

# The unit galaxy's mass model (EXTENDED potential), in the order set_mass_model takes them. The defaults
# are Wallin's values exactly as the Fortran stores them: h_bulge and m_bulge were single-precision
# literals, so they're 0.2 and 0.3333 rounded to single precision.
MASS_MODEL_DEFAULTS = {
    "lnl": 0.001,  # strength of dynamical friction (Coulomb logarithm)
    "r_scale": 10.0,  # halo core radius (rchalo); in effect a strength: the force outside is (10 / r_scale)**2 times the mass's
    "m_halo": 5.8,  # halo mass
    "m_bulge": float(np.float32(0.3333)),  # bulge mass
    "h_bulge": float(np.float32(0.2)),  # bulge scale length
    "h_disk": 1.0,  # disk scale length; also the disk's mass
}
# What the mass tables are divided by. "wallin": the fixed 7.13333 (the sum of the default masses), so
# changing a mass changes the galaxy's total mass. "total": this model's actual total, so it's always 1.
NORMALIZATIONS = {"wallin": 0, "total": 1}

# The force past a galaxy's edge (r = 2 for the unit galaxy, where all its mass is inside). "wallin": read
# from the table and capped at its last row, so it stops falling at r = 10 (the original).
# "inverse_square": it falls as 1/r**2 from the edge, at every distance.
FAR_FORCES = {"wallin": 0, "inverse_square": 1}

# Dynamical friction's form. "wallin": the original, strength `lnl` in the mass model (see
# docs/spam_physics.md in the galactic_tidal_constraints repo for what it is and isn't). "chandrasekhar":
# Chandrasekhar's standard formula, with the local density and Jeans dispersion ("rho", "sigma2" in
# `mass_profile`) and ln(Lambda) = `ln_lambda`, summed over both galaxies: the secondary slowed by the
# primary's halo and the primary by the secondary's, each term ending at that halo's edge. "overlap": the
# same, with each galaxy's density at the other's center replaced by its density averaged over the other's
# body, the overlap of the two (see `overlap_profile`): largest at zero separation, 0 once the galaxies no
# longer overlap. "wallin_intent": Wallin's formula with his table mistakes fixed, which is "chandrasekhar"'s
# secondary term alone. All but "wallin" use `ln_lambda`.
FRICTIONS = {"wallin": 0, "chandrasekhar": 1, "overlap": 2, "wallin_intent": 3}
LN_LAMBDA = 1.0  # the default ln(Lambda) for every friction but "wallin"

# How far back SPAM's start-time search integrates (fixed in getTStart's call), and its step.
SEARCH_WINDOW = 30.0
STEP = 0.001


def run_collision(
    params: np.ndarray,
    n1: int = 1000,
    n2: int = 1000,
    potential: int = EXTENDED,
    seed: int | None = None,
    heat1: float = 0.0,
    heat2: float = 0.0,
    heat_mode: str = "wallin",
    mass_model: dict[str, float] | None = None,
    normalization: str = "wallin",
    t_start: float | None = None,
    r_half1: float | None = None,
    r_half2: float | None = None,
    far_force: str = "wallin",
    disk_power: float = 1.0,
    friction: str = "wallin",
    ln_lambda: float = LN_LAMBDA,
) -> np.ndarray:
    """Run one collision and return the final state of every particle.

    Args:
        params: the 22 collision parameters, in SPAM's model-string order, shape (22,).
        n1: number of particles in the primary galaxy's disk.
        n2: number of particles in the secondary galaxy's disk.
        potential: POINT_MASS or EXTENDED (the halo/disk/bulge potential, NBI in the Fortran).
        seed: sets where the disk particles start. The same seed gives the same particles. None
            seeds from the operating system, so every run differs (the original behavior).
        heat1, heat2: random motion added to each disk's particle velocities. The default, 0, is
            the original's.
        heat_mode: "wallin" (the original) adds a value in [0, heat) to each of vx, vy and vz, which
            is always positive, so a heated disk drifts toward +x, +y, +z. "centered" adds a value in
            [-heat/2, heat/2): the same spread, with no drift.
        mass_model: values to change from `MASS_MODEL_DEFAULTS`; the rest keep their defaults. Used
            by the EXTENDED potential. Both galaxies share it, scaled by their masses.
        normalization: "wallin" (the original) or "total". See `NORMALIZATIONS`.
        t_start: when the run starts (SPAM time, now = 0, so negative). None lets SPAM's search choose,
            as in the original (see `timing`).
        r_half1, r_half2: each galaxy's half-mass radius (SPAM distance units). The unit galaxy's profile
            is stretched to it at the same total mass, so the force, the disk's starting speeds and
            dynamical friction (which reads the primary's tables) all follow. None keeps the unit
            galaxy's own size (`half_mass_radius`, about 0.47), the original. Giving either needs
            far_force="inverse_square".
        far_force: "wallin" (the original) or "inverse_square". See `FAR_FORCES`.
        friction: "wallin" (the original), "chandrasekhar", "overlap" or "wallin_intent". See `FRICTIONS`.
            With "wallin" the strength is `lnl` in `mass_model`; with the others it is `ln_lambda`, and
            `lnl` is unused.
        ln_lambda: the Coulomb logarithm ln(Lambda) for every friction but "wallin" (0 turns friction
            off). Unused with "wallin".
        disk_power: how both disks' particles are spread when a run starts: their surface density falls
            as 1 / r**disk_power, from each disk's inner radius (0.05) to its `rout`. 1 (the default) is the
            original, 1/r, with as many particles in each ring of equal width. 0 is a uniform disk. A
            smaller value puts more of the particles in the outer disk, where tidal features come from.
            The particles have no mass, so only where they start changes: the centers' orbit, and the path
            of a particle from a given place, are the same.

    Returns:
        x, y, z, vx, vy, vz at the end of the run, shape (n1 + n2 + 1, 6). The last row is the
        secondary galaxy's center.
    """
    params = _check_params(params)
    _set_mass_model(mass_model, normalization)
    _set_sizes(r_half1, r_half2, far_force, mass_model, normalization)
    _set_friction(friction, ln_lambda)
    _set_disk_power(disk_power)
    _set_start(t_start)
    _seed(seed)
    return simr_interface.run_collision(params, potential, n1, n2, heat1, heat2, _heat_mode(heat_mode))


def run_snapshots(
    params: np.ndarray,
    times: np.ndarray | list[float],
    n1: int = 1000,
    n2: int = 1000,
    potential: int = EXTENDED,
    seed: int | None = None,
    heat1: float = 0.0,
    heat2: float = 0.0,
    heat_mode: str = "wallin",
    mass_model: dict[str, float] | None = None,
    normalization: str = "wallin",
    t_start: float | None = None,
    r_half1: float | None = None,
    r_half2: float | None = None,
    far_force: str = "wallin",
    disk_power: float = 1.0,
    friction: str = "wallin",
    ln_lambda: float = LN_LAMBDA,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one collision and return every particle at several moments of the same run.

    The run is `run_collision`'s, step for step; it is only looked at more than once. So one run gives
    the same encounter at many times, instead of one run per time.

    Args:
        times: the moments wanted, in SPAM time (now = 0), in increasing order, none before the run's
            start (`timing`'s "t_start"). Each is moved to the nearest step (steps are 0.001 apart).
            0 means the end of a full run, where `run_collision` stops. Times after 0 are the future: the
            run simply keeps stepping past now, to the last time asked for, which can be any time up to
            `SEARCH_WINDOW` (30, as far forward as the start-time search looks back). SPAM is only reliable up to
            about the first close pass and the tails it makes, so far-future moments deserve less trust.
        The rest: as in `run_collision`.

    Returns:
        states: x, y, z, vx, vy, vz at each moment, shape (len(times), n1 + n2 + 1, 6). In each, the last
            row is the secondary galaxy's center. A moment at the start is `initial_state`'s result, and a
            moment at 0 is `run_collision`'s, exactly.
        snap_times: SPAM's own time at each moment, shape (len(times),). They differ from `times` by the
            rounding to a step; the one for 0 is 1 to 2 steps past 0, as a full run's end is (so a time
            within 2 steps after 0 gives that same moment).
    """
    params = _check_params(params)
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if times.ndim != 1 or times.size == 0:
        raise ValueError(f"times must be a list of at least one time, got shape {times.shape}")
    if np.any(np.diff(times) < 0):
        raise ValueError("times must be in increasing order")
    run = timing(params, potential, mass_model, normalization, t_start, r_half1, r_half2, far_force, friction, ln_lambda)
    start, n_steps = run["t_start"], run["n_steps"]
    if not np.all(np.isfinite(times)) or times[0] < start - 0.5 * STEP:
        raise ValueError(f"times must be finite and not before the run's start ({start:.6g}): {times[0]!r}")
    if times[-1] > SEARCH_WINDOW:
        raise ValueError(f"times can't be later than {SEARCH_WINDOW:g}: {times[-1]!r}")
    steps = np.maximum(np.rint((times - start) / STEP), 0).astype(np.int32)
    steps[times == 0] = n_steps  # now: where a full run ends
    steps = np.maximum.accumulate(steps)  # a time just after 0 can't land before a full run's end
    _set_mass_model(mass_model, normalization)
    _set_sizes(r_half1, r_half2, far_force, mass_model, normalization)
    _set_friction(friction, ln_lambda)
    _set_disk_power(disk_power)
    _set_start(t_start)
    _seed(seed)
    return simr_interface.run_snapshots(params, potential, n1, n2, heat1, heat2, _heat_mode(heat_mode), steps)


def initial_state(
    params: np.ndarray,
    n1: int = 1000,
    n2: int = 1000,
    potential: int = EXTENDED,
    seed: int | None = None,
    heat1: float = 0.0,
    heat2: float = 0.0,
    heat_mode: str = "wallin",
    mass_model: dict[str, float] | None = None,
    normalization: str = "wallin",
    t_start: float | None = None,
    r_half1: float | None = None,
    r_half2: float | None = None,
    far_force: str = "wallin",
    disk_power: float = 1.0,
    friction: str = "wallin",
    ln_lambda: float = LN_LAMBDA,
) -> np.ndarray:
    """Set up one collision and return every particle at the start, before any step.

    Takes the same arguments as `run_collision`. With the same seed, this is exactly the state
    `run_collision` starts stepping from. `t_start=0` (allowed here only) places the same disks at the
    galaxies' current positions without any steps: the unperturbed galaxies.

    Returns:
        x, y, z, vx, vy, vz at the start time, shape (n1 + n2 + 1, 6). The last row is the
        secondary galaxy's center.
    """
    params = _check_params(params)
    _set_mass_model(mass_model, normalization)
    _set_sizes(r_half1, r_half2, far_force, mass_model, normalization)
    _set_friction(friction, ln_lambda)
    _set_disk_power(disk_power)
    _set_start(t_start, allow_now=True)
    _seed(seed)
    return simr_interface.initial_state(params, potential, n1, n2, heat1, heat2, _heat_mode(heat_mode))


def timing(
    params: np.ndarray,
    potential: int = EXTENDED,
    mass_model: dict[str, float] | None = None,
    normalization: str = "wallin",
    t_start: float | None = None,
    r_half1: float | None = None,
    r_half2: float | None = None,
    far_force: str = "wallin",
    friction: str = "wallin",
    ln_lambda: float = LN_LAMBDA,
) -> dict[str, float | int | bool]:
    """When a run starts, how many steps it takes, and what the start-time search found.

    Only the two galaxy centers are set up; nothing is stepped, so this is fast. Takes the same
    physics arguments as `run_collision` (no particles or seed are needed). With `t_start` given, the
    search doesn't run: "t_start" is that value, and the search's values are 0.

    Returns:
        "t_start": the start time a run uses (SPAM time units, now = 0).
        "n_steps": steps from t_start to the end of a run (1 to 2 steps past 0, as in basic_run).
        "start_fallback": True when t_start is SPAM's -5 fallback, used when the search's start was
            earlier than -12 or within one step of 0.
        "t_start_found": the search's start, before that fallback.
        "t_closest", "closest_distance", "closest_speed": the closest approach between the centers in
            the search's window (back to t = -30).
    """
    params = _check_params(params)
    _set_mass_model(mass_model, normalization)
    _set_sizes(r_half1, r_half2, far_force, mass_model, normalization)
    _set_friction(friction, ln_lambda)
    _set_start(t_start)
    start, n_steps, fallback, search = simr_interface.get_timing(params, potential)
    return {
        "t_start": float(start),
        "n_steps": int(n_steps),
        "start_fallback": bool(fallback),
        "t_start_found": float(search[0]),
        "t_closest": float(search[3]),
        "closest_distance": float(search[1]),
        "closest_speed": float(search[2]),
    }


def run_orbit(
    params: np.ndarray,
    n_steps: int | None = None,
    potential: int = EXTENDED,
    mass_model: dict[str, float] | None = None,
    normalization: str = "wallin",
    t_start: float | None = None,
    r_half1: float | None = None,
    r_half2: float | None = None,
    far_force: str = "wallin",
    friction: str = "wallin",
    ln_lambda: float = LN_LAMBDA,
) -> np.ndarray:
    """The secondary galaxy's center at every step of a run, with no particles.

    Args:
        params, potential, mass_model, normalization, t_start: as in `run_collision`.
        n_steps: how many steps to take from the start. None takes a full run's (`timing`'s n_steps),
            so the last row is where `run_collision` leaves the secondary's center.

    Returns:
        x, y, z, vx, vy, vz, t at the start and after each step, shape (n_steps + 1, 7).
    """
    params = _check_params(params)
    if n_steps is None:
        n_steps = timing(params, potential, mass_model, normalization, t_start, r_half1, r_half2, far_force, friction, ln_lambda)[
            "n_steps"
        ]
    _set_mass_model(mass_model, normalization)
    _set_sizes(r_half1, r_half2, far_force, mass_model, normalization)
    _set_friction(friction, ln_lambda)
    _set_start(t_start)
    return simr_interface.run_orbit(params, potential, n_steps)


def search_orbit(
    params: np.ndarray,
    potential: int = EXTENDED,
    mass_model: dict[str, float] | None = None,
    normalization: str = "wallin",
    r_half1: float | None = None,
    r_half2: float | None = None,
    far_force: str = "wallin",
    friction: str = "wallin",
    ln_lambda: float = LN_LAMBDA,
) -> np.ndarray:
    """The path SPAM's start-time search integrates: the secondary's center from now back to -30.

    The two centers are run backward from the model's position now, one step (0.001) at a time, to
    `-SEARCH_WINDOW`. A run is placed by stepping back along this same path, so its start lies on it.

    Returns:
        x, y, z, vx, vy, vz, t, one row per step from t = 0 back to -30, shape (about 30001, 7).
        Velocities are as in forward time.
    """
    params = _check_params(params)
    _set_mass_model(mass_model, normalization)
    _set_sizes(r_half1, r_half2, far_force, mass_model, normalization)
    _set_friction(friction, ln_lambda)
    nmax = int(SEARCH_WINDOW / STEP) + 3
    path, nrows = simr_interface.search_orbit(params, potential, nmax)
    return path[:nrows].copy()


def mass_profile(mass_model: dict[str, float] | None = None, normalization: str = "wallin") -> dict[str, np.ndarray]:
    """The unit galaxy's tables, as the integrator reads them.

    These are the unit galaxy's own tables: `r_half1`, `r_half2` and `far_force` don't change them (see
    `force` for the pull they give).

    Args:
        mass_model, normalization: as in `run_collision`.

    Returns:
        Arrays of shape (10000,), one row per table entry: "radius" (SPAM distance units, where the
        integrator picks that row), enclosed mass of "halo", "disk", "bulge" and "total" (for a galaxy
        of mass 1 in the 22 parameters), and "force", the acceleration a particle feels there.
        "rho" and "sigma2": the local density, dM/dr / (4 pi r**2), and the isotropic Jeans velocity
        dispersion squared, for a standard dynamical friction formula; both 0 past the edge (r = 2), and
        each row's value is at the row's far end, radius + 0.001. Wallin's friction reads other tables,
        which aren't these.
    """
    _set_mass_model(mass_model, normalization)
    nrows = simr_interface.mass_profile_size()
    names = ("radius", "halo", "disk", "bulge", "total", "force", "rho", "sigma2")
    return dict(zip(names, simr_interface.mass_profile(nrows)))


def overlap_profile(
    r_half1: float | None = None,
    r_half2: float | None = None,
    mass_model: dict[str, float] | None = None,
    normalization: str = "wallin",
) -> dict[str, np.ndarray]:
    """The overlap tables friction="overlap" reads, for two galaxies of mass 1 and these sizes.

    Args:
        r_half1, r_half2: each galaxy's half-mass radius, as in `run_collision`. None: the unit galaxy's.
        mass_model, normalization: as in `run_collision`.

    Returns:
        Arrays of shape (1201,): "radius", the distance between the centers (SPAM units), from 0 to the
        sum of the two edges (2 times each galaxy's size); "overlap", the integral of rho1 rho2 over all
        space (multiply by mass1 * mass2); "sigma2_1" and "sigma2_2", each halo's velocity dispersion
        squared weighted by the overlap (multiply by that galaxy's mass), 0 where the overlap is.
    """
    _set_mass_model(mass_model, normalization)
    unit = half_mass_radius(mass_model, normalization)
    scales = []
    for r_half in (r_half1, r_half2):
        if r_half is not None and not r_half > 0:
            raise ValueError(f"a half-mass radius must be greater than 0: {r_half!r}")
        scales.append(1.0 if r_half is None else float(r_half) / unit)
    npts = simr_interface.overlap_profile_size()
    names = ("radius", "overlap", "sigma2_1", "sigma2_2")
    return dict(zip(names, simr_interface.overlap_profile(npts, scales[0], scales[1])))


def half_mass_radius(mass_model: dict[str, float] | None = None, normalization: str = "wallin") -> float:
    """The radius holding half the unit galaxy's mass, in SPAM distance units (about 0.47 by default).

    This is the size a galaxy has when its `r_half1` or `r_half2` isn't given.
    """
    return _half_mass_radius(_mass_model_key(mass_model), normalization)


def force(
    r: np.ndarray | float,
    r_half: float | None = None,
    far_force: str = "wallin",
    mass_model: dict[str, float] | None = None,
    normalization: str = "wallin",
) -> np.ndarray:
    """The pull at each distance r from a galaxy of mass 1, exactly as a run computes it.

    Unlike `mass_profile`, this isn't limited to the table: it takes any distance, a galaxy size and the
    far-force setting.

    Args:
        r: distances from the galaxy's center (SPAM units), any shape.
        r_half: the galaxy's half-mass radius. None: the unit galaxy's own.
        far_force, mass_model, normalization: as in `run_collision`.

    Returns:
        The inward acceleration at each r, the same shape as r. Multiply by the galaxy's mass.
    """
    _set_mass_model(mass_model, normalization)
    _set_sizes(r_half, None, far_force, mass_model, normalization)
    r = np.asarray(r, dtype=float)
    scale = 1.0 if r_half is None else r_half / half_mass_radius(mass_model, normalization)
    return simr_interface.unit_force(r.ravel(), scale).reshape(r.shape)


def _check_params(params: np.ndarray) -> np.ndarray:
    params = np.asarray(params, dtype=float)
    if params.shape != (N_PARAMS,):
        raise ValueError(f"expected {N_PARAMS} parameters, got shape {params.shape}")
    return params


def _heat_mode(heat_mode: str) -> int:
    if heat_mode not in HEAT_MODES:
        raise ValueError(f"heat_mode must be one of {list(HEAT_MODES)}: {heat_mode!r}")
    return HEAT_MODES[heat_mode]


def _set_mass_model(mass_model: dict[str, float] | None, normalization: str) -> None:
    """Set the mass model in the Fortran. Called before every run, so one run's model can't leak into the next."""
    values = dict(MASS_MODEL_DEFAULTS)
    for name, value in (mass_model or {}).items():
        if name not in values:
            raise ValueError(f"unknown mass model value {name!r}; expected some of {list(values)}")
        values[name] = float(value)
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {list(NORMALIZATIONS)}: {normalization!r}")
    # The Fortran takes them by position, in MASS_MODEL_DEFAULTS' order
    ordered = np.array([values[name] for name in MASS_MODEL_DEFAULTS], dtype=float)
    simr_interface.set_mass_model(ordered, NORMALIZATIONS[normalization])


def _mass_model_key(mass_model: dict[str, float] | None) -> tuple:
    """A mass model as a hashable value, for the half-mass radius cache."""
    return tuple(sorted((mass_model or {}).items()))


@lru_cache(maxsize=256)
def _half_mass_radius(model_key: tuple, normalization: str) -> float:
    profile = mass_profile(dict(model_key), normalization)
    return float(np.interp(0.5 * profile["total"][-1], profile["total"], profile["radius"]))


def _set_sizes(
    r_half1: float | None,
    r_half2: float | None,
    far_force: str,
    mass_model: dict[str, float] | None,
    normalization: str,
) -> None:
    """Set both galaxies' sizes and the far force in the Fortran. Called before every run, like `_set_mass_model`."""
    if far_force not in FAR_FORCES:
        raise ValueError(f"far_force must be one of {list(FAR_FORCES)}: {far_force!r}")
    scales = [1.0, 1.0]
    if r_half1 is not None or r_half2 is not None:
        if far_force != "inverse_square":
            raise ValueError('r_half1 and r_half2 need far_force="inverse_square"')
        unit = half_mass_radius(mass_model, normalization)
        for i, r_half in enumerate((r_half1, r_half2)):
            if r_half is None:
                continue
            if not r_half > 0:
                raise ValueError(f"a half-mass radius must be greater than 0: {r_half!r}")
            scales[i] = float(r_half) / unit
    simr_interface.set_galaxy_sizes(scales[0], scales[1], FAR_FORCES[far_force])


def _set_friction(friction: str, ln_lambda: float) -> None:
    """Set dynamical friction's form in the Fortran. Called before every run, like `_set_sizes`."""
    if friction not in FRICTIONS:
        raise ValueError(f"friction must be one of {list(FRICTIONS)}: {friction!r}")
    if isinstance(ln_lambda, bool) or not isinstance(ln_lambda, (int, float, np.integer, np.floating)) \
            or not np.isfinite(ln_lambda) or ln_lambda < 0:
        raise ValueError(f"ln_lambda must be a finite number of at least 0: {ln_lambda!r}")
    simr_interface.set_friction(FRICTIONS[friction], float(ln_lambda))


def _set_disk_power(disk_power: float) -> None:
    """Set how the disks' particles are spread in the Fortran. Called before every run that builds disks."""
    if isinstance(disk_power, bool) or not isinstance(disk_power, (int, float, np.integer, np.floating))             or not np.isfinite(disk_power):
        raise ValueError(f"disk_power must be a finite number: {disk_power!r}")
    simr_interface.set_disk_power(float(disk_power))


def _set_start(t_start: float | None, allow_now: bool = False) -> None:
    """Set the start time in the Fortran, or clear it. Called before every run, so it can't leak.

    allow_now: accept t_start = 0 (only `initial_state`; a run starting now would take no real steps).
    """
    if t_start is None:
        simr_interface.set_start_time(0.0, 0)
    else:
        if not (t_start <= 0 if allow_now else t_start < 0):
            before = "now or before (0 or negative)" if allow_now else "before now (negative)"
            raise ValueError(f"t_start must be {before}: {t_start!r}")
        simr_interface.set_start_time(float(t_start), 1)


def _seed(seed: int | None) -> None:
    if seed is None:
        simr_interface.seed_from_system()
    else:
        simr_interface.set_seed(_seed_values(seed))


def _seed_values(seed: int) -> np.ndarray:
    """Expand one integer into the seed array the Fortran generator needs.

    `SeedSequence` turns any integer, even 0 or 1, into well-mixed values, so nearby seeds give
    unrelated particles.
    """
    size = simr_interface.seed_size()
    state = np.random.SeedSequence(seed).generate_state(size, dtype=np.uint32)
    return state.view(np.int32)
