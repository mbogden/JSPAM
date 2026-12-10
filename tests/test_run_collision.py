"""Checks that the Python interface gives the same answer as the original Fortran program."""

import numpy as np
import pytest

import jspam

# Model SDSS 587722984435351614 from archive/data.txt (the first 22 values).
PARAMS = np.array(
    [
        -9.93853, -4.5805, 15.43348, -1.54025, -2.97899, 4.69234, 34.41671, 29.49607, 2.97913, 4.2501, 301.0,
        35.5, 310.80745, 321.98757, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
)  # fmt: skip

# Last row of a.101 from the original `basic_run "<model string>"`, built with -O3.
EXPECTED_LAST_ROW = [
    -0.99400701e01, -0.45834789e01, 0.15438172e02, -0.15399158e01, -0.29788359e01, 0.46918210e01,
]  # fmt: skip


def test_matches_original_program():
    final = jspam.run_collision(PARAMS)
    assert final.shape == (2001, 6)
    assert np.isfinite(final).all()
    np.testing.assert_allclose(final[-1], EXPECTED_LAST_ROW, rtol=1e-5, atol=1e-6)


def test_second_run_gives_same_orbit():
    first = jspam.run_collision(PARAMS, n1=10, n2=5)
    second = jspam.run_collision(PARAMS, n1=10, n2=5)
    np.testing.assert_allclose(first[-1], second[-1], rtol=1e-12)


def test_particle_count_does_not_change_orbit():
    final = jspam.run_collision(PARAMS, n1=10, n2=5)
    assert final.shape == (16, 6)
    np.testing.assert_allclose(final[-1], EXPECTED_LAST_ROW, rtol=1e-5, atol=1e-6)


def test_same_seed_gives_same_particles():
    first = jspam.run_collision(PARAMS, n1=50, n2=50, seed=7)
    second = jspam.run_collision(PARAMS, n1=50, n2=50, seed=7)
    np.testing.assert_array_equal(first, second)


def test_different_seeds_give_different_particles():
    first = jspam.run_collision(PARAMS, n1=50, n2=50, seed=7)
    second = jspam.run_collision(PARAMS, n1=50, n2=50, seed=8)
    assert not np.allclose(first[:-1], second[:-1])
    np.testing.assert_allclose(first[-1], second[-1], rtol=1e-12)  # the orbit has no random numbers


def test_no_seed_differs_each_run():
    seeded = jspam.run_collision(PARAMS, n1=50, n2=50, seed=7)
    first = jspam.run_collision(PARAMS, n1=50, n2=50)
    second = jspam.run_collision(PARAMS, n1=50, n2=50)
    assert not np.allclose(first[:-1], second[:-1])
    assert not np.allclose(first[:-1], seeded[:-1])  # an earlier seed doesn't carry over


def test_initial_state_then_run_in_one_process():
    start = jspam.initial_state(PARAMS, n1=10, n2=5, seed=3)
    final = jspam.run_collision(PARAMS, n1=10, n2=5, seed=3)
    assert start.shape == final.shape == (16, 6)
    assert not np.allclose(start, final)  # the run moved the particles


def test_heat_only_changes_starting_velocities():
    """With one seed, heat changes nothing but the disk velocities, by the kick SPAM adds."""
    heat = 0.4
    cold = jspam.initial_state(PARAMS, n1=2000, n2=2000, seed=5)
    hot = jspam.initial_state(PARAMS, n1=2000, n2=2000, seed=5, heat1=heat, heat2=heat)
    np.testing.assert_array_equal(hot[:, :3], cold[:, :3])  # positions
    np.testing.assert_allclose(hot[-1], cold[-1], rtol=1e-12)  # secondary's center
    kick = hot[:-1, 3:] - cold[:-1, 3:]
    # Wallin's heat: randm() * heat, so each component is in [0, heat) and the mean is heat / 2
    assert kick.min() >= -1e-12
    assert kick.max() < heat + 1e-12
    np.testing.assert_allclose(kick.mean(axis=0), heat / 2, rtol=0.05)


def test_centered_heat_has_no_drift():
    """Centered heat: same spread as Wallin's, but each kick is in [-heat/2, heat/2), with mean 0."""
    heat = 0.4
    cold = jspam.initial_state(PARAMS, n1=2000, n2=2000, seed=5)
    hot = jspam.initial_state(PARAMS, n1=2000, n2=2000, seed=5, heat1=heat, heat2=heat, heat_mode="centered")
    wallin = jspam.initial_state(PARAMS, n1=2000, n2=2000, seed=5, heat1=heat, heat2=heat)
    np.testing.assert_array_equal(hot[:, :3], cold[:, :3])  # positions
    kick = hot[:-1, 3:] - cold[:-1, 3:]
    assert kick.min() >= -heat / 2 - 1e-12
    assert kick.max() < heat / 2 + 1e-12
    np.testing.assert_allclose(kick.mean(axis=0), 0.0, atol=0.02 * heat)
    # The same random numbers, shifted by heat / 2: the two modes differ only by the drift
    np.testing.assert_allclose(wallin[:-1, 3:] - hot[:-1, 3:], heat / 2, rtol=1e-9)


def test_rejects_unknown_heat_mode():
    with pytest.raises(ValueError):
        jspam.run_collision(PARAMS, n1=10, n2=5, heat_mode="hot")


# --- Mass model ---------------------------------------------------------------------------------------

WALLIN_NORM = 7.13333  # Wallin's fixed normalization: the sum of the default masses

# A model from archive/data.txt (line 3) whose secondary passes close enough for dynamical friction
# (lnl) to change the orbit. In the SDSS model above it never gets close, so lnl has no effect there.
CLOSE_PARAMS = np.array(
    [
        1.08119, -1.66798, -2.06826, -0.18438, -0.39693, -0.02919, 0.51654, 0.36192, 0.94043, 0.43877, 12.97415,
        135.11902, 97.54035, 305.01225, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
)  # fmt: skip


def test_explicit_defaults_match_no_mass_model():
    default = jspam.run_collision(PARAMS, n1=10, n2=5, seed=1)
    explicit = jspam.run_collision(
        PARAMS, n1=10, n2=5, seed=1, mass_model=jspam.MASS_MODEL_DEFAULTS, normalization="wallin"
    )
    np.testing.assert_array_equal(default, explicit)


def test_wallin_normalization_total_is_not_one():
    """The true total at the defaults is about 7.101, so dividing by 7.13333 leaves 0.9955."""
    profile = jspam.mass_profile()
    np.testing.assert_allclose(profile["total"][-1], 0.99549, rtol=1e-4)


def test_total_normalization_is_one_whatever_the_masses():
    for mass_model in [{}, {"m_halo": 11.6}, {"m_bulge": 1.0, "h_disk": 2.0}]:
        profile = jspam.mass_profile(mass_model, normalization="total")
        np.testing.assert_allclose(profile["total"][-1], 1.0, rtol=1e-12)


def test_each_mass_value_reaches_its_own_component():
    """Guards against a swap: each value changes the part of the galaxy it names, and only that part."""
    base = jspam.mass_profile()
    # Masses, with Wallin's fixed divisor so each shows up directly
    bulge = jspam.mass_profile({"m_bulge": 0.6})
    np.testing.assert_allclose(bulge["bulge"][-1], 0.6 / WALLIN_NORM, rtol=1e-6)
    np.testing.assert_array_equal(bulge["halo"], base["halo"])
    np.testing.assert_array_equal(bulge["disk"], base["disk"])
    halo = jspam.mass_profile({"m_halo": 11.6})
    np.testing.assert_allclose(halo["halo"], 2 * base["halo"], rtol=1e-12)
    np.testing.assert_array_equal(halo["bulge"], base["bulge"])
    disk = jspam.mass_profile({"h_disk": 2.0})  # the disk's mass equals its scale length
    np.testing.assert_allclose(disk["disk"][-1], 2.0 / WALLIN_NORM, rtol=1e-2)
    np.testing.assert_array_equal(disk["halo"], base["halo"])
    # Shapes: h_bulge spreads the bulge without changing its mass
    wide_bulge = jspam.mass_profile({"h_bulge": 0.5})
    np.testing.assert_allclose(wide_bulge["bulge"][-1], base["bulge"][-1], rtol=1e-6)
    assert wide_bulge["bulge"][100] < base["bulge"][100]  # less of it inside r = 0.1
    np.testing.assert_array_equal(wide_bulge["halo"], base["halo"])
    # r_scale is the halo's core radius, but the whole table's radius grid is built from it too, so it
    # stretches every component (Wallin's design), while the integrator still reads rows at fixed distances
    stretched = jspam.mass_profile({"r_scale": 5.0})
    for component in ("halo", "disk", "bulge"):
        assert not np.allclose(stretched[component], base[component])


def test_lnl_changes_a_close_encounter():
    base = jspam.run_collision(CLOSE_PARAMS, n1=5, n2=5, seed=1, mass_model={"lnl": 0.0})
    friction = jspam.run_collision(CLOSE_PARAMS, n1=5, n2=5, seed=1, mass_model={"lnl": 0.5})
    assert np.abs(base[-1, :3] - friction[-1, :3]).max() > 1e-3


def test_mass_model_does_not_leak_into_the_next_run():
    first = jspam.run_collision(PARAMS, n1=10, n2=5, seed=1)
    jspam.run_collision(PARAMS, n1=10, n2=5, seed=1, mass_model={"m_halo": 11.6}, normalization="total")
    again = jspam.run_collision(PARAMS, n1=10, n2=5, seed=1)
    np.testing.assert_array_equal(first, again)


def test_rejects_unknown_mass_model_values():
    with pytest.raises(ValueError):
        jspam.mass_profile({"mhalo": 5.8})
    with pytest.raises(ValueError):
        jspam.mass_profile(normalization="unit")


def test_rejects_wrong_number_of_parameters():
    with pytest.raises(ValueError):
        jspam.run_collision(PARAMS[:5])


# --- Timing and orbits -------------------------------------------------------------------------------


def test_timing_matches_a_run():
    timing = jspam.timing(PARAMS)
    assert timing["t_start"] < 0
    assert timing["n_steps"] == int(-timing["t_start"] / 0.001) + 2
    assert not timing["start_fallback"]
    assert timing["t_start"] == timing["t_start_found"]
    assert timing["t_start"] < timing["t_closest"] < 0
    assert timing["closest_distance"] > 0 and timing["closest_speed"] > 0
    start = jspam.initial_state(PARAMS, n1=5, n2=5, seed=1)
    orbit = jspam.run_orbit(PARAMS, n_steps=0)
    np.testing.assert_array_equal(orbit[0, :6], start[-1])  # the same starting center
    np.testing.assert_allclose(orbit[0, 6], timing["t_start"])


def test_orbit_ends_where_a_run_leaves_the_secondary():
    orbit = jspam.run_orbit(PARAMS)
    final = jspam.run_collision(PARAMS, n1=10, n2=5, seed=1)
    assert orbit.shape == (jspam.timing(PARAMS)["n_steps"] + 1, 7)
    np.testing.assert_array_equal(orbit[-1, :6], final[-1])
    assert 0 <= orbit[-1, 6] < 0.0025  # 1 to 2 steps past now


def test_orbit_closest_approach_matches_timing():
    timing = jspam.timing(PARAMS)
    orbit = jspam.run_orbit(PARAMS)
    separation = np.linalg.norm(orbit[:, :3], axis=1)
    closest = separation.argmin()
    np.testing.assert_allclose(separation[closest], timing["closest_distance"], rtol=1e-3)
    np.testing.assert_allclose(orbit[closest, 6], timing["t_closest"], atol=0.01)


def test_orbit_uses_the_mass_model():
    heavy = jspam.run_orbit(PARAMS, mass_model={"r_scale": 5.0}, normalization="total")
    plain = jspam.run_orbit(PARAMS, n_steps=len(heavy) - 1, normalization="total")
    assert not np.allclose(heavy[-1, :3], plain[-1, :3])


# --- The search path and a given start time ----------------------------------------------------------


def test_search_orbit_goes_back_from_now():
    path = jspam.search_orbit(PARAMS)
    assert abs(len(path) - 30001) <= 2
    np.testing.assert_allclose(path[0, :6], PARAMS[:6])  # now, as given
    assert path[0, 6] == 0.0
    assert -30.002 < path[-1, 6] <= -30.0 + 0.001
    assert np.all(np.diff(path[:, 6]) < 0)


def test_search_orbit_closest_point_matches_timing():
    timing = jspam.timing(PARAMS)
    separation = np.linalg.norm(jspam.search_orbit(PARAMS)[:, :3], axis=1)
    np.testing.assert_allclose(separation.min(), timing["closest_distance"], rtol=1e-12)


def test_run_starts_on_the_search_path():
    timing = jspam.timing(PARAMS)
    path = jspam.search_orbit(PARAMS)
    # Placement steps back while t_start < t, so it takes ceil(-t_start / step) steps (one more than the
    # nearest row when t_start isn't a whole number of steps)
    row = int(np.ceil(-timing["t_start"] / jspam.STEP))
    start = jspam.run_orbit(PARAMS, n_steps=0)[0]
    np.testing.assert_allclose(start[:6], path[row, :6], rtol=1e-9, atol=1e-9)


def test_given_start_time():
    timing = jspam.timing(PARAMS, t_start=-8.0)
    assert timing["t_start"] == -8.0
    assert timing["n_steps"] == 8002
    assert not timing["start_fallback"]
    orbit = jspam.run_orbit(PARAMS, t_start=-8.0)
    assert orbit[0, 6] == -8.0
    np.testing.assert_allclose(orbit[-1, :6], PARAMS[:6], atol=0.02)  # still ends now
    path = jspam.search_orbit(PARAMS)
    np.testing.assert_allclose(orbit[0, :6], path[8000, :6], rtol=1e-9, atol=1e-9)


def test_start_time_does_not_leak_into_the_next_run():
    default = jspam.run_collision(PARAMS, n1=5, n2=5, seed=1)
    jspam.run_collision(PARAMS, n1=5, n2=5, seed=1, t_start=-8.0)
    np.testing.assert_array_equal(jspam.run_collision(PARAMS, n1=5, n2=5, seed=1), default)


def test_rejects_a_start_after_now():
    with pytest.raises(ValueError):
        jspam.timing(PARAMS, t_start=0.5)


def test_initial_state_at_now_is_unperturbed():
    start = jspam.initial_state(PARAMS, n1=50, n2=50, seed=3)
    now = jspam.initial_state(PARAMS, n1=50, n2=50, seed=3, t_start=0.0)
    # The secondary sits where the parameters put it, with no steps back
    np.testing.assert_array_equal(now[-1], PARAMS[:6])
    np.testing.assert_array_equal(now[:50], start[:50])  # the primary's disk is the same
    # The secondary's disk is the same draw, moved with its center
    np.testing.assert_allclose(now[50:100] - now[-1], start[50:100] - start[-1], rtol=1e-12, atol=1e-12)


def test_only_initial_state_accepts_a_start_of_now():
    with pytest.raises(ValueError):
        jspam.run_collision(PARAMS, n1=5, n2=5, seed=1, t_start=0.0)
    with pytest.raises(ValueError):
        jspam.initial_state(PARAMS, n1=5, n2=5, seed=1, t_start=0.5)


# --- Galaxy sizes and the far force -------------------------------------------------------------------

TOTAL = {"normalization": "total"}  # the unit galaxy has mass 1, so its pull times r**2 is the enclosed mass
INVERSE_SQUARE = {"far_force": "inverse_square", **TOTAL}


def circle_params(r0, total_mass=400.0):
    """Two equal galaxies with the secondary on a circle at r0, at Kepler's speed for their total mass."""
    speed = np.sqrt(total_mass / r0)
    model = [r0, 0, 0, 0, speed, 0, total_mass / 2, total_mass / 2, 1, 1, 0, 0, 0, 0]
    return np.array(model + [0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_default_sizes_and_far_force_are_the_original():
    default = jspam.run_collision(CLOSE_PARAMS, n1=10, n2=5, seed=1)
    explicit = jspam.run_collision(CLOSE_PARAMS, n1=10, n2=5, seed=1, r_half1=None, r_half2=None, far_force="wallin")
    np.testing.assert_array_equal(default, explicit)


def test_wallin_far_force_is_the_table_and_stops_falling_at_10():
    profile = jspam.mass_profile(**TOTAL)
    rows = np.array([300, 1000, 1900, 2100, 5000, 9990])
    r = rows / 1000 + 0.0005  # inside each row's bin
    np.testing.assert_array_equal(jspam.force(r, **TOTAL), profile["force"][rows])
    far = np.array([12.0, 20.0, 50.0])
    np.testing.assert_allclose(jspam.force(far, **TOTAL) * far**2, (far / 10) ** 2, rtol=1e-3)


def test_inverse_square_force_past_the_edge():
    """Past r = 2 all the unit galaxy's mass is inside, so its pull times r**2 is 1 at every distance."""
    r = np.array([2.0005, 2.1, 5.0, 9.99, 10.01, 12.0, 20.0, 50.0, 500.0])
    pull = jspam.force(r, **INVERSE_SQUARE) * r**2
    np.testing.assert_allclose(pull, 1.0, rtol=1e-6)  # the table's own total is 1 to about 1e-7
    np.testing.assert_allclose(pull, pull[0], rtol=1e-12)  # and it's the same at every distance


def test_inverse_square_changes_nothing_inside_the_edge():
    r = np.linspace(0.01, 1.999, 500)
    np.testing.assert_array_equal(jspam.force(r, **INVERSE_SQUARE), jspam.force(r, **TOTAL))


def test_inverse_square_joins_the_table():
    """No jump at the edge, and between the edge and r = 10 it's the table's force without its rows' steps."""
    edge = np.array([1.9995, 2.0005])
    pull = jspam.force(edge, **INVERSE_SQUARE) * edge**2
    np.testing.assert_allclose(pull[0], pull[1], rtol=1e-3)
    r = np.linspace(2.001, 9.999, 2000)
    np.testing.assert_allclose(jspam.force(r, **INVERSE_SQUARE), jspam.force(r, **TOTAL), rtol=1e-3)


def test_circular_orbits_past_10_fall_in_only_with_wallins_far_force():
    for r0 in [12.0, 16.0, 25.0]:
        wallin = np.linalg.norm(jspam.search_orbit(circle_params(r0), **TOTAL)[:, :3], axis=1)
        fixed = np.linalg.norm(jspam.search_orbit(circle_params(r0), **INVERSE_SQUARE)[:, :3], axis=1)
        assert wallin.min() < 0.8 * r0
        np.testing.assert_allclose(fixed, r0, rtol=1e-5)


def test_half_mass_radius_holds_half_the_mass():
    half = jspam.half_mass_radius(**TOTAL)
    np.testing.assert_allclose(half, 0.468, atol=0.002)
    np.testing.assert_allclose(jspam.force(half, **TOTAL) * half**2, 0.5, atol=0.005)


def test_a_given_half_mass_radius_stretches_the_galaxy():
    """A galaxy of twice the size has the unit galaxy's enclosed mass at twice the distance."""
    half = jspam.half_mass_radius(**TOTAL)
    r = np.array([0.1, 0.5, 1.0, 1.9, 3.0, 3.9, 4.1, 8.0, 30.0])
    big = jspam.force(r, r_half=2 * half, **INVERSE_SQUARE)
    np.testing.assert_allclose(big * r**2, jspam.force(r / 2, **INVERSE_SQUARE) * (r / 2) ** 2, rtol=1e-12)
    np.testing.assert_allclose(big[-3:] * r[-3:] ** 2, 1.0, rtol=1e-6)  # its edge is at 4
    assert big[1] * r[1] ** 2 < jspam.force(r[1], **INVERSE_SQUARE) * r[1] ** 2  # less mass inside 0.5


def test_the_unit_galaxys_own_half_mass_radius_changes_nothing():
    half = jspam.half_mass_radius(**TOTAL)
    default = jspam.run_orbit(CLOSE_PARAMS, **INVERSE_SQUARE)
    given = jspam.run_orbit(CLOSE_PARAMS, r_half1=half, r_half2=half, **INVERSE_SQUARE)
    np.testing.assert_array_equal(default, given)


def test_each_galaxys_size_changes_the_orbit_in_its_own_way():
    half = jspam.half_mass_radius(**TOTAL)
    default = jspam.search_orbit(CLOSE_PARAMS, **INVERSE_SQUARE)
    primary = jspam.search_orbit(CLOSE_PARAMS, r_half1=2 * half, **INVERSE_SQUARE)
    secondary = jspam.search_orbit(CLOSE_PARAMS, r_half2=2 * half, **INVERSE_SQUARE)
    assert np.abs(primary - default).max() > 0.1
    assert np.abs(secondary - default).max() > 0.1
    assert np.abs(primary - secondary).max() > 0.1


def test_disk_speeds_follow_each_galaxys_size():
    """Each disk starts on circular orbits in its own galaxy's force: v**2 = mass * force * r."""
    half = jspam.half_mass_radius(**TOTAL)
    sizes = {"r_half1": 1.5 * half, "r_half2": 0.7 * half}
    state = jspam.initial_state(CLOSE_PARAMS, n1=100, n2=100, seed=1, t_start=0.0, **sizes, **INVERSE_SQUARE)
    disks = [(state[:100], CLOSE_PARAMS[6], sizes["r_half1"]), (state[100:200] - state[-1], CLOSE_PARAMS[7], sizes["r_half2"])]
    for disk, mass, r_half in disks:
        r = np.linalg.norm(disk[:, :3], axis=1)
        speed_squared = (disk[:, 3:] ** 2).sum(axis=1)
        np.testing.assert_allclose(speed_squared, mass * jspam.force(r, r_half=r_half, **INVERSE_SQUARE) * r, rtol=1e-10)


def test_friction_reaches_as_far_as_the_primarys_size():
    """Friction reads the primary's tables, whose density ends at its edge: r = 2, or 4 at twice the size."""
    half = jspam.half_mass_radius(**TOTAL)
    model = np.array([3, 0, 0, 0, np.sqrt(1.2 / 3), 0, 1.0, 0.2, 1, 1, 0, 0, 0, 0, 0.3, 0.3, 0, 0, 0, 0, 0, 0], dtype=float)

    def lnl_changes_the_orbit(**sizes):
        orbits = [
            jspam.run_orbit(model, n_steps=2000, t_start=-2.0, mass_model={"lnl": lnl}, **sizes, **INVERSE_SQUARE)
            for lnl in (0.0, 1.0)
        ]
        return not np.array_equal(*orbits)

    assert not lnl_changes_the_orbit()  # at r = 3, outside the unit galaxy
    assert lnl_changes_the_orbit(r_half1=2 * half)
    assert not lnl_changes_the_orbit(r_half2=2 * half)  # the secondary's size doesn't move the primary's edge


def test_local_density_holds_the_mass():
    """rho is the local density: 4 pi r**2 rho, summed out to r, gives back the enclosed mass that the
    gravity uses (force * r**2, which the original smooths inside r = 0.05)."""
    profile = jspam.mass_profile(**TOTAL)
    r = profile["radius"][:2000] + 0.001  # each row's value is at its far end
    enclosed = np.cumsum(4 * np.pi * r**2 * profile["rho"][:2000] * 0.001)
    gravity_mass = profile["force"][:2000] * r**2
    rows = np.array([100, 300, 469, 1000, 1500, 1998])
    # central differences telescope: the sum to row j is the mass halfway between rows j and j + 1
    halfway = 0.5 * (gravity_mass[rows] + gravity_mass[rows + 1])
    np.testing.assert_allclose(enclosed[rows], halfway, rtol=2e-4)
    np.testing.assert_allclose(gravity_mass[rows[1:]], profile["total"][rows[1:]], rtol=1e-6)  # table rounding
    np.testing.assert_array_equal(profile["rho"][2000:], 0.0)
    assert (profile["rho"][:2000] > 0).all()


def test_jeans_dispersion_obeys_the_jeans_equation():
    """d(rho sigma**2)/dr = -rho M / r**2, and sigma**2 is 0 at the edge and past it."""
    profile = jspam.mass_profile(**TOTAL)
    r = profile["radius"][:2000] + 0.001
    rho, sigma2, mass = profile["rho"][:2000], profile["sigma2"][:2000], profile["total"][:2000]
    pressure = rho * sigma2
    slope = np.gradient(pressure, r)
    inside = slice(100, 1900)
    np.testing.assert_allclose(slope[inside], -(rho * mass / r**2)[inside], rtol=1e-2)
    assert sigma2[1999] == 0.0
    np.testing.assert_array_equal(profile["sigma2"][2000:], 0.0)
    # The standard values are far from Wallin's: at r = 1, sigma**2 is about 0.15 (step 1's 0.154)
    assert 0.1 < sigma2[999] < 0.2


def test_new_tables_follow_the_mass_model():
    wallin = jspam.mass_profile()
    total = jspam.mass_profile(normalization="total")
    ratio = wallin["total"][1999] / total["total"][1999]  # Wallin's divisor leaves 0.9955
    for name in ("rho", "sigma2"):
        np.testing.assert_allclose(wallin[name][:1999], ratio * total[name][:1999], rtol=1e-10)
    halo = jspam.mass_profile({"m_halo": 11.6}, normalization="total")
    assert not np.allclose(halo["rho"][:2000], total["rho"][:2000])


def test_sizes_and_far_force_do_not_leak_into_the_next_run():
    half = jspam.half_mass_radius(**TOTAL)
    before = jspam.run_orbit(PARAMS)
    jspam.run_orbit(PARAMS, r_half1=3 * half, r_half2=2 * half, **INVERSE_SQUARE)
    np.testing.assert_array_equal(jspam.run_orbit(PARAMS), before)


def test_rejects_bad_sizes_and_far_forces():
    with pytest.raises(ValueError):
        jspam.timing(PARAMS, far_force="point_mass")
    with pytest.raises(ValueError):
        jspam.timing(PARAMS, r_half1=1.0)  # a size needs far_force="inverse_square"
    with pytest.raises(ValueError):
        jspam.timing(PARAMS, r_half2=0.0, far_force="inverse_square")


def test_snapshots_end_matches_run_collision():
    states, times = jspam.run_snapshots(PARAMS, [0.0], n1=50, n2=50, seed=7)
    assert states.shape == (1, 101, 6) and times.shape == (1,)
    np.testing.assert_array_equal(states[0], jspam.run_collision(PARAMS, n1=50, n2=50, seed=7))
    assert 0 < times[0] < 3 * jspam.STEP  # a full run ends 1 to 2 steps past now


def test_snapshots_start_matches_initial_state():
    start = jspam.timing(PARAMS)["t_start"]
    states, times = jspam.run_snapshots(PARAMS, [start, 0.0], n1=50, n2=50, seed=7)
    np.testing.assert_array_equal(states[0], jspam.initial_state(PARAMS, n1=50, n2=50, seed=7))
    np.testing.assert_array_equal(states[1], jspam.run_collision(PARAMS, n1=50, n2=50, seed=7))
    assert times[0] == pytest.approx(start, abs=1e-9)


def test_snapshots_follow_the_orbit():
    """Each snapshot's last row is the secondary's center at that step of run_orbit."""
    orbit = jspam.run_orbit(PARAMS)
    start = orbit[0, 6]
    wanted = [start + 1.0, start + 2.5, -1.0, 0.0]
    states, times = jspam.run_snapshots(PARAMS, wanted, n1=20, n2=20, seed=3)
    for state, time, asked in zip(states[:-1], times[:-1], wanted[:-1]):
        row = int(round((asked - start) / jspam.STEP))
        np.testing.assert_array_equal(state[-1], orbit[row, :6])
        assert time == orbit[row, 6]
        assert abs(time - asked) <= 0.5 * jspam.STEP + 1e-9
    np.testing.assert_array_equal(states[-1][-1], orbit[-1, :6])


def test_snapshots_do_not_change_the_run():
    """Looking at a run part-way doesn't change where it ends, or the next run."""
    alone = jspam.run_collision(PARAMS, n1=50, n2=50, seed=7)
    states, _ = jspam.run_snapshots(PARAMS, [-3.0, -2.0, -1.0, 0.0], n1=50, n2=50, seed=7)
    np.testing.assert_array_equal(states[-1], alone)
    assert not np.allclose(states[0], states[1])
    np.testing.assert_array_equal(jspam.run_collision(PARAMS, n1=50, n2=50, seed=7), alone)


def test_snapshots_repeat_a_time():
    states, times = jspam.run_snapshots(PARAMS, [-1.0, -1.0], n1=10, n2=10, seed=1)
    np.testing.assert_array_equal(states[0], states[1])
    assert times[0] == times[1]


def test_snapshots_with_a_given_start():
    states, times = jspam.run_snapshots(PARAMS, [-4.0, 0.0], n1=20, n2=20, seed=5, t_start=-4.0)
    np.testing.assert_array_equal(states[0], jspam.initial_state(PARAMS, n1=20, n2=20, seed=5, t_start=-4.0))
    np.testing.assert_array_equal(states[1], jspam.run_collision(PARAMS, n1=20, n2=20, seed=5, t_start=-4.0))


def test_snapshots_go_past_now():
    """Times after 0 keep stepping the same run: the orbit run for that many steps passes through them."""
    start, n_steps = (jspam.timing(PARAMS)[k] for k in ("t_start", "n_steps"))
    states, times = jspam.run_snapshots(PARAMS, [0.0, 0.0015, 1.0, 2.5], n1=20, n2=20, seed=3)
    np.testing.assert_array_equal(states[0], jspam.run_collision(PARAMS, n1=20, n2=20, seed=3))
    np.testing.assert_array_equal(states[1], states[0])  # within 2 steps after 0: the full run's end
    orbit = jspam.run_orbit(PARAMS, n_steps=int(round((2.5 - start) / jspam.STEP)))
    for state, time, asked in zip(states[2:], times[2:], [1.0, 2.5]):
        row = int(round((asked - start) / jspam.STEP))
        assert row > n_steps
        np.testing.assert_array_equal(state[-1], orbit[row, :6])
        assert time == orbit[row, 6]
        assert abs(time - asked) <= 0.5 * jspam.STEP + 1e-9
    assert not np.allclose(states[2], states[3])


def test_snapshots_reach_the_latest_time_allowed():
    states, times = jspam.run_snapshots(PARAMS, [jspam.SEARCH_WINDOW], n1=3, n2=3, seed=1)
    assert np.isfinite(states).all()
    assert times[0] == pytest.approx(jspam.SEARCH_WINDOW, abs=jspam.STEP)


def test_snapshots_in_the_future_leave_the_next_run_alone():
    alone = jspam.run_collision(PARAMS, n1=20, n2=20, seed=3)
    jspam.run_snapshots(PARAMS, [3.0], n1=20, n2=20, seed=3)
    np.testing.assert_array_equal(jspam.run_collision(PARAMS, n1=20, n2=20, seed=3), alone)


@pytest.mark.parametrize("times", [[], [-1.0, -2.0], [1.0, 0.5], [-100.0, 0.0], [[-1.0, 0.0]], [float("nan")], [30.5]])
def test_snapshots_reject_bad_times(times):
    with pytest.raises(ValueError):
        jspam.run_snapshots(PARAMS, times, n1=5, n2=5, seed=1)


# --- disk_power: how the disk particles are spread ----------------------------------------------------

R_IN = 0.05  # SPAM's inner disk radius (parameters_module's rin1, rin2)


def _disk_radii(state, n1, n2):
    """Each disk's particles' distances from their own center."""
    return np.linalg.norm(state[:n1, :3], axis=1), np.linalg.norm(state[n1 : n1 + n2, :3] - state[-1, :3], axis=1)


def test_disk_power_1_is_the_original():
    args = dict(n1=30, n2=20, seed=4)
    np.testing.assert_array_equal(jspam.run_collision(PARAMS, disk_power=1.0, **args), jspam.run_collision(PARAMS, **args))
    np.testing.assert_array_equal(jspam.initial_state(PARAMS, disk_power=1, **args), jspam.initial_state(PARAMS, **args))


@pytest.mark.parametrize("power", [1.0, 0.5, 0.0, -1.0, 1.5])
def test_disk_power_sets_how_the_particles_are_spread(power):
    """Surface density 1 / r**power between the inner radius and rout: half the particles lie inside
    ((r_in**k + rout**k) / 2) ** (1 / k), with k = 2 - power."""
    n = 20000
    state = jspam.initial_state(PARAMS, n1=n, n2=n, seed=1, disk_power=power)
    k = 2.0 - power
    for radii, rout in zip(_disk_radii(state, n, n), (PARAMS[8], PARAMS[9])):
        assert radii.min() >= R_IN - 1e-9 and radii.max() <= rout + 1e-9
        expected = ((R_IN**k + rout**k) / 2) ** (1 / k)
        assert np.median(radii) == pytest.approx(expected, abs=0.02 * rout)


def test_a_smaller_disk_power_puts_more_particles_in_the_outer_disk():
    n = 5000
    outer = []
    for power in (1.0, 0.5, 0.0):
        radii = _disk_radii(jspam.initial_state(PARAMS, n1=n, n2=n, seed=1, disk_power=power), n, n)[0]
        outer.append(np.mean(radii > 0.5 * PARAMS[8]))
    assert outer[0] < outer[1] < outer[2]
    assert outer == pytest.approx([0.50, 0.65, 0.75], abs=0.03)


def test_disk_power_leaves_the_centers_alone():
    args = dict(n1=30, n2=20, seed=4)
    spread, original = jspam.run_collision(PARAMS, disk_power=0.0, **args), jspam.run_collision(PARAMS, **args)
    np.testing.assert_array_equal(spread[-1], original[-1])
    assert not np.allclose(spread[:-1], original[:-1])


def test_disk_power_reaches_snapshots():
    args = dict(n1=30, n2=20, seed=4, disk_power=0.0)
    start = jspam.timing(PARAMS)["t_start"]
    states, _ = jspam.run_snapshots(PARAMS, [start, 0.0], **args)
    np.testing.assert_array_equal(states[0], jspam.initial_state(PARAMS, **args))
    np.testing.assert_array_equal(states[1], jspam.run_collision(PARAMS, **args))


def test_disk_power_does_not_leak_into_the_next_run():
    args = dict(n1=30, n2=20, seed=4)
    before = jspam.run_collision(PARAMS, **args)
    jspam.run_collision(PARAMS, disk_power=0.0, **args)
    np.testing.assert_array_equal(jspam.run_collision(PARAMS, **args), before)


@pytest.mark.parametrize("power", [float("nan"), float("inf"), "1", None, True])
def test_rejects_a_bad_disk_power(power):
    with pytest.raises(ValueError, match="disk_power"):
        jspam.initial_state(PARAMS, n1=5, n2=5, seed=1, disk_power=power)


# --- Dynamical friction ------------------------------------------------------------------------------


def _wallin_reference_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent / "make_wallin_reference.py"
    spec = importlib.util.spec_from_file_location("make_wallin_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path.parent / "data" / "wallin_reference.npz"


def test_wallin_friction_is_unchanged():
    """Runs, snapshots, orbits and timing with Wallin's friction equal, bit for bit, those saved from
    JSPAM 3856a78, before the "chandrasekhar" mode was added (tests/make_wallin_reference.py)."""
    module, path = _wallin_reference_module()
    saved = np.load(path)
    now = module.reference()
    assert sorted(now) == sorted(saved.files)
    for name in saved.files:
        np.testing.assert_array_equal(now[name], saved[name], err_msg=name)


CHANDRA = {"friction": "chandrasekhar", **INVERSE_SQUARE}


def test_wallin_friction_is_the_default():
    default = jspam.run_collision(CLOSE_PARAMS, n1=10, n2=5, seed=1)
    explicit = jspam.run_collision(CLOSE_PARAMS, n1=10, n2=5, seed=1, friction="wallin", ln_lambda=7.0)
    np.testing.assert_array_equal(default, explicit)  # ln_lambda is unused by Wallin's


def test_chandrasekhar_with_ln_lambda_0_is_no_friction():
    off = jspam.run_collision(CLOSE_PARAMS, n1=10, n2=5, seed=1, ln_lambda=0.0, **CHANDRA)
    wallin_off = jspam.run_collision(CLOSE_PARAMS, n1=10, n2=5, seed=1, mass_model={"lnl": 0.0}, **INVERSE_SQUARE)
    np.testing.assert_array_equal(off, wallin_off)


def test_chandrasekhar_changes_a_close_encounter_and_ignores_lnl():
    """A run is placed by going back from now and then forward, so every orbit ends at the model's
    position: friction shows in between. Going back undoes the new drag, so the end matches to round-off."""
    args = dict(t_start=-5.0, **CHANDRA)  # inside r = 2 from about -7.5 to -3.2
    off = jspam.run_orbit(CLOSE_PARAMS, ln_lambda=0.0, **args)
    on = jspam.run_orbit(CLOSE_PARAMS, **args)
    assert np.abs(off[1000, :3] - on[1000, :3]).max() > 1e-3
    np.testing.assert_allclose(on[-1, :6], off[-1, :6], atol=1e-8)
    np.testing.assert_array_equal(jspam.run_orbit(CLOSE_PARAMS, mass_model={"lnl": 0.5}, **args), on)


def test_chandrasekhar_reaches_the_start_time_search():
    off = jspam.search_orbit(CLOSE_PARAMS, ln_lambda=0.0, **CHANDRA)
    on = jspam.search_orbit(CLOSE_PARAMS, **CHANDRA)
    assert not np.array_equal(off, on)
    assert jspam.timing(CLOSE_PARAMS, **CHANDRA) != jspam.timing(CLOSE_PARAMS, ln_lambda=0.0, **CHANDRA)


def test_friction_does_not_leak_into_the_next_run():
    before = jspam.run_orbit(CLOSE_PARAMS)
    jspam.run_orbit(CLOSE_PARAMS, friction="chandrasekhar", ln_lambda=10.0)
    np.testing.assert_array_equal(jspam.run_orbit(CLOSE_PARAMS), before)


@pytest.mark.parametrize(
    "args", [{"friction": "standard"}, {"ln_lambda": -1.0}, {"ln_lambda": float("nan")}, {"ln_lambda": "3"}]
)
def test_rejects_bad_frictions(args):
    with pytest.raises(ValueError, match="friction|ln_lambda"):
        jspam.timing(PARAMS, **args)


# ---- friction "overlap" and "wallin_intent" (CHAR-1 step 2b) ----

def _overlap_reference(f_unit, s_a, pow_a, g_unit, s_b, pow_b, r):
    """The integral of f_A(x) g_B(x - r) over all space, in numpy, as init_overlap builds it: galaxy B as
    a stack of spheres, each sphere's average of f_A from the cumulative table Q(s) = int f(s') s' ds'."""
    x_row = np.arange(1, 2001) * 1e-3
    xs = np.r_[0.0, x_row] * s_a
    f = np.r_[f_unit[0], f_unit[:2000]] / s_a**pow_a
    q = np.r_[0.0, np.cumsum(0.5 * (f[1:] * xs[1:] + f[:-1] * xs[:-1]) * np.diff(xs))]
    a = (np.arange(2000) + 0.5) * 1e-3 * s_b
    w = 4 * np.pi * a**2 * np.interp(a / s_b, x_row, g_unit[:2000]) / s_b**pow_b * 1e-3 * s_b
    out = []
    for ri in r:
        if ri == 0:
            out.append(np.sum(w * np.interp(a, xs, f, right=0.0)))
        else:
            out.append(np.sum(w * (np.interp(ri + a, xs, q) - np.interp(np.abs(ri - a), xs, q)) / (2 * ri * a)))
    return np.array(out)


@pytest.mark.parametrize("r_halfs", [(None, None), (0.6, 0.3)])
def test_overlap_tables_match_their_numpy_version(r_halfs):
    unit = jspam.half_mass_radius()
    s1, s2 = [1.0 if h is None else h / unit for h in r_halfs]
    table = jspam.overlap_profile(*r_halfs)
    profile = jspam.mass_profile()
    rho, pressure = profile["rho"], profile["rho"] * profile["sigma2"]
    np.testing.assert_allclose(table["radius"][-1], 2 * (s1 + s2), rtol=1e-12)
    r = table["radius"][::50]
    o = _overlap_reference(rho, s1, 3, rho, s2, 3, r)
    np.testing.assert_allclose(table["overlap"][::50], o, rtol=1e-9, atol=1e-15)
    with np.errstate(invalid="ignore", divide="ignore"):
        s12 = np.where(o > 0, _overlap_reference(pressure, s1, 4, rho, s2, 3, r) / o, 0.0)
        s21 = np.where(o > 0, _overlap_reference(pressure, s2, 4, rho, s1, 3, r) / o, 0.0)
    np.testing.assert_allclose(table["sigma2_1"][::50], s12, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(table["sigma2_2"][::50], s21, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("r_halfs", [(None, None), (0.6, 0.3)])
def test_overlap_is_largest_at_0_falls_steadily_and_holds_both_masses(r_halfs):
    table = jspam.overlap_profile(*r_halfs)
    r, o = table["radius"], table["overlap"]
    assert o[0] == o.max() and o[-1] == 0.0
    assert np.all(np.diff(o) <= 1e-12 * o[0])
    # all of galaxy 1 against all of galaxy 2: the integral over every separation is the product of their
    # masses, each the density table's (just under 1 with Wallin's normalization)
    rho = jspam.mass_profile()["rho"][:2000]
    x = np.arange(1, 2001) * 1e-3
    mass = np.trapezoid(np.r_[0.0, 4 * np.pi * x**2 * rho], np.r_[0.0, x])
    assert 0.99 < mass < 1.0
    np.testing.assert_allclose(np.trapezoid(4 * np.pi * r**2 * o, r), mass**2, rtol=1e-3)


def test_overlap_of_a_tiny_galaxy_is_the_density_at_its_center():
    unit = jspam.half_mass_radius()
    table = jspam.overlap_profile(None, 0.005 * unit)
    rho = jspam.mass_profile()["rho"][:2000]
    x = np.arange(1, 2001) * 1e-3
    mass = np.trapezoid(np.r_[0.0, 4 * np.pi * x**2 * rho], np.r_[0.0, x])  # the tiny galaxy's mass
    for r in (0.3, 0.7, 1.2, 1.8):
        here = rho[int(round(r * 1000)) - 1]  # row j's value is at r = j / 1000
        np.testing.assert_allclose(np.interp(r, table["radius"], table["overlap"]), mass * here, rtol=5e-4)


def test_overlap_matches_monte_carlo():
    """Independent of the shell formula: the overlap is the mean of galaxy 1's density over galaxy 2's
    mass, sampled from galaxy 2's density with random directions."""
    table = jspam.overlap_profile(None, None)
    rho = jspam.mass_profile()["rho"][:2000]
    x = np.r_[0.0, np.arange(1, 2001) * 1e-3]
    dens = np.r_[rho[0], rho]
    mass = np.r_[0.0, np.cumsum(0.5 * np.diff(x) * (4 * np.pi * x[1:] ** 2 * dens[1:] + 4 * np.pi * x[:-1] ** 2 * dens[:-1]))]
    rng = np.random.default_rng(3)
    a = np.interp(rng.random(400_000), mass / mass[-1], x)
    mu = rng.uniform(-1.0, 1.0, a.size)
    for r in (0.5, 1.0, 2.0):
        values = np.interp(np.sqrt(r * r + a * a + 2 * r * a * mu), x, dens, right=0.0)
        error = values.std() / np.sqrt(values.size)
        assert abs(values.mean() - np.interp(r, table["radius"], table["overlap"])) < 4 * error


@pytest.mark.parametrize("friction", ["overlap", "wallin_intent"])
def test_new_frictions_change_a_close_encounter_and_undo_going_back(friction):
    args = dict(t_start=-5.0, friction=friction, **INVERSE_SQUARE)
    off = jspam.run_orbit(CLOSE_PARAMS, ln_lambda=0.0, **args)
    on = jspam.run_orbit(CLOSE_PARAMS, **args)
    assert np.abs(off[1000, :3] - on[1000, :3]).max() > 1e-4
    # Compared now, at t = 0: a run goes 1 to 2 steps past now, and the model is at r = 2.9, inside the
    # edges' sum (4), so "overlap" still acts in those last steps.
    now = np.argmin(np.abs(on[:, 6]))
    np.testing.assert_allclose(on[now, :6], off[now, :6], atol=1e-8)
    chandra = jspam.run_orbit(CLOSE_PARAMS, ln_lambda=0.0, **CHANDRA, t_start=-5.0)
    np.testing.assert_array_equal(off, chandra)  # ln_lambda 0: no friction in any of them


def test_overlap_tables_follow_the_sizes_and_the_mass_model():
    """Each run rebuilds the tables when the sizes or the mass model differ from the last ones built."""
    args = dict(friction="overlap", **INVERSE_SQUARE)
    before = jspam.run_orbit(CLOSE_PARAMS, **args)
    jspam.run_orbit(CLOSE_PARAMS, r_half1=0.6, r_half2=0.3, **args)
    jspam.run_orbit(CLOSE_PARAMS, mass_model={"m_halo": 3.0}, **args)
    jspam.overlap_profile(0.2, 0.9)
    np.testing.assert_array_equal(jspam.run_orbit(CLOSE_PARAMS, **args), before)
    assert not np.array_equal(jspam.run_orbit(CLOSE_PARAMS, r_half1=0.6, r_half2=0.3, **args), before)
