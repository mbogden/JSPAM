"""Save runs with Wallin's friction, to check later changes leave it exactly as it was.

Run once, with the code from before the "chandrasekhar" friction mode (JSPAM 3856a78):

    python tests/make_wallin_reference.py

It writes tests/data/wallin_reference.npz, which `test_wallin_friction_is_unchanged` compares against.
Don't rerun it to make that test pass: the point is that the arrays come from the old code.
"""

from pathlib import Path

import numpy as np

import jspam

# A close pass from archive/data.txt (line 3), so friction changes the orbit (CLOSE_PARAMS in the tests)
CLOSE = np.array(
    [
        1.08119, -1.66798, -2.06826, -0.18438, -0.39693, -0.02919, 0.51654, 0.36192, 0.94043, 0.43877, 12.97415,
        135.11902, 97.54035, 305.01225, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
)  # fmt: skip

# Settings that reach every path friction touches: Wallin's defaults, and strong friction with both sizes,
# the far force and the "total" normalization changed
SETTINGS = {
    "default": {},
    "changed": {
        "mass_model": {"lnl": 0.5},
        "normalization": "total",
        "far_force": "inverse_square",
        "r_half1": 0.6,
        "r_half2": 0.3,
    },
}
EVERY = 50  # keep every 50th row of the orbits, so the file stays small


def reference() -> dict[str, np.ndarray]:
    arrays = {}
    for name, physics in SETTINGS.items():
        run = jspam.run_collision(CLOSE, n1=40, n2=40, seed=1, disk_power=0.5, **physics)
        arrays[f"{name}_final"] = run
        states, times = jspam.run_snapshots(CLOSE, [-1.0, 0.0, 2.0], n1=40, n2=40, seed=1, **physics)
        arrays[f"{name}_snapshots"] = states
        arrays[f"{name}_snapshot_times"] = times
        arrays[f"{name}_orbit"] = jspam.run_orbit(CLOSE, **physics)[::EVERY]
        arrays[f"{name}_search"] = jspam.search_orbit(CLOSE, **physics)[::EVERY]
        timing = jspam.timing(CLOSE, **physics)
        arrays[f"{name}_timing"] = np.array([float(timing[key]) for key in sorted(timing)])
    return arrays


if __name__ == "__main__":
    path = Path(__file__).parent / "data" / "wallin_reference.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **reference())
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")
