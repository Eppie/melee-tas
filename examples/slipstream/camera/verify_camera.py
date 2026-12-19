"""Compare rendered poses with Slippi at every game tick and with the rig in between."""

from director import timeline
import numpy as np


def joints(path):
    return np.loadtxt(path, dtype=np.float32).reshape(-1, 136, 18)[:, :, 6:]


def check(tag):
    t = timeline()
    draw = np.loadtxt(tag + ".draw", dtype=int)[:, 0]
    rendered = joints(tag + ".bones")[: len(t)]
    target = joints("match.bones")[draw + 123]
    p = np.fromfile(
        "motion.dat", dtype=[("id", "<i4"), ("n", "<i4"), ("bones", "<f4", (136, 12))]
    )
    target[p["id"] - 10000] = p["bones"]
    err = np.abs(rendered - target).max(axis=(1, 2))
    print(
        tag,
        "transforms",
        err.shape[0] * 136,
        "diffs",
        np.sum(err > 0),
        err.max(),
        np.where(err > 0)[0][:10],
    )
    np.testing.assert_array_equal(rendered, target)


if __name__ == "__main__":
    check("lens00")
    check("lens01")
