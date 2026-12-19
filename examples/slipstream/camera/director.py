"""Slipstream. The clock indexes measured gameplay, the camera indexes film time."""

import numpy as np
from scipy.interpolate import CubicSpline
from skeleton import Skeleton, write
from scene import here, take, sheet
import sys


def timeline():
    clock = []
    for n in range(-123, 546):
        if n == 460:
            clock.extend([460] * 105)
        rate = 1
        for lo, hi, m in [
            (253, 258, 2),
            (258, 264, 3),
            (264, 269, 4),
            (269, 273, 6),
            (273, 275, 9),
            (275, 278, 4),
            (278, 284, 2),
            (437, 444, 2),
            (444, 451, 3),
            (451, 455, 5),
            (455, 459, 8),
            (459, 460, 13),
            (460, 461, 8),
            (461, 464, 5),
            (464, 471, 3),
            (471, 478, 2),
            (478, 484, 3),
            (484, 491, 4),
            (491, 500, 2),
            (526, 533, 2),
            (533, 537, 3),
            (537, 545, 4),
        ]:
            if lo <= n < hi:
                rate = m
                break
        # At these contacts the damage animation changes facing instantly.
        # Hold the last attack pose until the reaction, with a moving eye.
        if n in (274, 459):
            clock.extend([n] * rate)
        else:
            clock.extend(n + np.arange(rate) / rate)
    return np.array(clock)


# Source tick, azimuth, elevation, width, optical centre, field of view.
# Tuples give offsets in output frames on the same stopped tick.
shots = [
    [
        (-123, 68, 23, 197, 2, 43, 0, 42),
        (-102, 54, 14, 146, 1, 46, 0, 37),
        (-84, 33, 9, 116, -3, 52, 0, 33),
    ],
    [(-83, 32, 2, 33, -38, 62, 0, 30), (-57, 17, -6, 20, -38, 60, 0, 29)],
    [(-56, -41, 4, 26, 38, 47.5, 0, 30), (-36, -21, -7, 18.5, 37.7, 47, 0, 28)],
    [
        (-35, 14, 10, 124, -5, 46, 0, 33),
        (-21, 8, 7, 99, -4, 45, 0, 34),
        (-3, -1, 6, 71, 5, 42, 0, 35),
        (12, -11, 7, 64, 11, 46, 0, 36),
        (28, -21, 8, 81, 3, 50, 0, 36),
        (49, -16, 7, 76, -11, 45, 0, 34),
        (65, -5, 5, 74, -14, 48, 0, 35),
        (84, 7, 3, 67, -2, 43, 0, 37),
        (96, 14, 4, 77, 9, 43, 0, 37),
        (105, 20, 7, 91, 21, 45, 0, 36),
        (118, 24, 13, 84, 47, 46, 0, 37),
        (131, 26, 15, 82, 62, 46, 0, 39),
        (145, 24, 13, 110, 71, 27, 0, 41),
        (157, 17, 8, 110, 74, 5, 0, 40),
        (173, 6, 5, 84, 71, -6, 0, 35),
        (190, -9, 6, 60, 68, -6, 0, 32),
        (208, -21, 9, 56, 77, -6, 0, 34),
        (219, -28, 11, 57, 80, -1, 0, 36),
        (226, -30, 10, 72, 84, 1, 0, 37),
        (234, -29, 7, 87, 93, 2, 0, 36),
        (243, -22, 6, 78, 86, 5, 0, 34),
        (248, -17, 6, 68, 85, 5, 0, 33),
    ],
    [
        (249, 55, 10, 62, 84, 5, 0, 34),
        (260, 45, 8, 54, 81, 4, 0, 35),
        (267, 26, 6, 51, 80, 6, 0, 38),
        (272, 2, 5, 45, 82, 7, 0, 40),
        (275, -26, 4, 42, 84, 8, 0, 38),
        (281, -46, 6, 50, 87, 8, 0, 37),
        (294, -49, 11, 65, 88, 11, 0, 38),
        (311, -26, 9, 63, 82, 15, 0, 36),
        (331, -7, 6, 56, 74, 22, 0, 34),
        (344, 4, 6, 61, 73, 25, 0, 32),
        (353, 8, 5, 62, 70, 29, 0, 32),
        (364, 10, 4, 60, 68, 35, 0, 33),
        (376, 10, 4, 65, 69, 32, 0, 34),
        (390, 5, 7, 63, 72, 26, 0, 34),
        (406, -6, 9, 57, 66, 22, 0, 34),
        (418, -14, 11, 68, 70, 21, 0, 37),
        (430, -21, 13, 87, 82, 19, 0, 40),
        (440, -29, 12, 81, 78, 10, 0, 41),
        (448, -39, 5, 59, 77, 9, 0, 39),
        (454, -49, -1, 48, 79, 16, 0, 37),
        (458, -57, -4, 45, 82, 17, 0, 34),
        (460, -47, -5, 41, 83, 18, 0, 33),
        ((460, 20), -18, -9, 34, 83, 19.8, 0, 35),
        ((460, 47), 64, -12, 31, 83, 19.5, 0, 41),
        ((460, 72), 166, 14, 34, 83, 19, 0, 45),
        ((460, 95), 261, 23, 41, 83, 18, 0, 39),
        ((460, 105), 298, 16, 47, 82, 17, 0, 35),
        (463, 336, 6, 58, 77, 17, 0, 33),
        (467, 351, 2, 76, 64, 18, 0, 34),
        (472, 361, 2, 93, 49, 24, 0, 36),
        (479, 368, 3, 66, 46, 37, 0, 37),
        (484, 372, 1, 62, 48, 40, 0, 37),
        (490, 370, 0, 80, 53, 36, 0, 34),
        (497, 366, 1, 102, 60, 34, 0, 33),
        (508, 361, 5, 140, 72, 21, 0, 31),
        (521, 354, 6, 163, 83, 8, 0, 32),
        (532, 352, 5, 170, 91, 5, 0, 33),
        (537, 353, 4, 163, 83, 4, 0, 33),
        (545, 358, 2, 147, 69, 3, 0, 34),
    ],
]


def motion(t):
    ids = np.flatnonzero((t % 1 != 0) & (t < 533))
    sub = Skeleton("match.bones", 240, 535).sample(t[ids])
    # One-sided tangents into the two holds. Interpolating through the
    # facing flip would turn a defender's whole body through 180 degrees.
    for end in (274, 459):
        mask = (t[ids] > end - 4) & (t[ids] < end)
        sub[mask] = Skeleton("match.bones", end - 16, end).sample(t[ids][mask])
    write("motion.dat", 10000 + ids, sub)


def camera(t):
    path = []

    def idx(x):
        f, n = x if isinstance(x, tuple) else (x, 0)
        return np.searchsorted(t, f) + n

    for shot in shots:
        keys = np.array([[idx(x), *p] for x, *p in shot])
        rng = np.arange(int(keys[0, 0]), int(keys[-1, 0]) + 1)
        path.append(CubicSpline(keys[:, 0], keys[:, 1:], bc_type="natural")(rng))
    result = np.vstack(path)
    assert len(result) == len(t)
    return result


if __name__ == "__main__":
    tag = sys.argv[1]
    t = timeline()
    p = camera(t)
    motion(t)
    print("frames", len(t), flush=True)
    take(
        tag,
        np.floor(t + 0.5),
        p,
        q=2,
        audit=1,
        SUBPOSE=str(here / "motion.dat"),
        BONES_LOG=str(here / (tag + ".bones")),
    )
    for i in range(0, len(t), 240):
        sheet(
            tag, range(i, min(len(t), i + 240), 8), tile=5, size=260, out=str(i // 240)
        )
