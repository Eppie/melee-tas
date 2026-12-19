"""A moving aperture, a short shutter and native particle timing."""

from concurrent.futures import ThreadPoolExecutor
from scipy.interpolate import PchipInterpolator, CubicSpline
from director import timeline, motion, camera, shots
from scene import take, here, lens
import numpy as np
import sys

N = 11
t = timeline()
knots = camera(t)
i = np.arange(len(t))


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def exposure(j):
    k = (j + 1) // 2
    sign = (-1) ** j
    rad = np.sqrt(max(0, k - 0.5) / (N // 2)) * sign
    a = 2.39996323 * k
    h, v = rad * np.cos(a), rad * np.sin(a)
    # Avoid sampling across a cut.
    shutter = PchipInterpolator(
        [0, 126, 267, 375, 445, 546, 678, 738, 807, 851, 936, 1054],
        [0.16, 0.1, 0.08, 0.135, 0.14, 0.09, 0.1, 0.2, 0.35, 0.24, 0.12, 0.09],
    )(i)
    for s in shots:
        cut = np.searchsorted(t, s[0][0])
        shutter[max(cut - 2, 0) : cut + 2] = 0
    ind = i + (k * 0.61803399 % 1) * sign * shutter * 0.5
    m = CubicSpline(i, lens(knots))(ind.clip(0, len(i) - 1))
    axis = unit(m[:, 3:6] - m[:, :3])
    right = unit(np.cross(axis, [0, 1, 0]))
    up = unit(np.cross(right, axis))
    distance = np.linalg.norm(m[:, :3] - m[:, 3:6], axis=1)
    # Primes for the two portraits, a deeper field for the track.
    radius = knots[:, 2] * PchipInterpolator(
        [
            0,
            39,
            40,
            66,
            67,
            87,
            88,
            161,
            281,
            362,
            371,
            372,
            440,
            500,
            636,
            702,
            774,
            845,
            906,
            949,
            1054,
        ],
        [
            0.001,
            0.0029,
            0.006,
            0.007,
            0.006,
            0.007,
            0.0028,
            0.0035,
            0.0027,
            0.0036,
            0.0034,
            0.0048,
            0.006,
            0.003,
            0.003,
            0.005,
            0.006,
            0.004,
            0.003,
            0.003,
            0.0012,
        ],
    )(i)
    delta = radius[:, None] * (right * h + up * v)
    m[:, :3] += delta
    m[:, 3:6] += delta
    pix = knots[:, 2] / 1928 * sign
    dx = (radius * h + ((k * 0.754877666) % 1 - 0.5) * pix * bool(k)) / distance
    dy = (radius * v + ((k * 0.569840291) % 1 - 0.5) * pix * bool(k)) / distance
    # The skeleton is already evaluated continuously. Blend the adjacent
    # particle draws at each subframe, preserving flashes on the real ticks.
    phase = (((j * 7 + N // 2) % N) + 0.5) / N
    return np.floor(t + phase), m, np.c_[10000 + i, dx, dy]


def render(j):
    times, m, shift = exposure(j)
    tag = "lens%02d" % j
    filename = here / (tag + ".lens")
    np.savetxt(filename, shift, fmt="%d %.9g %.9g")
    kw = dict(
        SUBPOSE=str(here / "motion.dat"), APERTURE_SHIFTS=str(filename), LP="3", AF="0"
    )
    if j < 2:
        kw["BONES_LOG"] = str(here / (tag + ".bones"))
    print("starting", tag, flush=True)
    take(tag, times, m, q=6, direct=True, audit=int(j == 0), tail="2", **kw)
    print("finished", tag, flush=True)


if __name__ == "__main__":
    motion(t)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(render, range(*map(int, sys.argv[1:]))))
