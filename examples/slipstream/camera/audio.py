"""Align the local native mix with the normal-speed camera clock."""

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile
from pathlib import Path

work = Path("ref")
trace = np.loadtxt(work / "camera.tsv")[:669]
N = len(trace)
assert N == 669 and np.array_equal(trace[:, 0], np.arange(669))
assert (trace[:, 1] == np.maximum(0, np.arange(669) - 123)).all()
raw = np.memmap(work / "mix.s32", dtype="<i4", mode="r").reshape(-1, 2)
offset = round(np.median(trace[:, -1] - trace[:, 0] * 32000 / 60))
error = np.abs(trace[:, -1] - trace[:, 0] * 32000 / 60 - offset)
print("audio", offset, error.max(), np.percentile(error, 99))
assert error.max() < 534
samples = round(N * 32000 / 60)
x = raw[offset : offset + samples].astype(float) / 32768
x = signal.resample_poly(x, 1001, 1000, axis=0, window=("kaiser", 10))[
    : round(N * 32000 * 1001 / 60000)
]
x *= 10 ** (-3.6 / 20)
peak = np.abs(signal.resample_poly(x, 4, 1, axis=0)).reshape(len(x), 8).max(axis=1)
lim = 10 ** (-1.7 / 20)
peak = ndimage.maximum_filter1d(peak, size=1281, origin=448)
x *= ndimage.gaussian_filter1d(lim / np.maximum(peak, lim), sigma=46)[:, None]
x[:300] *= np.sin(np.linspace(0, np.pi / 2, 300))[:, None] ** 2
x[-3200:] *= np.cos(np.linspace(0, np.pi / 2, 3200))[:, None] ** 2
print("peak", np.max(np.abs(x)), len(x))
wavfile.write(work / "game.wav", 32000, x.astype(np.float32))
