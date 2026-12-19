"""Cut the original 32 kHz track to the camera, with wind and two impacts."""

from director import timeline
from pathlib import Path
from scipy import ndimage, signal
from scipy.io import wavfile
from scipy.interpolate import PchipInterpolator
import numpy as np
import sys

sr = 48000
spf = sr * 1001 / 60000
clock = timeline()
tick = np.arange(round(len(clock) * spf)) / spf
rng = np.random.default_rng(322776)


def when(f):
    return np.searchsorted(clock, f)


def env(*pairs):
    a, b = np.array(pairs).T
    return PchipInterpolator(a, b)(tick.clip(a[0], a[-1]))


def pulse(c, d):
    return np.exp(-0.5 * ((tick - c) / d) ** 2)


def pan(u):
    return np.sqrt(
        1 + np.broadcast_to(np.asarray(u)[:, None], (len(tick), 2)) * [-1, 1]
    )


def filt(x, f, kind="bandpass"):
    return signal.sosfilt(signal.butter(3, f, kind, fs=sr, output="sos"), x, axis=0)


def noise(l, h):
    x = filt(rng.normal(size=(len(tick), 2)), [l, h])
    return x / np.std(x)


def reverb(x, tail):
    s = np.arange(round(sr * tail)) / sr
    scatter = rng.normal(size=(len(s), 2))
    impulse = (
        filt(scatter, [103, 3800])
        * (np.minimum(s / 0.095, 1) * np.exp(-6.6 * s / tail) * (s > 0.04))[:, None]
    )
    impulse /= np.linalg.norm(impulse, axis=0)
    return signal.fftconvolve(x.mean(axis=1, keepdims=True), impulse, axes=0)[: len(x)]


def attack(c, level, decay, fund):
    s = (tick - c) * spf / sr
    age = np.maximum(0, s)
    env = np.exp(-age / decay) * (1 - np.exp(-age / 0.0018))
    # A short pitch drop, backed by the sound of air leaving the track.
    phase = 2 * np.pi * fund * (age + 0.026 * (1 - np.exp(-age / 0.02)))
    x = np.sin(phase) + 0.33 * np.sin(2 * phase) + 0.16 * np.sin(3 * phase)
    return (
        level
        * env[:, None]
        * (x[:, None] + 0.42 * noise(75, 500) * np.exp(-age / 0.043)[:, None])
    )


def mix(path):
    rate, src = wavfile.read(path)
    assert rate == 32000 and src.dtype == np.float32
    # Smooth the speed changes over a few output frames. Suppress the dry
    # track completely when sound would stall at a single sample.
    edges = np.r_[clock, 546] + 123
    a = np.arange(len(edges))
    pos = ndimage.gaussian_filter1d(
        np.pad(edges, (15, 15), mode="reflect", reflect_type="odd"), 2
    )[15:-15]
    f = PchipInterpolator(a, pos)(tick)
    speed = PchipInterpolator(a, pos).derivative()(tick)
    raw = signal.resample_poly(src.astype(float), 6, 1, window=("kaiser", 10), axis=0)
    dry = np.column_stack(
        [np.interp(f * 4 * spf, np.arange(len(raw)), x) for x in raw.T]
    )
    dry = filt(dry, 35, "highpass")
    k = when(275)
    contact = when(460)
    release = contact + 105
    ko = when(533)
    controls = env(
        (0, 0.92),
        (366, 0.94),
        (410, 0.59),
        (448, 0.5),
        (477, 0.65),
        (500, 0.94),
        (633, 0.94),
        (679, 0.68),
        (719, 0.43),
        (contact, 0.34),
        (release, 0.44),
        (904, 0.8),
        (952, 0.73),
        (976, 0.97),
        (ko, 0.8),
        (len(clock), 0.71),
    )
    gain = np.minimum(1, speed / 0.077) * controls
    direct = dry * gain[:, None]
    echo = (
        reverb(direct, 2.6)
        * env(
            (0, 0.066),
            (367, 0.07),
            (445, 0.21),
            (480, 0.22),
            (537, 0.066),
            (628, 0.066),
            (728, 0.35),
            (830, 0.22),
            (920, 0.15),
            (971, 0.08),
            (1030, 0.29),
        )[:, None]
    )
    # Air accelerates past the camera on each descent and rises during the orbit.
    gust = (
        0.56 * pulse(9, 24)
        + 0.38 * pulse(89, 10)
        + 0.47 * pulse(235, 6)
        + 0.65 * pulse(276, 19)
        + 0.54 * pulse(354, 7)
        + 0.63 * pulse(k - 13, 23)
        + 0.53 * pulse(489, 15)
        + 0.55 * pulse(649, 12)
        + 0.36 * pulse(716, 24)
        + 0.33 * pulse(784, 54)
        + 1.04 * pulse(820, 17)
        + 1.3 * pulse(release + 9, 8)
        + 0.55 * pulse(916, 20)
        + 0.9 * pulse(ko + 12, 21)
    )
    stereo = pan(
        env(
            (0, 0.31),
            (63, -0.23),
            (96, 0),
            (223, -0.36),
            (243, 0.36),
            (302, 0),
            (347, -0.4),
            (376, 0.3),
            (405, 0.13),
            (460, -0.42),
            (495, 0.25),
            (644, 0),
            (703, -0.31),
            (755, 0.06),
            (798, 0.49),
            (839, -0.57),
            (872, 0.29),
            (911, 0),
            (ko, 0.55),
            (ko + 25, -0.34),
        )
    )
    wind = (
        (0.029 * noise(86, 400) + 0.007 * noise(380, 2300) + 0.0018 * noise(2600, 7700))
        * stereo
        * (gust + 0.08)[:, None]
    )
    wind += noise(36, 78) * (0.005 + 0.017 * gust)[:, None]
    accent = (
        attack(k, 0.16, 0.22, 51)
        + attack(contact, 0.15, 0.34, 54)
        + attack(release + 3, 0.235, 0.21, 47)
        + attack(when(488), 0.088, 0.11, 78)
        + attack(ko, 0.185, 0.29, 47)
    )
    # Let the electric contact ring across the orbit, with a short quiet
    # interval before the stock-winning launch.
    dt = (tick - contact) * spf / sr
    ring = np.maximum(0, dt)
    voltage = np.sin(2 * np.pi * (180 * ring + 42 * ring**2))
    field = voltage * 0.009 + np.sin(2 * np.pi * (62 * ring + 13 * ring**2)) * 0.026
    charge = (np.minimum(1, ring * 12) * np.exp(-ring * 1.65) * field)[:, None] + noise(
        3100, 7600
    ) * (
        0.002 * (pulse(contact + 2, 3) + pulse(contact + 29, 2) + pulse(release - 6, 8))
    )[:, None]
    y = direct + echo + wind + accent + reverb(accent, 0.95) * 0.31 + charge
    y *= env((0, 0), (4, 1), (1019, 1), (1037, 0.63), (1054, 0))[:, None]
    assert np.isfinite(y).all()
    peak = abs(signal.resample_poly(y, 4, 1, axis=0)).reshape(len(tick), 8).max(axis=1)
    gain = 0.81 / np.maximum(0.81, ndimage.maximum_filter1d(peak, 1801, origin=445))
    y *= ndimage.gaussian_filter1d(gain, 80)[:, None]
    print(
        len(y),
        "peak",
        abs(signal.resample_poly(y, 4, 1, axis=0)).max(),
        "rms",
        np.round([c.std() for c in np.array_split(y, 35)], 3),
    )
    wavfile.write("master.wav", sr, y.astype("float32"))


if __name__ == "__main__":
    mix(Path(sys.argv[1]))
