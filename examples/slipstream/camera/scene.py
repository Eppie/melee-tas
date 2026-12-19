import numpy as np, os, subprocess as sp, sys
from pathlib import Path

here = Path.cwd()
game = os.getenv("game")


def lens(s):
    a, e, w, x, y, z, fov = s.T[:7]
    d = w / (2 * np.tan(np.deg2rad(fov / 2)) * 1.21733332)
    a, e = np.deg2rad(a), np.deg2rad(e)
    return np.c_[
        x + d * np.sin(a) * np.cos(e),
        y + d * np.sin(e),
        z + d * np.cos(a) * np.cos(e),
        x,
        y,
        z,
        fov,
    ]


def take(
    tag, times, params, q=2, near=1, cut=0, audit=0, tail="1.2", direct=False, **env
):
    times = np.asarray(times, dtype=int)
    ids = 10000 + np.arange(len(times))
    cam = np.c_[
        ids,
        params if direct else lens(params),
        np.ones(len(times)),
        np.broadcast_to(near, len(ids)),
        np.broadcast_to(cut, len(ids)),
    ]
    np.savetxt(
        tag + ".plan",
        cam,
        fmt="%d %.10g %.10g %.10g %.10g %.10g %.10g %.10g %d %.7g %d",
    )
    np.savetxt(tag + ".draw", np.c_[times, ids], fmt="%d %d")
    start = times[0]
    end = min(times[-1] + 2, 545)
    cfg = dict(
        os.environ,
        HUD="350,450,-400,-350",
        CINEMA_LOCK="1",
        CINEMA=str(here / (tag + ".plan")),
        EXPOSURES=str(here / (tag + ".draw")),
        TAIL=tail,
        LP="9",
        AF="0",
    )
    cfg.update(env)
    sp.run(
        [
            sys.executable,
            "-B",
            str(Path(os.environ["view"]) / "capture.py"),
            game,
            str(here / tag),
            str(start),
            str(end),
            str(q),
            "0",
            str(audit),
        ],
        cwd=os.environ["view"],
        env=cfg,
        check=True,
    )
    tr = np.loadtxt(here / tag / "camera.tsv")
    print(tag, tr.shape, tr[:2, :3], tr[-3:, :3])
    np.testing.assert_array_equal(tr[: len(times), 1], times.clip(0))


def sheet(tag, nums, tile=5, size=272, offset=4, ratio=0.5625, out=""):
    files = [
        here / tag / "User/Dump/Frames" / f"framedump_{int(i) + offset}.png"
        for i in nums
    ]
    h = int(size * ratio)
    label = tag + out + ".jpg"
    p = sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-i",
            "-",
            "-vf",
            f"crop=iw:ih*0.75,scale={size}:{h},tile={tile}x{(len(nums) + tile - 1) // tile}:padding=2",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            label,
        ],
        stdin=sp.PIPE,
    )
    for f in files:
        p.stdin.write(f.read_bytes())
    p.stdin.close()
    assert p.wait() == 0
