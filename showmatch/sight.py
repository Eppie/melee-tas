"""Independent checks for pictures, in addition to controller clocks.

A working HUD and a complete stream of camera updates can coexist with
a missing scene. Compare identical game frames against a separately decoded
software rendering. This is for testing and never delays live presentation.
"""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np

# Two material frames after Go and a sample every two seconds thereafter.
EARLY = (153, 166)


def wanted(row):
    return row in EARLY or (row >= 240 and row % 120 == 0)


def picture(screens, index):
    width, height = screens.state[6:]
    raw = (ct.c_uint8 * (width * height * 4)).from_address(screens.sample(index))
    rgb = np.ctypeslib.as_array(raw).reshape(height, width, 4)
    return rgb[3::8, 3::8, :3].copy()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, shots):
    if not shots:
        raise ValueError("No rendered pictures")
    np.savez_compressed(path, rows=np.asarray(list(shots)), pixels=np.stack(list(shots.values())))
    return dict(count=len(shots), sha256=digest(path))


def load(path, count, receipt):
    if digest(path) != receipt["sha256"]:
        raise ValueError("Picture evidence changed")
    with np.load(path, allow_pickle=False) as evidence:
        rows, pixels = evidence["rows"], evidence["pixels"]
    expected = [r for r in range(count) if wanted(r)]
    if (
        rows.tolist() != expected
        or len(pixels) != len(rows)
        or pixels.ndim != 4
        or pixels.shape[-1] != 3
        or pixels.dtype != np.uint8
        or receipt["count"] != len(rows)
    ):
        raise ValueError("Incomplete RGB trace")
    return dict(zip(expected, pixels))


def compare(seen, control):
    if not seen or seen.keys() != control.keys():
        raise ValueError("Both renderers must supply the same frames")
    tested = []
    for n in seen:
        a, b = seen[n], control[n]
        if a.shape != b.shape:
            raise ValueError("Picture dimensions differ")
        diff = np.abs(a.astype(np.int16) - b)
        # Hardware and llvmpipe can disagree on triangle edges and
        # texture rounding. A hidden stage changes most of the frame.
        tested.append(
            dict(
                frame=n - 122,
                mean=round(float(diff.mean()), 4),
                within4=round(float((diff.max(axis=-1) <= 4).mean()), 6),
            )
        )
    return dict(
        matches=all(x["mean"] < 3.0 and x["within4"] > 0.94 for x in tested), comparisons=tested
    )


def reference(replay, rows, *, focus=None):
    from screen import build
    from theater import Screens, Spectator

    if not rows:
        raise ValueError("No frames selected")
    result = {}
    with TemporaryDirectory() as work:
        q = Screens(slots=32)
        q.allow(max(rows), 0, True)
        viewer = None
        try:
            prev = os.environ.get("TAS_GL")
            try:
                os.environ["TAS_GL"] = "llvmpipe"
                viewer = Spectator(work, replay, realtime=False, binary=build(), screens=q, focus=focus)
            finally:
                if prev is None:
                    os.environ.pop("TAS_GL", None)
                else:
                    os.environ["TAS_GL"] = prev
            for i in range(max(rows) + q.skip + 1):
                deadline = time.monotonic() + 30
                while q.produced <= i:
                    if time.monotonic() >= deadline or viewer.p.poll() is not None or q.state[3]:
                        raise RuntimeError(f"Missing picture at {i - q.skip - 122}")
                    time.sleep(0.001)
                if i - q.skip in rows:
                    result[i - q.skip] = picture(q, i)
                q.release(i + 1)
        finally:
            q.state[2] = 1
            if viewer is not None:
                viewer.close()
            q.close()
    return result


def check(folder, *, full=False):
    folder = Path(folder)
    review = (folder / "checked.json").is_file()
    if review:
        meta = json.loads((folder / "checked.json").read_text())
        path = folder / "pictures.npz"
        count = meta["frames"]
        replay = folder / "native.slp"
    else:
        raw = json.loads((folder / "receipt.json").read_text())
        meta = raw["live"]["render"]
        path = folder / "dolphin" / "pictures.npz"
        count = meta["pictures"]
        replay = folder / meta["replay"]
    samples = load(path, count, meta["samples"])
    test = samples if full else {n: p for n, p in samples.items() if n in EARLY}
    focus = None
    if meta.get("focus"):
        focus = path.with_name("focus.bin")
        if (digest(focus) != meta["focus"]["positions"] or
                digest(focus.with_suffix(".plan")) != meta["focus"]["plan"]):
            raise ValueError("Camera evidence changed")
    report = compare(test, reference(replay, test, focus=focus))
    if focus:
        report["focus"] = meta["focus"]
    report.update(
        driver=meta["driver"], full=full, source=digest(replay), pictures=meta["samples"]["sha256"]
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path, nargs="+")
    p.add_argument("--full", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = {}
    if a.out.is_file():
        result = json.loads(a.out.read_text())
    bad = []
    for game in a.games:
        key = str(game.resolve())
        before = result.get(key, {})
        replay = game / ("native.slp" if (game / "checked.json").is_file() else "as-seen.slp")
        path = (game if (game / "checked.json").is_file() else game / "dolphin") / "pictures.npz"
        if (
            before.get("matches")
            and before["source"] == digest(replay)
            and before["pictures"] == digest(path)
            and not before.get("focus")
            and not path.with_name("focus.bin").exists()
            and (before["full"] or not a.full)
        ):
            continue
        record = check(game, full=a.full)
        result[key] = record
        errors = record["comparisons"]
        print(
            game,
            record["matches"],
            len(errors),
            "samples, worst RGB delta",
            max(r["mean"] for r in errors),
            flush=True,
        )
        if not record["matches"]:
            bad.append(game.name)
        f = a.out.with_suffix(".partial")
        f.write_text(json.dumps(result, indent=2) + "\n")
        f.replace(a.out)
    if bad:
        raise SystemExit(f"Unexpected pictures in {bad}")
