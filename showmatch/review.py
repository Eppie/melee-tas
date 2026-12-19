"""View full, anonymous matches from ballot.py on the default camera.

The render path uses the same Dolphin picture queue as a live broadcast,
drained directly into ffmpeg. This records a full speed local viewing copy,
not a measurement of real-time performance. No generator or vote code is
imported, and the mapping back to versions stays closed until voting.
"""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import numpy as np

from arena import Engine, Match
import audit
import events
import paths
import publish


def queue(base):
    """Give each distinct recording one neutral ID, independent of the key."""
    files = {}
    groups = {}
    for f in sorted((base / "watch").glob("*/*.slp")):
        digest = audit.digest(f)
        files.setdefault(digest, f)
        groups.setdefault(f.parent.name, {})[f.stem] = digest
    names = {h: f"game-{i + 1:02d}" for i, h in enumerate(sorted(files))}
    return (
        {name: (h, files[h]) for h, name in names.items()},
        {p: {side: names[digest] for side, digest in v.items()} for p, v in groups.items()},
    )


def inputs(base, digest):
    with np.load(base / "inputs" / (digest + ".npz"), allow_pickle=False) as data:
        return Match(**json.loads(str(data["match"]))), data["inputs"]


def activity(match, pads, folder):
    """Full contact order, including both players' damage and position.
    Label what happened independently of who proposed the exchange.
    """
    with Engine(match, 1) as e:
        before = e.last.copy()
        t = e.advance(pads)
        history = paths.history(before, t)
        if len(t) != len(pads) or min(t.p.stocks[-1]) > 0:
            raise ValueError("Incomplete match")
    (folder / "timeline.txt").write_text(
        "".join(b.summary().rsplit(" ", 1)[0].rstrip() + "\n" for b in history)
    )
    current = []
    lines = []
    for b in history:
        if any(b.losses):
            current.append(
                f"[{b.frame} " + ("both" if all(b.losses) else "P1" if b.losses[0] else "P2") + "]"
            )
            lines.append(" ".join(current))
            current = []
            continue
        if b.kind == "respawn":
            continue
        moves = (
            "+".join(str(x) for x in b.moves if x)
            if b.actor == 2
            else (("" if b.actor == 0 else "-") + str(b.moves[b.actor]) if b.actor >= 0 else b.kind[:2])
        )
        flags = b.flags[0] | b.flags[1]
        marks = "".join(
            tag
            for flag, tag in (
                (events.PIVOT, "p"),
                (events.MOON, "m"),
                (events.WALL, "w"),
                (events.METEOR, "r"),
                (events.PS, "s"),
                (events.SLIDE, "l"),
                (events.EC, "e"),
                (events.TEETER, "t"),
                (events.NIL, "n"),
                (events.LEDGEDASH, "d"),
                (events.TRUE, "!"),
            )
            if flags & flag
        )
        current.append(f"{moves}{marks}/{b.duration}" if b.duration > 50 else f"{moves}{marks}")
    if current:
        lines.append(" ".join(current))
    (folder / "order.txt").write_text("\n".join(lines) + "\n")


def wait_for(player, ready):
    expiry = time.monotonic() + 15
    while not ready():
        player.check()
        if time.monotonic() >= expiry:
            raise RuntimeError("Missing picture during local review")
        time.sleep(0.002)


def encode(folder, source, match, pads):
    """Use the original input clock, no speed changes or cuts."""
    from screen import Player

    count = len(pads)
    with TemporaryDirectory(dir=folder) as scratch:
        work = Path(scratch)
        silent = work / "frames.mp4"
        player = Player(work, source, 256)
        try:
            q = player.screens
            q.allow(count, 0, True)
            wait_for(player, player.ready)
            w, h = q.state[6:]
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-s",
                f"{w}x{h}",
                "-r",
                "60",
                "-i",
                "pipe:0",
                "-an",
                "-vf",
                "scale=640:480:flags=lanczos,setsar=1",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-threads",
                "4",
                str(silent),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
                for row in range(count):
                    n = q.skip + row
                    wait_for(player, lambda: q.produced > n)
                    player.sample(row)
                    writer.stdin.write(ctypes.string_at(q.sample(n), w * h * 4))
                    q.release(n + 1)
                writer.stdin.close()
                if writer.wait():
                    raise RuntimeError("Review encoding failed")
            report = player.finish(count)
            phase = player.phase
        finally:
            player.close()
        native = work / "native.slp"
        subprocess.run(
            ["python3", "-B", "master.py", str(source), str(work), str(native)],
            cwd=publish.UTIL,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        publish.check_inputs(match, pads, native)
        outcome = publish.compare_states(source, native)
        if report["pictures"] != count or outcome["frames"] != count + 1:
            raise ValueError("Review length differs from original game")
        mix = np.fromfile(work / "mix.s32", dtype="<i4").reshape(-1, 2)
        length = round(count * 32000 / 60)
        samples = mix[phase : phase + length]
        if len(samples) != length:
            raise ValueError("Truncated game audio")
        pcm = np.clip(samples, -32768, 32767).astype("<i2")
        final = work / "complete.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(silent),
                "-f",
                "s16le",
                "-ar",
                "32000",
                "-ac",
                "2",
                "-i",
                "pipe:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(final),
            ],
            input=pcm.tobytes(),
            check=True,
        )
        frames = int(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "csv=p=0",
                    str(final),
                ]
            )
        )
        if frames != count:
            raise ValueError("Video lost game frames")
        native.replace(folder / "native.slp")
        (work / "pictures.npz").replace(folder / "pictures.npz")
        final.replace(folder / "full.mp4")
        checks = audit.report(folder / "native.slp")
        result = dict(
            driver=report["driver"],
            samples=report["samples"],
            frames=frames,
            source=audit.digest(source),
            video=audit.digest(folder / "full.mp4"),
            check=outcome,
            missed_techs=checks["miss_tech"],
            missed_lcancel=checks["miss_lcancel"],
        )
        (folder / "checked.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--video", action="store_true")
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    base = args.folder.resolve()
    games, groups = queue(base)
    if not games:
        p.error("No blind games here")
    out = base / "reviews"
    out.mkdir(exist_ok=True)
    (out / "order.json").write_text(json.dumps(groups, indent=2) + "\n")
    for code, (digest, replay) in games.items():
        if args.only and code not in args.only:
            continue
        folder = out / code
        folder.mkdir(exist_ok=True)
        m, tape = inputs(base, digest)
        publish.check_inputs(m, tape, replay)
        if not (folder / "timeline.txt").is_file():
            activity(m, tape, folder)
        if args.video:
            check = folder / "checked.json"
            if check.exists():
                info = json.loads(check.read_text())
                if info["source"] != digest or info["video"] != audit.digest(folder / "full.mp4"):
                    raise ValueError("Mismatched review file")
                continue
            encode(folder, replay, m, tape)
        print(code, len(tape), "pictures" if args.video else "inputs", flush=True)


if __name__ == "__main__":
    main()
