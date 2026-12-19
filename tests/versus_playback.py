"""Compare seeded Versus matches with Slippi Dolphin, without resync."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np

from arena import Match, blank
from melee_sim import Character, Stage
import publish
from viewer.records import data, records


def cases(seed, stocks):
    """A shuffled rotation covers all 26 fighters on each port in a pass."""
    roster = sorted(int(c) for c in Character)
    np.random.default_rng(seed).shuffle(roster)
    # Rotate by seven so reversing ports doesn't repeat the same matchup
    # halfway through the roster. Keep assignments independent of filtering.
    for i, stage in enumerate(Stage):
        players = (roster[i % len(roster)], roster[(i + 7) % len(roster)])
        yield Match(seed, stage.name, players, stocks=stocks)


def controller_inputs(match, frames):
    """Hold each direction for nine frames and pulse buttons and the C-stick."""
    rng = np.random.default_rng([match.seed, int(Stage[match.stage])])
    tape = blank(frames)
    for port in tape.T[:2]:
        for tick in range(123, frames, 9):
            x = rng.choice([-80, -55, 0, 55, 80])
            y = rng.choice([-65, 0, 0, 0, 65, 80])
            scale = 80 / max(80, np.hypot(x, y))
            port["main_x"][tick:tick+9] = int(x * scale)
            port["main_y"][tick:tick+9] = int(y * scale)
            port["buttons"][tick] = rng.choice([0, 0, 256, 512, 1024, 32])
            port["c_y"][tick+2:tick+4] = rng.choice([-80, 0, 0, 0, 80])
    return tape


def post_frames(path):
    buf = data(path)
    for code, start, end in records(buf):
        if code == 0x38:
            yield buf[start:end]


def compare(match, frames, folder):
    folder.mkdir()
    raw = folder / "sim.slp"
    native = folder / "native.slp"
    recording = folder / "record"
    tape = controller_inputs(match, frames)
    last, _ = publish.write(match, tape, raw, no_contest=True)
    with (folder / "playback.log").open("w") as log:
        def run(script, *args):
            result = subprocess.run(
                [sys.executable, script, *map(str, args)], cwd=publish.UTIL,
                stdout=log, stderr=subprocess.STDOUT,
            )
            if result.returncode:
                raise RuntimeError(f"{script} failed. See {log.name}")

        # Headless, no resync, regenerate SLP. Compare the raw recording
        # first so a later event-count mismatch cannot hide the first drift.
        run("capture.py", raw, recording, -123, last, 0, 0, 1)
        (generated,) = (recording / "generated").glob("*.slp")
        stats = publish.compare_states(raw, generated)
        # Check RNG, item timing, processed inputs and stage events before
        # combining the native-only fields with the original physical inputs.
        run("master.py", raw, recording, native)
        # A final export must preserve even render timing and object
        # addresses exactly. Check the bytes independently of Peppi.
        for saved, reference in zip(post_frames(native), post_frames(generated), strict=True):
            if saved != reference:
                frame = int.from_bytes(reference[1:5], "big", signed=True)
                raise ValueError(f"Native post-frame changed at frame {frame}")
    publish.check_inputs(match, tape[:last + 123], native)
    return stats


def main():
    parser = argparse.ArgumentParser(
        prog="./tas check-stages", description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("output", type=Path, help="new directory for replays and diagnostics")
    parser.add_argument("--seed", type=int, default=927401, help="match, roster and input seed")
    parser.add_argument("--frames", type=int, default=2400, help="input frames including countdown")
    parser.add_argument("--stocks", type=int, default=4, choices=range(1, 100), metavar="1-99",
                        help="stocks per fighter")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent playbacks")
    parser.add_argument("--stages", type=int, nargs="+", choices=[int(s) for s in Stage],
                        metavar="ID", help="limit to these Slippi stage IDs")
    args = parser.parse_args()
    if not (123 < args.frames <= 28680 and args.jobs > 0 and 0 <= args.seed < 2**32):
        parser.error("Expected 124–28680 frames, positive jobs and an unsigned 32-bit seed")
    stages = {Stage(s) for s in args.stages} if args.stages else set(Stage)
    output = args.output.resolve()
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Choose a new output directory. {output} already exists.")
    print(f"Seed {args.seed}, {args.stocks} stocks, up to {args.frames} input frames per match")

    def check(match):
        stage = Stage[match.stage]
        label = f"{int(stage)} {stage.name} " + "/".join(Character(c).name for c in match.chars)
        try:
            stats = compare(match, args.frames, output / str(int(stage)))
        except Exception as error:
            print(f"{label} FAIL {type(error).__name__} {error}", flush=True)
            return None
        print(f"{label} OK {stats['frames']} frames {stats['item_updates']} item updates "
              f"{stats['visibility_differences']} held visibility flags "
              f"{stats['object_addresses']} native object addresses", flush=True)
        return stats

    selected = (m for m in cases(args.seed, args.stocks) if Stage[m.stage] in stages)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(check, selected))
    passed = [s for s in results if s is not None]
    print(f"{len(passed)}/{len(results)} passed",
          sum(s["frames"] for s in passed), "frames",
          sum(s["item_updates"] for s in passed), "item updates",
          sum(s["visibility_differences"] for s in passed), "held visibility flags",
          sum(s["object_addresses"] for s in passed), "native object addresses")
    return int(len(passed) != len(results))


if __name__ == "__main__":
    sys.exit(main())
