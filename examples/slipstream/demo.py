"""Play both sides of Slipstream from reset. Optionally export or compare the SLP."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import audit
from arena import Match, Engine
import publish

MATCH = Match(322776, "BIG_BLUE", (2, 1))
INPUTS = Path(__file__).with_name("inputs.npy")


def check_tape():
    # Reference from Dolphin post-frame records, excluding the reset frame.
    # Hash each field in turn, in frame then port order.
    rows = np.load(INPUTS, allow_pickle=False)
    with Engine(MATCH, threads=1) as engine:
        trace = engine.restart(rows)
    digest = hashlib.sha256()
    for key in ("action_id", "pos_x", "pos_y", "percent", "stocks"):
        digest.update(trace.p[key].astype("<f4").tobytes())
    if (
        digest.hexdigest()
        != "9582c8af8d94bca18803f737932f1196886e9ddef7592dc83a37efb1a2427b41"
    ):
        raise ValueError("Simulation diverged from the recorded Slipstream trajectory")
    print(
        "Matched both fighters on all 668 controller frames. Falcon takes the first stock on 533."
    )


def replay(out, native=False):
    rows = np.load(INPUTS, allow_pickle=False)
    if native:
        publish.native(MATCH, rows, out, verify=True, no_contest=True)
    else:
        publish.write(MATCH, rows, out, no_contest=True)
    game = publish.check_inputs(MATCH, rows, out)
    stats = audit.report(out)
    publish.clean(stats)
    for key, expected in {
        "frames": 669,
        "stocks": [4, 3],
        "trades": [460],
        "ko": [533],
    }.items():
        if stats[key] != expected:
            raise ValueError(f"{key} should be {expected}, got {stats[key]}")
    if game.frames.ports[0].leader.post.state[488 + 123].as_py() != 204:
        raise ValueError("Missing ceiling tech on frame 488")
    print("Big Blue, 669 frames. Trade on 460, ceiling tech on 488, KO on 533.")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write a new .slp file")
    parser.add_argument(
        "--compare", type=Path, help="check against an existing native replay"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="regenerate in Dolphin and test both resync modes",
    )
    args = parser.parse_args()
    if not (args.out or args.compare or args.verify):
        check_tape()
        return
    with TemporaryDirectory() as tmp:
        out = args.out or Path(tmp) / "Slipstream.slp"
        replay(out, args.verify)
        if args.compare:
            print("Matched", publish.compare_states(out, args.compare))
        if args.out:
            print("Saved", out)


if __name__ == "__main__":
    main()
