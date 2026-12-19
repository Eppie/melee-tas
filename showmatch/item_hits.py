"""Bind projectile exchanges to the actual winning body collisions.

A projectile can disappear on the tick it deals damage. Its last visible
position, the shooter's animation, and the nearest item are not reliable
identifiers. Recheck chosen exchanges in the serial simulator, including
the exact spawn and owner at the point of contact.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from arena import Engine, Match


# ItemKind in melee/it/forward.h. At impact a reflected shot can already
# be free of its launcher's animation, or even belong to the other port.
ITEM_NAMES = {
    48: "Fireball", 49: "Megavitamin", 50: "Final Cutter beam", 51: "Hammer",
    54: "laser", 55: "laser", 56: "Illusion", 57: "Phantasm",
    58: "Bomb", 59: "Bomb", 60: "Boomerang", 61: "Boomerang",
    62: "Hookshot", 63: "Hookshot", 64: "Arrow", 65: "Fire Arrow",
    66: "PK Fire", 67: "PK Fire pillar", 68: "PK Flash",
    **dict.fromkeys(range(69, 74), "PK Thunder"),
    78: "PK Flash explosion", 79: "Needle", 81: "Thunder", 82: "Thunder",
    83: "Cape", 84: "Super Sheet", 85: "Vanish", 86: "Egg Throw", 87: "Egg Lay",
    88: "Yoshi Bomb star", **dict.fromkeys(range(89, 93), "Thunder Jolt"),
    93: "Bomb", 94: "Charge Shot", 95: "Missile", 96: "Grapple Beam", 97: "Chain",
    98: "Peach Bomber", 99: "Turnip", 100: "Fire Breath", 101: "bat",
    102: "yo-yo", 103: "Parasol", 104: "Toad", 105: "Fireball", 106: "Ice Shot",
    107: "Blizzard", 108: "Din's Fire", 109: "Din's Fire explosion",
    110: "Disable", 111: "Toad spores", 112: "Shadow Ball", 113: "Belay",
    114: "Greenhouse", 115: "Manhole", 116: "Fire", 117: "Parachute",
    118: "Turtle", 119: "Sparky", 120: "Judge", 121: "Oil Panic", 122: "Chef",
}


def labels(impacts):
    """Per-frame labels for the move slots on a singles Beat."""
    result = {}
    for hit in impacts:
        label = ITEM_NAMES.get(hit["type"], f"item {hit['type']}")
        result.setdefault(hit["frame"], {})[1 - hit["victim"]] = (
            hit["owner"], label, hit["spawn"]
        )
    return result


def observed(e, tape, trace):
    """Only split the serial replay at the first frame of each item hit."""
    expected = trace.h.kind == 2
    when = np.flatnonzero(expected.any(1))
    log = []
    if not len(when):
        return log
    e.reset()
    hits = e.main.record_item_hits()[0]
    start = 0
    for i in when:
        # Controller rows use increasing frame numbers without gaps.
        t = e.advance(tape[start : i + 1])
        rows = hits[: e.num_players]
        if (
            len(t) != i + 1 - start
            or t[-1].tobytes() != trace[i].tobytes()
            or not np.array_equal(rows["valid"] != 0, expected[i])
        ):
            raise ValueError(f"Item and damage observations disagree on frame {trace[i].frame}")
        for j in np.flatnonzero(expected[i]):
            hit = rows[j]
            log.append(
                dict(
                    frame=int(trace[i].frame),
                    victim=int(j),
                    owner=int(hit["owner"]),
                    type=int(hit["type"]),
                    spawn=int(hit["spawn_id"]),
                )
            )
        start = i + 1
    return log


def flight(e, tape, source, hit):
    """Check the original identity without assuming an owner at launch."""
    e.reset()
    last = hit["frame"] + 122
    _, n, f = e.run(tape[None, : last + 1], follow=(hit["type"], hit["spawn"]))
    if n[0] != last + 1:
        raise ValueError("Short projectile replay")
    items = f[0]
    seen = items.exists != 0
    changes = np.flatnonzero((items.owner[1:] != items.owner[:-1]) & seen[1:] & seen[:-1]) + 1
    flips = (changes - 122).astype(int).tolist()
    expected = source["bounces"] if "bounces" in source else [source["shield"]]
    if not expected or flips[-len(expected) :] != expected:
        raise ValueError(f"Wrong owner changes {flips}, expected {expected}")
    first = changes[-len(expected)] - 1
    if not seen[first:last].all() or items.owner[last - 1] != hit["owner"]:
        raise ValueError("Missing item or owner before the payoff")
    return dict(
        **hit,
        reflections=flips,
        owners=[int(items.owner[changes[0] - 1])] + items.owner[changes].astype(int).tolist(),
    )


def without_trigger(e, tape, source):
    """Undo just the timed shield and require the original shooter to hit."""
    frame = source["incoming"]
    j = source["defender"]
    edit = source["trigger"] + 122
    foil = tape[: frame + 123].copy().view(np.recarray)
    foil.buttons[edit, j] = source["held_buttons"]
    foil.r[edit, j] = source["unpressed"]
    if np.count_nonzero(foil != tape[: len(foil)]) != 1:
        raise ValueError("Reflection alternative must differ on exactly one port and row")
    samples = e.main.record_item_hits()[0]
    e.restart(foil)
    row = samples[j]
    if not (
        row["valid"]
        and row["spawn_id"] == source["spawn"]
        and row["type"] == source["threat"]
        and row["owner"] == 1 - j
        and e.now.frame == frame
        and e.now.h["kind"][j] == 2
    ):
        raise ValueError("Without the trigger, the original projectile no longer hits")
    return dict(frame=frame, victim=j, owner=1 - j, trigger=source["trigger"])


def audit(e, tape, trace, exchanges):
    point = e.checkpoint()
    try:
        log = observed(e, tape, trace)
        index = {(r["frame"], r["victim"]): r for r in log}
        checks = []
        for proof in exchanges:
            returned = "return_hit" in proof
            if returned:
                j = 1 - proof["defender"]
                end = proof["return_hit"]
                kind = proof["threat"]
            elif "bounces" in proof and "spawn" in proof:
                j = proof["victim"]
                end = proof["hit"]
                kind = 86
            else:
                continue
            hit = index.get((end, j))
            if (
                not hit
                or hit["type"] != kind
                or hit["spawn"] != proof["spawn"]
                or hit["owner"] != 1 - j
            ):
                raise ValueError(f"Unconfirmed item at {end} on port {j + 1}")
            detail = flight(e, tape, proof, hit)
            if returned:
                detail["without_trigger"] = without_trigger(e, tape, proof)
            checks.append(detail)
        return dict(impacts=log, confirmed=checks)
    finally:
        e.rollback(point)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    all_hits = {}
    for folder in a.runs:
        file = folder / "receipt.json"
        config = json.loads((file if file.exists() else folder / "config.json").read_text())
        match = Match(**config["match"])
        tape = np.load(folder / "inputs.npy", allow_pickle=False)
        with Engine(match, 1) as e:
            trace = e.advance(tape)
            info = audit(e, tape, trace, config.get("exchanges", [config.get("proof", {})]))
            if "items" in config and info != config["items"]:
                raise ValueError(f"Changed impact log in {folder}")
        all_hits[str(folder)] = info
        print(folder, len(info["impacts"]), "hits", info["confirmed"], flush=True)
    if a.out:
        a.out.write_text(json.dumps(all_hits, indent=2) + "\n")


if __name__ == "__main__":
    main()
