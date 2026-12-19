"""Trace glancing blows, including hits that interrupt delayed damage.

Detection reads the simulator's pending damage timer on the onset of
hitlag. A normal hit can override a graze before the damage is paid.
No part of detection changes the controller tape or physics.
"""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

import capsules


def onsets(trace):
    """Leader hitlag starts and extensions. A rising timer alone is not evidence."""
    return np.flatnonzero((trace.p.hitlag[1:] > trace.p.hitlag[:-1]).any(axis=-1)) + 1


def resolve(info, trace, start):
    until = start + info["ticks"]
    j = info["victim"]
    percent = trace.p.percent[start : until + 1, j]
    changes = np.diff(percent)
    full = np.flatnonzero((trace.h.kind[start + 1 : until + 1, j] > 0) & (changes > 0))
    if len(full):
        hit = start + 1 + int(full[0])
        return {
            "status": "replaced",
            "resolved": int(trace.frame[hit]),
            "credited": float(changes[full[0]]),
        }
    if until >= len(trace):
        return {"status": "unfinished"}
    if np.isclose(changes[-1], info["damage"], atol=0.0001, rtol=0):
        return {"status": "paid", "resolved": int(trace.frame[until]), "credited": float(changes[-1])}
    return {
        "status": "unconfirmed",
        "resolved": int(trace.frame[until]),
        "credited": float(changes[-1]),
    }


def observe(e, tape, trace):
    """Audit a whole singles game. Check exact observations at every inspected tick."""
    if (
        len(tape) != len(trace)
        or not len(tape)
        or trace.frame[0] != -122
        or np.any(np.diff(trace.frame) != 1)
        or e.num_players != 2
    ):
        raise ValueError("Need a continuous singles tape from the initial state")
    save = e.checkpoint()
    try:
        return _scan(e, tape, trace)
    finally:
        e.rollback(save)


def _scan(e, tape, trace):
    e.reset()
    records = []
    begin = 0
    for idx in onsets(trace):
        i = int(idx)
        partial = e.advance(tape[begin : i + 1])
        if partial.tobytes() != trace[begin : i + 1].tobytes():
            raise ValueError(f"Replay differs at or before {trace.frame[i]}")
        begin = i + 1
        for j in np.flatnonzero(trace.p.hitlag[i] > trace.p.hitlag[i - 1]):
            info = capsules.pending(e, j)
            if info and info["ticks"] == trace.p.hitlag[i, j]:
                info.update(resolve(info, trace, i))
                records.append(info)
    return records


def attack(action):
    # The attacking fighter may also have been struck in a trade. Only
    # replace a previous label when the source is still attacking.
    return action is not None and (
        44 <= action <= 74
        or action in (187, 195, 217, 256, 257)
        or 219 <= action <= 222
        or action >= 341
    )


def attribute(beats, records):
    """Credit a delayed hit to its actual attacker, even when a partner connected."""
    if not records:
        return beats
    paid = {}
    for info in records:
        if info["status"] == "paid" and info["owner"] == 1 - info["victim"] and attack(info["action"]):
            paid.setdefault(info["resolved"], []).append(info)
    result = []
    for b in beats:
        for info in paid.get(b.frame, ()):
            j = info["owner"]
            if (
                not b.moves[j]
                or b.kind not in ("hit", "trade")
                or not np.isclose(b.damage[1 - j], info["credited"], atol=0.0001, rtol=0)
            ):
                continue
            moves = list(b.moves)
            boxes = list(b.boxes)
            moves[j], boxes[j] = info["action"], 255
            b = replace(b, moves=tuple(moves), boxes=tuple(boxes))
        result.append(b)
    return tuple(result)


def explain(beats, records, impacts=()):
    """Include every observed phantom, even if it did not cause a branch cut."""
    import events
    import item_hits

    labels = item_hits.labels(impacts)
    rows = [(b.frame, b.summary(labels.get(b.frame))) for b in attribute(beats, records)]
    for hit in records:
        port = hit["owner"]
        who = "unknown source" if port is None else f"P{port + 1}"
        if hit["partner"]:
            who += " partner"
        if attack(hit["action"]) and beats:
            who += " " + events.name(hit["action"], port, beats[0].characters[port])
        outcome = hit["status"]
        if "resolved" in hit:
            outcome += f" on {hit['resolved']} (+{hit['credited']:.3f}%)"
        rows.append(
            (
                hit["frame"],
                (
                    f"{hit['frame']:5}     phantom {who} to P{hit['victim'] + 1}"
                    f" ({hit['damage']:.3f}% pending, {outcome})"
                ),
            )
        )
    return "\n".join(line for _, line in sorted(rows, key=lambda row: row[0])) + "\n"


def replay(folder):
    import audit
    from arena import Engine, Match
    from paths import history

    src = folder / "receipt.json"
    config = json.loads((src if src.is_file() else folder / "config.json").read_text())
    file = folder / "inputs.npy"
    sha = audit.digest(file)
    if config.get("input_hash", sha) != sha:
        raise ValueError(f"Changed inputs at {folder}")
    match = Match(**config["match"])
    tape = np.load(file, allow_pickle=False)
    with Engine(match, 1) as e:
        before = e.last.copy()
        trace = e.advance(tape)
        hits = observe(e, tape, trace)
        if "phantoms" in config and config["phantoms"] != hits:
            raise ValueError(f"Changed phantom log at {folder}")
        beats = history(before, trace)
    corrected = [
        {"frame": b.frame, "from": list(a.moves), "to": list(b.moves)}
        for a, b in zip(beats, attribute(beats, hits), strict=True)
        if a.moves != b.moves
    ]
    return {"folder": str(folder), "input_hash": sha, "records": hits, "corrected": corrected}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path, help="reconfirm a saved report against exactly these runs")
    args = p.parse_args()
    games = [replay(folder) for folder in args.runs]
    summary = {
        "games": len(games),
        "with_phantom": sum(bool(g["records"]) for g in games),
        "outcomes": dict(Counter(h["status"] for g in games for h in g["records"])),
        "corrected": sum(len(g["corrected"]) for g in games),
    }
    data = {"summary": summary, "games": games}
    if args.check and data != json.loads(args.check.read_text()):
        raise ValueError(f"Changed phantom report at {args.check}")
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
