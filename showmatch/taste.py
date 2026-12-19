"""Optional offline comparisons of alternate continuations of the same match.

This ranks completed stock drafts. Only an explicitly supplied weights file
affects generation. Neither clips nor votes are needed at generation time.
"""

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import numpy as np
import events as ev
from critic import review

FEATURES = (
    "pace",
    "length",
    "combo_length",
    "short_links",
    "weaks",
    "switches",
    "wall",
    "aerial",
    "tech_slide",
    "pivot",
    "moonwalk",
    "clank",
    "parry",
    "trade",
    "repeated",
    "unique",
    "longest_gap",
    "first_vulnerable",
    "low",
    "double",
    "timing",
)
FLAGS = (ev.WALL | ev.CEIL, ev.EC, ev.SLIDE, ev.PIVOT, ev.MOON, ev.CLANK, ev.PS)


def describe(scene, end, evidence):
    critique = review(scene, end)
    contacts = [b for b in scene.hits(end) if b.kind in ("hit", "grab", "trade", "parry", "clash")]
    marks = [b.flags[0] | b.flags[1] for b in contacts]
    n = max(1, len(contacts))
    repeated = weak = turn = 0
    for a, b in zip(contacts, contacts[1:]):
        if a.actor in (0, 1) and b.actor in (0, 1):
            if a.actor != b.actor:
                turn += 1
            else:
                repeated += a.moves == b.moves
                weak += int(sum(a.damage) < 8 and bool(b.flags[1 - b.actor] & ev.TRUE))
    data = [
        critique.density / 13,
        n / 14,
        critique.longest / 6,
        sum(b.duration < 30 for b in contacts) / n,
        weak / 3,
        turn / 5,
    ]
    data.extend(sum(bool(x & flag) for x in marks) / 2 for flag in FLAGS)
    data.extend(
        [
            sum(b.kind == "trade" for b in contacts) / 2,
            repeated / 2,
            len(set((b.moves, b.boxes) for b in contacts)) / n,
            critique.max_gap / 80,
            any(f & ev.FIRST for f in marks),
            sum(min(b.y) < -23 for b in contacts) / 4,
            end.beat.kind == "double",
            bool(evidence.get("timing_changes")),
        ]
    )
    return np.clip(np.asarray(data, dtype=float), 0, 2).tolist()


def fit(differences, penalty=2.0):
    """Bradley-Terry on winner-minus-loser features with an L2 prior."""
    x = np.asarray(differences, dtype=float)
    if x.ndim != 2 or not len(x) or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Expected one finite preference vector per vote")
    w = np.zeros(len(FEATURES))
    for _ in range(50):
        p = 1 / (1 + np.exp(np.clip(x @ w, -30, 30)))
        grad = penalty * w - x.T @ p
        hessian = penalty * np.eye(len(w)) + (x.T * (p * (1 - p))) @ x
        step = np.linalg.solve(hessian, grad)
        w -= step
        if np.linalg.norm(step) < 1.0e-8:
            break
    return w


class Taste:
    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        if tuple(data["features"]) != FEATURES:
            raise ValueError("Preference features differ")
        self.weights = np.asarray(data["weights"], float)
        if self.weights.shape != (len(FEATURES),) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid weights")

    def score(self, vector):
        # Limit influence so a few votes cannot replace the hard constraints.
        return float(10 * np.tanh(np.dot(vector, self.weights) * 0.6))


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def pair(a, b, folder):
    from publish import write
    from arena import Match

    def read(path):
        with np.load(path, allow_pickle=False) as rec:
            if tuple(rec["features"]) != FEATURES:
                raise ValueError("Preference features differ")
            return Match.from_archive(rec), int(rec["begin"]), rec["tape"], rec["vector"].tolist()

    x, y = read(a), read(b)
    if x[:2] != y[:2] or not np.array_equal(x[2][: x[1] + 123], y[2][: y[1] + 123]):
        raise ValueError("Use two outcomes from the same stock directory")
    if np.array_equal(x[2], y[2]):
        raise ValueError("Identical tapes")
    folder.mkdir(parents=True)
    rows = [x, y]
    if secrets.randbits(1):
        rows.reverse()
    key = {}
    for letter, (match, frame, tape, vector) in zip("AB", rows):
        write(match, tape, folder / f"{letter}.slp")
        key[letter] = dict(hash=hashlib.sha256(tape.tobytes()).hexdigest(), vector=vector)
    save(folder / "pair.json", dict(choices=key, features=FEATURES))
    print("Watch A.slp and B.slp beginning at frame", x[1] + 1, "in", folder.resolve())


def vote(folder, pick):
    data = json.loads((folder / "pair.json").read_text())
    if tuple(data["features"]) != FEATURES:
        raise ValueError("Preference features differ")
    a, b = (data["choices"][j] for j in ("AB" if pick == "A" else "BA"))
    save(
        folder / "vote.json",
        dict(
            features=FEATURES,
            winner=a["hash"],
            other=b["hash"],
            diff=(np.array(a["vector"]) - b["vector"]).tolist(),
        ),
    )


def train(paths, output):
    data = []
    seen = set()
    for file in paths:
        row = json.loads(file.read_text())
        if tuple(row["features"]) != FEATURES:
            raise ValueError("Preference features differ")
        key = frozenset([row["winner"], row["other"]])
        if key in seen:
            raise ValueError(f"Repeated comparison {file}")
        data.append(row["diff"])
        seen.add(key)
    save(output, dict(votes=len(data), features=FEATURES, weights=fit(data).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    ab = sub.add_parser("pair", help="prepare two unlabeled previews of the same stock")
    ab.add_argument("a", type=Path)
    ab.add_argument("b", type=Path)
    ab.add_argument("--out", required=True, type=Path)
    record = sub.add_parser("vote", help="record a viewer preference")
    record.add_argument("folder", type=Path)
    record.add_argument("pick", choices=["A", "B"])
    fit_parser = sub.add_parser("fit", help="fit a viewer model")
    fit_parser.add_argument("votes", nargs="+", type=Path)
    fit_parser.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.command == "pair":
        pair(args.a, args.b, args.out)
    if args.command == "vote":
        vote(args.folder, args.pick)
    if args.command == "fit":
        train(args.votes, args.out)


if __name__ == "__main__":
    main()
