"""Learn a small, bounded preference from edited games and nearby alternatives.

The training assumption is deliberately weak. Given two independently
playable continuations of the same length, the hand-selected one is more
likely to be deliberate. No pair here is a human vote. Keep named evaluation
positions out of the training set and hold out an entire matchup at a time.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from arena import Engine, Match, HERE, portable
import boundaries
import editing
import events as ev
import paths
import rhythm

MODEL = HERE / "lessons.json"
SOURCES = {
    "ShellGame": Match(1197, "POKEMON_STADIUM", (14, 25), (0, 3)),
    "FaultLine": Match(1, "POKEMON_STADIUM", (1, 18), (1, 0)),
}
SIZE = len(editing.FEATURES)


def train(x, penalty=3.0):
    x = np.array(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != SIZE or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite pairs of stock features")
    w = np.zeros(SIZE)
    for _ in range(40):
        p = 1 / (1 + np.exp(np.clip(x @ w, -24, 24)))
        step = np.linalg.solve(
            penalty * np.eye(SIZE) + (x.T * (p * (1 - p))) @ x, penalty * w - x.T @ p
        )
        w -= step
        if np.linalg.norm(step) < 1.0e-8:
            break
    return w


def excerpts(before, t, excluded):
    """Overlapping playable passages, separated by root for evaluation."""
    for lo, hi in rhythm.intervals(t):
        start = t[lo - 1 : lo] if lo else before
        beats = paths.history(start, t[lo:hi])
        contacts = editing.actions(beats)
        for i in range(max(0, len(contacts) - 3)):
            a = contacts[i][-1].frame
            next = contacts[i + 1][0].frame
            b = contacts[min(len(contacts) - 1, i + 4)][-1].frame
            if not 68 <= b - a <= 226 or next - a < 6:
                continue
            if any(a <= end + 50 and b >= begin - 50 for begin, end in excluded):
                continue
            yield a, b, next


def perturb(raw, span, rng, n):
    """Vary timing or one axis. Each later controller row stays fixed."""
    cases = list(boundaries.edits(raw, span))
    n1 = min(n // 2, len(cases) * 2)
    data = np.repeat(raw[None], n + 1, axis=0)
    by = rng.permutation(2 * len(cases))[:n1]
    for i, index in enumerate(by):
        cases[index // 2].apply(data[i + 1], 1 - 2 * (index % 2))
    for r in data[n1 + 1 :]:
        at = int(rng.integers(0, span))
        port = int(rng.integers(0, 2))
        key = rng.choice(["main_x", "main_y"])
        duration = int(rng.choice([1, 1, 2, 3, 4]))
        value = r[key][at, port]
        target = int(rng.choice([0, 0, 0, -80, 80, -24, 24]))
        if int(value) != target:
            r[key][at : min(at + duration, span), port] = target
    portable(data)
    return np.ascontiguousarray(data).view(np.recarray)


def sample(e, raw, span, rng, *, n=112):
    """Keep up to two plausible, distinct foils of comparable event count."""
    inputs = perturb(raw, span, rng, n)
    t, m = e.run(inputs)
    z = ev.measure(e.last, t, m, threads=e.threads)
    valid = (m == len(raw)) & (z.miss.sum(1) == 0) & (z.death_at.sum(1) == 0) & (z.halo.sum(1) == 0)
    valid &= (z.clumsy.sum(1) <= 6) & (z.whiff.sum(1) <= 2) & (z.idle.sum(1) <= 10)
    if not valid[0]:
        return []
    # Do not make the task a trivial test of dropping the entire combo.
    # Choose similar numbers of decisions and similar damage where possible.
    counts = (t.h.kind != 0).any(2).sum(1)
    valid &= counts >= 2
    amounts = z.dmg.sum(1)
    close = np.abs(amounts - amounts[0]) * 0.12 + abs(counts - counts[0]) * 0.68
    candidates = np.flatnonzero(valid)
    order = candidates[np.argsort(close[candidates] + rng.random(len(candidates)) * 0.8)]
    base = editing.trace(e.last, t[0])
    if len(base) < 3:
        return []
    x = editing.features(base)
    key = lambda rows: tuple((r["moves"], r["hit"], r["boxes"]) for r in rows)
    seen = {key(base)}
    variants = {t.h[0].tobytes()}
    out = []
    for i in order:
        digest = t.h[i].tobytes()
        if digest in variants:
            continue
        variants.add(digest)
        alt = editing.trace(e.last, t[i])
        if len(alt) < 2 or abs(len(alt) - len(base)) > 1 or key(alt) in seen:
            continue
        seen.add(key(alt))
        dx = x - editing.features(alt)
        if np.linalg.norm(dx) < 0.08:
            continue
        out.append(
            dict(
                difference=np.round(dx, 7).tolist(),
                midpoint=np.round(x - 0.5 * dx, 7).tolist(),
                original=len(base),
                other=len(alt),
                example_damage=round(float(amounts[0]), 3),
                alternate_damage=round(float(amounts[i]), 3),
                changed=int((inputs[i] != raw).sum()),
            )
        )
        if len(out) == 2:
            break
    return out


def corpus(folder, threads, rng):
    from references import CASES

    for name, match in SOURCES.items():
        path = folder / name / "inputs.npy"
        tape = np.load(path, allow_pickle=False).view(np.recarray)
        excluded = [(c.choice, c.end) for c in CASES if c.archive == name]
        with Engine(match, threads) as e:
            before = e.last.copy()
            t = e.advance(tape)
            if len(t) != len(tape) or np.count_nonzero(t.p.stocks[-1]) != 1:
                raise ValueError("Training source is not a complete game")
            e.reset()
            cursor = 0
            windows = 0
            for a, b, nxt in excerpts(before, t, excluded):
                windows += 1
                offset = a + 123
                e.advance(tape[cursor:offset])
                cursor = offset
                raw = tape[offset : b + 123]
                for result in sample(e, raw, nxt - a, rng):
                    yield dict(source=name, root=a, through=b, **result)
            print(
                name,
                "windows",
                windows,
                "simulated",
                e.steps,
                "source",
                hashlib.sha256(tape).hexdigest()[:16],
            )


def report(records):
    data = np.array([r["difference"] for r in records])
    by = np.array([r["source"] for r in records])
    roots = np.array([r["root"] for r in records])
    scores = {}
    for name in sorted(set(by)):
        test = by == name
        if test.all():
            continue
        w = train(data[~test])
        d = data[test] @ w
        groups = roots[test]
        grouped = np.array([np.mean(d[groups == q]) for q in set(groups)])
        scores[name] = dict(
            pairs=len(d),
            correct=int((d > 0).sum()),
            roots=len(grouped),
            positive=int((grouped > 0).sum()),
            mean=round(float(d.mean()), 5),
        )
    weights = train(data)
    return dict(
        features=editing.FEATURES,
        source="Hand-selected windows against perturbations, no votes",
        training=dict(Counter(by.tolist())),
        holdout=scores,
        weights=np.round(weights, 7).tolist(),
        center=round(float(np.median(np.asarray([r["midpoint"] for r in records]) @ weights)), 7),
    )


class Model:
    """A small tie-breaker. No replay file, case, move or character is an input."""

    def __init__(self, path=MODEL):
        info = json.loads(Path(path).read_text())
        self.weights = np.asarray(info["weights"], float)
        self.center = float(info["center"])
        if not np.isfinite(self.center):
            raise ValueError("Invalid reference score")
        if (
            tuple(info["features"]) != editing.FEATURES
            or self.weights.shape != (SIZE,)
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("Mismatched feature weights")

    def value(self, vector):
        x = np.asarray(vector, float)
        if x.shape != (SIZE,) or not np.isfinite(x).all():
            raise ValueError("Expected finite features")
        return round(float(8.0 * np.tanh((x @ self.weights - self.center) * 1.8)), 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE / "runs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    rows = list(corpus(a.folder, a.threads, np.random.default_rng(91673)))
    if a.pairs:
        a.pairs.write_text(json.dumps(rows, indent=2) + "\n")
    result = report(rows)
    print(result["holdout"])
    print(dict(zip(result["features"], result["weights"])))
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
