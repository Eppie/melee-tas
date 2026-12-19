"""Small, optional allocation models trained on actually simulated choices.

All inputs are local observations at a branch. Targets for untested techniques
and unexpanded children stay missing. The randomized sample includes proposals
rejected before the beam comparison. Never load a saved input tape here.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import forest
import proposals as pr

SOLVERS = (*forest.SPECIAL, "slide")
FAMILIES = np.zeros(pr.HOMING + 1, np.intp)
FAMILIES[[pr.WALL, pr.RECOVER, pr.SURF, pr.CUT_OFF, pr.RESCUE, pr.HOMING]] = 1
FAMILIES[pr.TRADE] = 2
FAMILIES[pr.FIXED_SDI] = 3
FAMILIES[pr.PURSUE] = 4
FAMILIES[pr.WAVELAND] = 5
FAMILIES[pr.LINK] = 6
FAMILIES[pr.SIGNATURE] = 7
NUM_FAMILIES = int(FAMILIES.max()) + 1
NUM_ATTACKS = 13
OUTPUTS = (
    "gain",
    "contact",
    *SOLVERS,
    *(
        f"P{p + 1} {kind} {k}"
        for p in range(2)
        for kind, n in (("family", NUM_FAMILIES), ("attack", NUM_ATTACKS))
        for k in range(n)
    ),
)
BINS = NUM_FAMILIES + NUM_ATTACKS
COMMON = 2 + len(SOLVERS)
VERSION = 2


def examples(f):
    with np.load(f, allow_pickle=False) as z:
        info = json.loads(str(z["info"]))
        if info["schema"] != forest.SCHEMA:
            raise ValueError("Trace schema differs")
        states = z["states"].astype("f8")
        d = z["decisions"]
        attempts = z["attempts"]
    n = len(d)
    outcomes = np.zeros((n, len(OUTPUTS)))
    counts = np.zeros_like(outcomes)
    regular = np.isin(d["solver"], [b"play", b"probe"])
    # Expected benefit of an interleaved second sample. A new legal outcome
    # in a barren region matters more than another tiny grade increment.
    first, all_ = d["best_first"][regular], d["best_all"][regular]
    outcomes[regular, 0] = np.minimum(1.0, (all_ - first) / 9.0)
    outcomes[regular, 1] = d["valid"][regular] > 0
    counts[regular, :2] = 1.0
    for k, name in enumerate(SOLVERS):
        rows = d["solver"] == name.encode()
        counts[rows, 2 + k] = 1
        outcomes[rows, 2 + k] = d["kept"][rows] > 0
    # Reward clean contact and its timing/footwork together. Use the
    # unbiased subset of inputs, rather than the retained top of the beam.
    result = attempts["valid"] * (0.27 + 0.73 * np.clip((attempts["grade"] + 6) / 17, 0, 1))
    for port in range(2):
        offset = COMMON + port * BINS
        families = FAMILIES[attempts["family"][:, port]]
        attacks = attempts["attack"][:, port]
        for col in (offset + families, offset + NUM_FAMILIES + attacks):
            index = attempts["batch"], col
            np.add.at(counts, index, 1.0)
            np.add.at(outcomes, index, result)
    return states, outcomes, counts, info["seed"], int(d["probe"].sum())


def dataset(games):
    data = []
    for folder in games:
        files = list(sorted((Path(folder) / "branches").glob("stock-*.npz")))
        if not files:
            raise ValueError(f"No branch logs in {folder}")
        data.extend(examples(f) for f in files)
    return (
        *(np.concatenate([d[k] for d in data]) for k in range(3)),
        sorted(set(d[3] for d in data)),
        sum(d[4] for d in data),
    )


def design(x, m):
    scaled = np.clip((x - m["center"]) / m["scale"], -4.0, 4.0)
    hidden = np.tanh(scaled @ m["basis"] + m["phase"])
    return np.column_stack((scaled, hidden))


def fit(x, totals, weights, seeds, *, units=40):
    rng = np.random.default_rng(718123)
    model = dict(
        center=x.mean(0),
        scale=x.std(0).clip(0.2),
        version=VERSION,
        outputs=np.array(OUTPUTS),
        seeds=np.asarray(seeds, dtype="u4"),
        basis=rng.normal(0, 1.6 / np.sqrt(x.shape[1]), (x.shape[1], units)),
        phase=rng.uniform(-1.0, 1.0, units),
    )
    z = design(x, model)
    beta = np.zeros((z.shape[1], len(OUTPUTS)))
    support = weights.sum(0)
    means = totals.sum(0) / support.clip(1)
    for j in range(len(OUTPUTS)):
        use = weights[:, j] > 0
        if np.count_nonzero(use) < 24:
            continue
        w = weights[use, j]
        design_j = z[use]
        penalty = max(36.0, 0.018 * support[j])
        mat = design_j.T @ (design_j * w[:, None]) + penalty * np.eye(z.shape[1])
        y = totals[use, j] - means[j] * w
        beta[:, j] = np.linalg.solve(mat, design_j.T @ y)
    model.update(prior=means, weights=beta, support=support)
    return model


def predict(x, m):
    return np.clip(m["prior"] + design(x, m) @ m["weights"], 0, 1)


def evaluate(x, seeds, totals, weights, model):
    if set(seeds) & set(model["seeds"].tolist()):
        raise ValueError("Development and evaluation seeds must be disjoint")
    predicted = predict(x, model)
    observed = totals / weights.clip(1.0)
    base = np.broadcast_to(model["prior"], predicted.shape)
    lines = {}
    for key, cols in (
        ("batch gain", [0]),
        ("contact", [1]),
        ("specialists", list(range(2, COMMON))),
        ("inputs", list(range(COMMON, len(OUTPUTS)))),
    ):
        w = weights[:, cols]
        if not w.sum():
            continue

        def mse(guess):
            return float(np.average((guess[:, cols] - observed[:, cols]) ** 2, weights=w))

        lines[key] = dict(examples=int(w.sum()), mean=mse(base), model=mse(predicted))
    return lines


class Policy:
    """Spend at most a minority of each bank following the learned prior."""

    def __init__(self, file, mode="all"):
        with np.load(file, allow_pickle=False) as content:
            self.model = dict(content)
        if (
            int(self.model["version"]) != VERSION
            or tuple(self.model["outputs"]) != OUTPUTS
            or not np.isfinite(self.model["weights"]).all()
        ):
            raise ValueError("Invalid allocation model")
        self.mode = mode
        self.last = None
        self.stats = dict(decisions=0, scripts=0, work_delta=0, prioritized=0)

    def enabled(self, what):
        return self.mode in ("all", what)

    def forecast(self, node):
        if node is not self.last:
            self.last = node
            self.row = predict(np.array([forest.observable(node)]), self.model)[0]
            self.stats["decisions"] += 1
        return self.row

    def size(self, node, n):
        if not self.enabled("batch") or n < 192:
            return n
        gain = self.forecast(node)[0]
        base = self.model["prior"][0]
        ratio = np.clip(1 + 1.4 * (gain - base), 0.72, 1.24)
        plan = int(round(n * ratio / 8)) * 8
        self.stats["work_delta"] += plan - n
        return plan

    def order(self, node, names):
        if len(names) < 2 or not self.enabled("technique"):
            return names
        output = self.forecast(node)

        def score(pair):
            i, k = pair
            if k not in SOLVERS:
                return 0.0
            j = 2 + SOLVERS.index(k)
            if self.model["support"][j] < 20:
                return -0.04 * i
            # Prioritize context-specific surprises. A common easy parry
            # cannot crowd out every hard but promising egg or recovery.
            return float(output[j] - 0.7 * self.model["prior"][j]) - 0.045 * i

        ordered = [name for _, name in sorted(enumerate(names), key=score, reverse=True)]
        self.stats["prioritized"] += int(ordered != names)
        return ordered

    def direct(self, node, plans, rng, first):
        if not self.enabled("inputs") or len(plans) - first < 50:
            return
        row = self.forecast(node)
        # Reweight existing, plausible joint inputs only. Protect the
        # arrival-time bank, all written SDI rows, and 80% of other scripts.
        legal = (np.arange(len(plans)) >= first) & (plans.objective != pr.FIXED_SDI).all(1)
        chosen = np.flatnonzero(legal)
        if len(chosen) < 26:
            return
        values = np.zeros(len(chosen))
        for port in range(2):
            offset = COMMON + port * BINS
            family = FAMILIES[plans.objective[chosen, port]]
            move = plans.attack[chosen, port]
            values += row[family + offset] + row[move + offset + NUM_FAMILIES]
        change = rng.choice(chosen, len(chosen) // 5, replace=False)
        # Keep seeds independent to vary trajectory within a predicted style.
        trials = rng.integers(0, len(chosen), (len(change), 4))
        winners = trials[np.arange(len(trials)), values[trials].argmax(1)]
        source = chosen[winners]
        for name in ["style", "objective", "delay", "attack"]:
            plans[name][change] = plans[name][source]
        self.stats["scripts"] += len(change)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", nargs="+", type=Path)
    p.add_argument("--test", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    x, result, w, seeds, exposures = dataset(args.games)
    xt, rtest, wt, dev, probes = dataset(args.test)
    m = fit(x, result, w, seeds)
    report = dict(
        train_seeds=seeds,
        test_seeds=dev,
        training_decisions=len(x),
        test_decisions=len(xt),
        training_probes=exposures,
        test_probes=probes,
        heldout=evaluate(xt, dev, rtest, wt, m),
        support=dict(zip(OUTPUTS, m["support"].astype(int).tolist())),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **m)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Train",
        len(x),
        "decisions on",
        len(seeds),
        "seeds. Held out",
        len(xt),
        "decisions on",
        len(dev),
        "seeds.",
    )
    print(json.dumps(report["heldout"], indent=2))


if __name__ == "__main__":
    main()
