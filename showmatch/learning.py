"""Learn a cheap continuation estimate from the search's own forks.

The targets are measurable outcomes of expensive simulations. These are
separate from explicit viewer preferences. No saved inputs enter a model.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from geometry import FOUNTAIN, layout
import events as ev

SCHEMA = 1
TARGETS = ("quick", "reversal", "trade", "precise", "knockout", "continuation")


def features(node):
    f = node.end
    stage = layout(f)
    p = f.p
    x, y = p["pos_x"], p["pos_y"]
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    # Preserve the original model's two Fountain inputs on every stage.
    sides = (f.left, f.right) if stage == FOUNTAIN else (0.0, 0.0)
    values = [abs(dx), abs(dy), np.hypot(dx, dy), *sides, abs(x[1] + x[0])]
    for j in range(2):
        a = int(p[j]["action_id"])
        face = 1 if p[j]["facing"] else -1
        direction = 1 if x[j] >= 0 else -1
        vx = p[j]["speed_x_attack"]
        vy = p[j]["speed_y_attack"]
        values.extend(
            [
                abs(x[j]),
                y[j],
                (p[j]["speed_air_x_self"] + p[j]["speed_ground_x_self"]) * direction,
                p[j]["speed_y_self"],
                vx * direction,
                vy,
                np.hypot(vx, vy),
                p[j]["percent"],
                p[j]["hitlag"],
                p[j]["hitstun"],
                p[j]["on_ground"],
                p[j]["jumps_left"],
                p[j]["hurtbox_state"],
                face * direction,
                face * (dx if not j else -dx) > 0,
                abs(x[j]) > stage.edge - 1.35,
                y[j] < 0,
                abs(y[j] - stage.platform_y),
                min(abs(abs(x[j]) - lip) for lip in (stage.platform_ends or (stage.edge,))),
                a < 14,
                44 <= a <= 64,
                65 <= a <= 69,
                75 <= a <= 91,
                212 <= a <= 243,
                a >= 341,
                node.beat.damage[j],
            ]
        )
    return values


class Examples:
    def __init__(self):
        self.x = []
        self.y = []

    def observe(self, node, z, c, grades, indices):
        # Learn from the entire rollout, including alternatives that the
        # eventual winner never used. Long, expensive pivots are visible too.
        if node.beat.kind not in ("hit", "trade", "grab", "clash", "parry"):
            return
        clean = (z.miss.sum(1) == 0) & (z.clumsy.max(1) < 12)
        hit = (z.dmg.sum(1) > 0) & clean
        flag = z["flags"][:, 0] | z["flags"][:, 1]
        special = ev.PIVOT | ev.EC | ev.SLIDE | ev.NIL | ev.MOON | ev.TEETER | ev.WAVE
        reversal = ev.WALL | ev.CEIL | ev.METEOR | ev.SLIDE
        best = max((grades[i] for i in indices), default=-12.0)
        # Clip exceptional outliers and saturate repeated equivalents.
        self.x.append(features(node))
        self.y.append(
            [
                np.count_nonzero(hit & (c <= 30)) >= 1,
                np.any(hit & ((flag & reversal) > 0)),
                np.any((z.dmg > 0).all(1) & clean),
                np.any(hit & ((flag & special) > 0) & (c <= 55)),
                np.mean((z.death_at > 0).any(1) & clean),
                np.clip((best + 12) / 25, 0, 1),
            ]
        )

    def save(self, file, seed):
        np.savez_compressed(
            file,
            seed=seed,
            schema=SCHEMA,
            x=np.asarray(self.x, np.float32),
            y=np.asarray(self.y, np.float32),
        )


def load(files):
    x = []
    y = []
    seeds = set()
    for file in files:
        f = Path(file)
        with np.load(f / "outcomes.npz" if f.is_dir() else f) as data:
            if int(data["schema"]) != SCHEMA:
                raise ValueError("Incompatible dataset")
            x.append(data["x"])
            y.append(data["y"])
            seeds.add(int(data["seed"]))
    return np.concatenate(x), np.concatenate(y), seeds


def design(x, model):
    z = np.clip((np.asarray(x) - model["mean"]) / model["scale"], -4, 4)
    phi = np.tanh(z @ model["basis"] + model["phase"])
    return np.column_stack((np.ones(len(z)), z, phi))


def train(x, y, units=320, regularization=25):
    # Random-feature ridge regression gives a small, deterministic CPU model.
    # Fit the normalizer on training games only.
    rng = np.random.default_rng(841)
    model = dict(
        mean=x.mean(0),
        scale=x.std(0).clip(0.25),
        schema=SCHEMA,
        basis=rng.normal(0, 1.35 / np.sqrt(x.shape[1]), (x.shape[1], units)).astype("f4"),
        phase=rng.uniform(-0.8, 0.8, units).astype("f4"),
    )
    z = design(x, model)
    model["weights"] = np.linalg.solve(
        z.T @ z + regularization * np.eye(z.shape[1]), z.T @ y
    ).astype("f4")
    return model


class Guide:
    def __init__(self, file):
        with np.load(file) as model:
            self.model = dict(model)
        if int(self.model["schema"]) != SCHEMA:
            raise ValueError("Incompatible model")

    def forecast(self, rows):
        x = np.asarray([features(node) for _, node in rows], np.float32)
        return (design(x, self.model) @ self.model["weights"]).clip(0, 1)

    def guide(self, rows, aim):
        if not rows:
            return rows
        quick, reversal, trade, precise, kill, value = self.forecast(rows).T
        bias = 1.8 * quick + 1.1 * precise + 5 * value
        if aim in ("sync", "finale"):
            bias += 3.8 * trade
        if aim in ("tunnel", "counter"):
            bias += 3.4 * reversal
        if aim != "sync":
            bias += 2 * kill
        return [(score + float(b), line) for (score, line), b in zip(rows, bias, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", nargs="+", type=Path)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    x, y, seeds = load(args.games)
    xt, yt, test = load(args.test)
    if seeds & test:
        parser.error("Keep evaluation seeds distinct from training seeds")
    model = train(x, y)
    estimate = (design(xt, model) @ model["weights"]).clip(0, 1)
    results = dict(
        training_seeds=sorted(seeds),
        test_seeds=sorted(test),
        training_rows=len(x),
        test_rows=len(xt),
        constant_mse=dict(zip(TARGETS, np.mean((yt - y.mean(0)) ** 2, 0).astype(float))),
        model_mse=dict(zip(TARGETS, np.mean((yt - estimate) ** 2, 0).astype(float))),
    )
    with args.out.open("xb") as out:
        np.savez_compressed(out, **model)
    report = json.dumps(results, indent=2)
    args.out.with_suffix(".json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
