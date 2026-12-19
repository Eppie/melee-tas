"""Compact branch traces for later analysis. No match inputs are used
when fitting or applying the allocation policy. Each stock is independent.
"""

from pathlib import Path
from collections import Counter
import json
import numpy as np
import events
from arena import blank
from learning import features
import proposals as pr

SCHEMA = 2
SPECIAL = (
    "parry",
    "armor",
    "platform",
    "drill",
    "egg",
    "corner",
    "evasion",
    "wall",
    "depth",
    "terrain",
    "string",
    "split",
    "escape",
    "shield",
    "chase",
    "overlap",
    "boundary",
)
# What each search did with the line. A cut is NOT a negative outcome.
CUT = 0
BEAM = 1
TAKEN = 2
FUTURE = 3
PROBED = 4
END = 5
REASONS = (
    "beam width or equivalent outcome",
    "retained",
    "in chosen game",
    "expanded",
    "random continuation",
    "completed draft",
)
DETAILS = np.dtype(
    [
        ("parent", "i4"),
        ("first", "i4"),
        ("size", "i4"),
        ("frame", "i4"),
        ("score", "f4"),
        ("stage", "u1"),
        ("phase", "u1"),
        ("kind", "S10"),
        ("moves", "i2", 2),
        ("flags", "i4", 2),
        ("damage", "f4", 2),
    ]
)
BATCH = np.dtype(
    [
        ("root", "i4"),
        ("solver", "S12"),
        ("task", "S10"),
        ("work", "i8"),
        ("lines", "i4"),
        ("depth", "i4"),
        ("kept", "i4"),
        ("valid", "i4"),
        ("best_first", "f4"),
        ("best_all", "f4"),
        ("probe", "?"),
        ("seconds", "f4"),
    ]
)
ALTERNATIVE = np.dtype(
    [
        ("from_batch", "i4"),
        ("node", "i4"),
        ("grade", "f4"),
        ("group", "i2", 2),
        ("attack", "i2", 2),
        ("style", "i2", 2),
    ]
)
# A fixed-size UNBIASED sample from before shortlist pruning. Score is
# a realized immediate result. The next decision can still be unknown.
OBSERVED = np.dtype(
    [
        ("batch", "i4"),
        ("family", "i2", 2),
        ("attack", "i2", 2),
        ("style", "i2", 2),
        ("valid", "?"),
        ("ticks", "i4"),
        ("grade", "f4"),
        ("damage", "f4", 2),
    ]
)
FIELDS = ("unopposed", "shield", "miss", "clumsy", "death", "valid_outside_shortlist")


def observable(node):
    from geometry import layout
    from roster import attributes

    x = features(node)
    stage = layout(node.end)
    x.extend(
        (stage.edge, stage.side, stage.top, stage.bottom, stage.platform_y, bool(stage.top_platform))
    )
    for p in node.end.p:
        x.extend(attributes(int(p.char_id)))
    x.extend(
        [
            node.end.stadium_phase != 0,
            node.end.stadium_type,
            node.end.p[0].stocks,
            node.end.p[1].stocks,
            node.beat.actor == 0,
            node.beat.actor == 1,
            node.beat.actor == 2,
            node.beat.duration,
        ]
    )
    return x


def masks(z):
    f = np.bitwise_or.reduce(z["flags"], axis=1)
    real = (z.dmg.sum(1) > 0.001) | ((f & (events.PS | events.CLANK | events.GRAB)) != 0)
    return (
        ~real,
        (f & (events.SHIELD | events.BREAK)) != 0,
        (z.miss != 0).any(1),
        (z.clumsy >= 16).any(1),
        (z.death_at > 0).any(1),
    )


def label(ok, val):
    return np.where(ok, np.clip(val, -20.0, 22.0), -21.0)


class Tree:
    def __init__(self, directory, seed, *, probe_rate=0.1):
        self.folder = Path(directory) / "branches"
        self.folder.mkdir(exist_ok=True)
        self.seed = int(seed)
        self.rng = np.random.default_rng([self.seed, 0x5E111])
        self.rate = probe_rate
        self.previous = 0
        self.clear()
        self.total = Counter()

    def clear(self):
        self.ids = {}
        self.details = []
        self.tapes = []
        self.count = 0
        self.batches = []
        self.state = []
        self.prunes = []
        self.samples = []
        self.proposals = []
        self.reasons = []
        self.pathways = []

    def node(self, p):
        if p is None:
            return -1
        idx = self.ids.get(p)
        if idx is not None:
            return idx
        parent = self.node(p.parent)
        idx = len(self.details)
        self.ids[p] = idx
        self.details.append(
            (
                parent,
                self.count,
                len(p.pads),
                p.frame,
                p.score,
                int(p.end.stadium_type),
                int(p.end.stadium_phase),
                p.beat.kind,
                p.beat.moves,
                p.beat.flags,
                p.beat.damage,
            )
        )
        self.tapes.append(p.pads)
        self.count += len(p.pads)
        self.reasons.append(CUT)
        return idx

    def mark(self, line, value):
        i = self.node(line)
        if self.reasons[i] != TAKEN and (self.reasons[i] in (CUT, BEAM) or value in (TAKEN, END)):
            self.reasons[i] = value
        return i

    def batch(
        self,
        node,
        name,
        task,
        work,
        n,
        depth,
        kept,
        seconds,
        *,
        valid=0,
        first=np.nan,
        best=np.nan,
        probe=False,
        rejected=None,
    ):
        idx = len(self.batches)
        self.batches.append(
            (
                self.mark(node, PROBED if probe else FUTURE),
                name,
                task,
                work,
                n,
                depth,
                kept,
                valid,
                first,
                best,
                probe,
                seconds,
            )
        )
        self.state.append(observable(node))
        self.prunes.append(rejected if rejected is not None else [0] * len(FIELDS))
        return idx

    def normal(self, node, aim, z, c, scripts, ok, scores, chosen, depth, seconds, *, probe=False):
        quality = label(ok, scores)
        # Compare two independent halves of the proposal bank. Even and
        # odd rows share each contiguous objective allocation.
        valid = int(ok.sum())
        reason = np.select(masks(z), range(5), 5)
        counts = np.bincount(reason, minlength=6)
        counts[-1] -= len(chosen)
        idx = self.batch(
            node,
            "probe" if probe else "play",
            aim.task,
            int(c.sum()),
            len(c),
            depth,
            len(chosen),
            seconds,
            valid=valid,
            first=float(quality[::2].max()),
            best=float(quality.max()),
            probe=probe,
            rejected=counts,
        )
        i = self.rng.choice(len(c), min(48, len(c)), replace=False)
        sample = np.empty(len(i), dtype=OBSERVED)
        sample["batch"] = idx
        sample["grade"] = quality[i]
        sample["ticks"] = c[i]
        sample["damage"] = z.dmg[i]
        sample["valid"] = ok[i]
        for k, col in (("family", "objective"), ("style", "style"), ("attack", "attack")):
            sample[k] = scripts[col][i]
        self.samples.append(sample)
        return idx

    def proposal(self, batch, line, score, plan=None):
        attrs = [(-1, -1)] * 3 if plan is None else [plan[k] for k in ("objective", "attack", "style")]
        self.proposals.append((batch, self.node(line), score, *attrs))

    def retain(self, kept):
        for node in kept:
            self.mark(node, BEAM)

    def draft(self, scene, node, score, name, robust):
        self.pathways.append(
            dict(
                root=self.node(scene.start),
                terminal=self.mark(node, END),
                grade=round(float(score), 4),
                robust=bool(robust),
                name=str(name),
                theme=scene.theme,
            )
        )

    def extra(self, d, scene, candidates, live, depth):
        """Independently sample a continuation from a pruned, playable line.
        Use separate randomness and leave the director's choices untouched.
        """
        if self.rng.random() >= self.rate:
            return
        from paths import add
        from rank import shortlist

        can = [
            (v, p) for v, p in candidates if p not in live and p.beat.kind in ("trade", "hit", "grab")
        ]
        if not can:
            return
        k = int(self.rng.integers(len(can)))
        v, node = can[k]
        e = d.e
        node.restore(e)
        aim = scene.aim(node, depth + 1)
        n = min(512, d.budget.batch)
        ns = e.roll_ns
        pads, t, m, s = pr.play(e, self.rng, n, 86, chase=True)
        z = events.measure(e.last, t, m, threads=e.threads)
        selected, values, focus, ok = shortlist(
            node, aim, t, m, z, cap=3, details=True, adjust=d.planner.balance
        )
        idx = self.normal(
            node, aim, z, m, s, ok, values, selected, depth + 1, (e.roll_ns - ns) * 1e-9, probe=True
        )
        for i in selected:
            child = add(node, pads[i, : m[i]], t[i, : m[i]], z[i], grade=values[i])
            self.proposal(idx, child, child.score + focus[i], s[i])
        node.snap = None
        self.total["probes"] += 1
        self.total["probe_frames"] += int(m.sum())

    def finish(self, index, final, steps):
        node = final
        while node:
            self.mark(node, TAKEN)
            node = node.parent
        final_id = self.node(final)
        work = steps - self.previous
        self.previous = steps
        batches = np.array(self.batches, dtype=BATCH)
        measured = int(batches["work"].sum())
        trace = dict(
            schema=SCHEMA,
            seed=self.seed,
            chosen=final_id,
            costs=dict(all=work, ordinary_and_traced=measured, remainder=work - measured),
            reasons=REASONS,
            filters=FIELDS,
            drafts=self.pathways,
        )
        folder = self.folder
        data = folder / f"stock-{index + 1}.npz"
        np.savez_compressed(
            data,
            info=json.dumps(trace),
            branches=np.array(self.details, dtype=DETAILS),
            decisions=batches,
            states=np.asarray(self.state, np.float32),
            pruned=np.asarray(self.prunes, np.int32),
            outcomes=np.asarray(self.reasons, np.int8),
            proposals=np.array(self.proposals, dtype=ALTERNATIVE),
            attempts=(np.concatenate(self.samples) if self.samples else np.empty(0, dtype=OBSERVED)),
            pads=np.concatenate(self.tapes),
        )
        with np.load(data, allow_pickle=False) as saved:
            if not np.array_equal(tape(saved, final_id), final.tape()):
                raise ValueError("Shared-prefix tree lost the delivered inputs")
        self.total.update(
            nodes=len(self.details),
            decisions=len(batches),
            samples=sum(map(len, self.samples)),
            bytes=data.stat().st_size,
        )
        self.clear()


def tape(tree, index=None):
    """Recover both pads, including a pruned branch, from shared input deltas."""
    if index is None:
        index = json.loads(str(tree["info"]))["chosen"]
    pad = tree["pads"]
    branches = tree["branches"]
    result = []
    while index >= 0:
        p = branches[index]
        if p["parent"] >= index:
            raise ValueError("Circular branch index")
        result.append(pad[p["first"] : p["first"] + p["size"]])
        index = p["parent"]
    return np.concatenate(result[::-1]) if result else blank(0)
