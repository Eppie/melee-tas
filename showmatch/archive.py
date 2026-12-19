"""Keep multiple kinds of promising paths independent of survival in the beam."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from geometry import layout
from arena import Match
import events as ev


def combo(node):
    side = node.beat.actor
    if side not in (0, 1):
        return 0
    n = 0
    for b in reversed(node.history):
        if b.actor != side or b.kind not in ("grab", "hit"):
            break
        n += 1
        if b.kind == "hit" and not b.flags[1 - side] & ev.TRUE:
            break
    return n


class Archive:
    def __init__(self, match, capacity=3):
        self.match = match if isinstance(match, Match) else Match(match)
        self.capacity = capacity
        self.bins = defaultdict(list)
        self.total = Counter()
        self.used = set()

    def record(self, category, node, value, detail=None):
        self.total[category] += 1
        entries = self.bins[category]
        if len(entries) >= self.capacity and entries[-1][0] >= value:
            return
        key = tuple((b.moves, b.kind) for b in node.history[-3:])
        if any(old == key and score >= value for score, old, *_ in entries):
            return
        entries[:] = [r for r in entries if r[1] != key]
        entries.append((float(value), key, node, detail))
        entries.sort(key=lambda r: -r[0])
        del entries[self.capacity :]

    def add(self, node):
        b = node.beat
        mask = b.flags[0] | b.flags[1]
        value = b.grade
        if b.kind == "trade":
            self.record("trade", node, value + 0.065 * sum(b.percent))
        if mask & (ev.WALL | ev.CEIL):
            self.record("reversal", node, value + int(bool(mask & ev.JUMP)))
        if mask & ev.SLIDE:
            self.record("slide", node, value)
        if mask & (ev.WAVE | ev.EC | ev.NIL):
            self.record("platform", node, value)
        if mask & (ev.PIVOT | ev.MOON | ev.CORNER) and b.kind in ("hit", "grab"):
            self.record("footwork", node, value)
        if b.kind == "clash":
            self.record("clash", node, value)
        if b.kind == "parry":
            self.record("parry", node, value)
        stage = layout(node.end)
        if min(b.y) < -18:
            self.record("recovery", node, min(-min(b.y), int(-stage.bottom)) * 0.08 + value)
        if max(abs(x) for x in b.x) > 117 or min(b.y) < -75:
            self.record("margin", node, max(max(abs(x) for x in b.x) - stage.side, stage.bottom - min(b.y)))
        if mask & ev.TRUE:
            length = combo(node)
            if length >= 3:
                self.record("combo", node, length + 0.025 * value)
        if b.kind == "hit":
            sequence = [(x.moves, x.boxes) for x in node.history[-7:] if x.actor >= 0]
            if len(sequence) >= 4:
                self.record("variety", node, len(set(sequence)) + 0.03 * value)

    def pick(self, categories):
        for name in categories:
            for _, _, node, _ in self.bins.get(name, []):
                if node not in self.used:
                    self.used.add(node)
                    return node

    def dump(self, folder):
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        manifest = {}
        for tag, entries in self.bins.items():
            manifest[tag] = []
            for i, (score, _, node, detail) in enumerate(entries):
                file = folder / f"{tag}-{i + 1}.npz"
                np.savez_compressed(
                    file, **self.match.archive_fields(), frame=node.frame, category=tag, tape=node.tape()
                )
                manifest[tag].append(
                    dict(
                        file=file.name,
                        frame=node.frame,
                        score=score,
                        event=node.beat.summary(),
                        detail=detail,
                    )
                )
        (folder / "index.json").write_text(
            json.dumps(
                dict(seed=self.match.seed, stage=self.match.stage,
                     stadium_transformations=self.match.stadium_transformations,
                     visits=self.total, entries=manifest), indent=2, allow_nan=False
            )
            + "\n"
        )
