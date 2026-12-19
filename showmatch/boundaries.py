"""Look for useful contact changes around a one-sample decision.

The offline miner tests both neighbors from physical inputs, using the live
game as its only oracle. A library contains recurrent context, input channel
and timing statistics. It cannot recover a tape, a game seed, or an absolute
coordinate. During search it biases at most half the experiments.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

from arena import Engine, Match, HERE, blank
from contests import Route
import counters
import duels
import events as ev
import geometry


VERSION = 1
FIELDS = ("main_x", "main_y")
# Exclude raw stick samples that would be remapped by the portable gate.
# A timing change moves a single one-tick gesture, preserving the motion
# on the other channels and the other player's entire controller.
PULSES = (("face", ("buttons",)), ("c", ("c_x", "c_y")), ("trigger", ("l", "r")))
SURFACE = ev.EC | ev.SLIDE | ev.WALL | ev.CEIL | ev.NIL | ev.TEETER | ev.LEDGE | ev.TECH
CLEAN = ev.SHIELD | ev.BREAK


@dataclass(frozen=True)
class Edit:
    tick: int
    player: int
    channel: str

    def number(self, rows):
        return int(rows[self.channel][self.tick, self.player]) if self.channel in FIELDS else 0

    def apply(self, rows, offset):
        t, j = self.tick, self.player
        if self.channel in FIELDS:
            rows[self.channel][t, j] += offset
        elif offset:
            channels = dict(PULSES)[self.channel]
            for field in channels:
                rows[field][t + offset, j] = rows[field][t, j]
                rows[field][t, j] = 0


def edits(rows, stop=None):
    """Generate legitimate symmetrical tests. No axis clamp may move a
    second channel. Shift an isolated digital, trigger or C-stick pulse
    only when there is a spare sample on each side.
    """
    stop = len(rows) if stop is None else min(len(rows), stop)
    for field, other in (FIELDS, FIELDS[::-1]):
        x = abs(rows[field][:stop, :2].astype(int))
        y = abs(rows[other][:stop, :2].astype(int))
        valid = (x > 0) & (x < 80) & ((x + 1) ** 2 + y * y <= 6480)
        valid &= ~(((x == 79) & (y > 0) & (y <= 6)) | ((y == 80) & (x <= 7)))
        for t, j in np.argwhere(valid):
            yield Edit(int(t), int(j), field)
    for name, fields in PULSES:
        used = np.logical_or.reduce([rows[field][:stop, :2] != 0 for field in fields])
        isolated = used[1:-1] & ~used[:-2] & ~used[2:]
        if name == "face":
            # The digital trigger has a matching analog channel.
            isolated &= (rows.buttons[1 : stop - 1, :2] & 0x60) == 0
        if name == "trigger":
            isolated &= (rows.buttons[1 : stop - 1, :2] & 0x60) == 0
        for t, j in np.argwhere(isolated):
            yield Edit(int(t) + 1, int(j), name)


def phase(p):
    if p.hitlag:
        return "hitlag" if p.hitstun else "freeze"
    if p.hitstun:
        return "hitstun"
    a = int(p.action_id)
    if 199 <= a <= 204 or 252 <= a <= 263:
        return "recovery"
    if 65 <= a <= 69 or 44 <= a <= 64 or a >= 341:
        return "attack"
    if 70 <= a <= 74 or a in (42, 43):
        return "landing"
    return "ground" if p.on_ground else "air"


def context(state, j):
    """Reflect relative coordinates into the actor's facing direction."""
    a, b = state.p[j], state.p[1 - j]
    flip = 1 if a.facing else -1

    def vel(p):
        return (
            p.speed_x_attack + (p.speed_ground_x_self if p.on_ground else p.speed_air_x_self),
            p.speed_y_self + p.speed_y_attack,
        )

    u, v = vel(a)
    r, s = vel(b)
    dx = float((b.pos_x - a.pos_x) * flip)
    dy = float(b.pos_y - a.pos_y)
    if abs(a.pos_x) > geometry.layout(state).edge - 5:
        surface = "outside" if a.pos_y < 0 else "edge"
    else:
        surface = "platform" if a.pos_y > 7 and a.on_ground else "floor" if a.on_ground else "above"
    sign = lambda n: 1 if n > 0.55 else -1 if n < -0.55 else 0
    return dict(
        phase=phase(a),
        opponent=phase(b),
        surface=surface,
        side=sign(dx),
        distance=min(4, int(abs(dx) // 12)),
        height=sign(dy / 8),
        velocity=[sign((r - u) * flip), sign(s - v)],
        jump=bool(a.jumps_left),
        grounded=bool(a.on_ground),
        frame_bin=min(7, max(0, int(a.action_frame) // 4)),
        resource=[int(a.percent) // 50, int(b.percent) // 50],
    )


def family(info, channel):
    # Broad groups pool analogous motion on different fighters. Recheck
    # finer state within each group before using it to steer a proposal.
    return "/".join([info["phase"], info["surface"], channel])


def neighborhood(info):
    return (
        info["side"],
        info["distance"],
        info["height"],
        *info["velocity"],
        info["jump"],
        info["grounded"],
        info["frame_bin"],
        *info["resource"],
    )


class Patterns:
    def __init__(self, file):
        raw = json.loads(Path(file).read_text())
        if raw.get("schema") != VERSION:
            raise ValueError("Unsupported discovery schema")
        self.groups = raw["patterns"]

    def score(self, info, channel, until):
        group = self.groups.get(family(info, channel))
        if not group:
            return 0.0
        key = neighborhood(info)
        best = 0.0
        for near in group["centers"]:
            diff = sum(x != y for x, y in zip(key, near["state"], strict=True))
            if diff <= 4:
                best = max(best, group["rate"] * (5 - diff) / (1 + 0.12 * abs(near["before"] - until)))
        return best


def sample(before, rows, t, stop, rng, quota, patterns=None):
    pool = list(edits(rows, stop))
    if not pool:
        return []
    rng.shuffle(pool)
    if patterns and len(pool) > quota:

        def score(edit):
            state = before if not edit.tick else t[edit.tick - 1]
            info = context(state, edit.player)
            return patterns.score(info, edit.channel, stop - edit.tick)

        # Leave the other half entirely unguided, even with a large library.
        cut = (quota + 1) // 2
        pool = pool[:cut] + sorted(pool[cut:], key=score, reverse=True)
    return pool[:quota]


def gesture(rows, edit, displacement):
    result = rows.copy()
    edit.apply(result, displacement)
    return result


def diffs(z):
    """Compare independently measured contacts, surfaces and resources.
    First axis consists of triples in negative, center, positive order.
    """
    n = len(z) // 3

    def changed(arr, threshold=0):
        d = np.asarray(arr).astype(float).reshape(n, 3, -1)
        return (np.ptp(d, axis=1) > threshold).any(1)

    flags = z["flags"]
    return dict(
        contact=changed(z.move) | changed(z.dmg, 0.05) | changed(flags & (ev.GRAB | ev.PS | ev.CLANK)),
        surface=changed(flags & SURFACE),
        survival=changed(z.death_at > 0),
        action=changed(z.free, 4) | changed(z.last_stun, 6),
    )


def sweep(e, rows, tests, *, stop=True):
    """The identical base tape is simulated once, including both players."""
    if not tests:
        raise ValueError("Empty sweep")
    n = len(tests)
    data = blank(1 + n * 2, len(rows))
    data[:] = rows
    for k, edit in enumerate(tests):
        edit.apply(data[1 + 2 * k], -1)
        edit.apply(data[2 + 2 * k], 1)
    out, c = e.run(data, stop=int(stop))
    z = ev.measure(e.last, out, c, threads=e.threads)
    ids = np.arange(1, 1 + 2 * n).reshape(n, 2)
    ix = np.stack([ids[:, 0], np.zeros(n, int), ids[:, 1]], axis=1)
    changed = diffs(z[ix.ravel()])
    hit = (z.dmg > 0.001) | ((z["flags"] & ev.GRAB) != 0)
    changed["winner"] = (np.ptp(hit[ix].astype(int), axis=1) > 0).any(1)
    contact = (out.h.kind != 0).any(2)
    first = np.where(contact.any(1), contact.argmax(1) + 1, c)
    changed["timing"] = np.ptp(first[ix], axis=1) >= 5
    return data, out, c, z, ix, changed


def summarize(t, c, z, i):
    return dict(
        last=int(t.frame[i, -1]),
        ticks=int(c[i]),
        moves=z.move[i].tolist(),
        damage=np.round(z.dmg[i].astype(float), 2).tolist(),
        stocks=t.p.stocks[i, -1].tolist(),
        surfaces=(z["flags"][i] & SURFACE).tolist(),
        actionable=z.free[i].tolist(),
        states=t.p.action_id[i, -1].tolist(),
    )


def relevant(z, ix, tests):
    good = (z.miss.sum(1) == 0) & (z.clumsy.max(1) < 11) & (z.halo.sum(1) == 0)
    j = np.asarray([test.player for test in tests])[:, None]
    k = 1 - j
    dealt = z.dmg[ix, k]
    received = z.dmg[ix, j]
    sole = (dealt > 0) & (received < 0.001)
    new = sole & (good[ix]) & (z.death_at[ix, j] == 0)
    spike = new & (
        (dealt >= dealt.min(1)[:, None] + 4)
        | (received.max(1)[:, None] > 0)
        | (z.death_at[ix, j].max(1)[:, None] > 0)
    )
    return spike


def inspect(e, rng, work, batch, *, width=5, count=112, patterns=None):
    """Propose a one-input change which benefits its author. A movement
    boundary is only a lead until the resulting hit earns a continuation.
    """
    data, t, c, z = batch
    clean = (z.miss.sum(1) == 0) & (z.death_at.sum(1) == 0) & (z.halo.sum(1) == 0)
    near = (z.closest.min(1) < 26) & (z.attack_at.sum(1) > 0)
    grade = (
        0.12 * z.dmg.sum(1)
        + 0.26 * z.stride.sum(1)
        - 0.16 * c
        + 1.9 * near
        - 0.3 * z.closest.min(1)
        - 2 * z.whiff.sum(1)
        + rng.uniform(0, 2, len(c))
    )
    challengers = duels.diverse(
        clean & near & (c >= 9) & (c < 60),
        grade,
        [z.move[:, 0], z.move[:, 1], c // 5, z.attack_at.sum(1) // 4],
        width,
    )
    choices = []
    for i in challengers:
        n = int(c[i])
        length = min(n + 10, data.shape[1])
        rows = duels.clamp(data[i, :length].copy())
        quota = min(count, (work.fit(2 * count + 1, length) - 1) // 2)
        if quota <= 0:
            break
        tests = sample(e.now, rows, t[i], n, rng, quota, patterns)
        if not tests:
            continue
        pads, out, m, stats, ix, changed = sweep(e, rows, tests)
        useful = relevant(stats, ix, tests)
        for a, b in np.argwhere(useful):
            edit = tests[a]
            row = ix[a, b]
            j = edit.player
            # Require an interaction after the changed input on every
            # branch. One isolated pulse that never starts is no evidence.
            if min(m[ix[a]]) <= edit.tick + 1 or m[row] > n + 3 or m[row] - edit.tick > 34:
                continue
            if (stats["flags"][row] & CLEAN).any():
                continue
            signal = [name for name, v in changed.items() if v[a]]
            info = context(e.now if edit.tick == 0 else t[i, edit.tick - 1], j)
            single = useful[a].sum() == 1 and b == 1
            grade = (
                3.3 * bool(single)
                + 2.6 * bool(changed["winner"][a])
                + 1.5 * bool(changed["surface"][a])
                + 0.2 * float(stats.dmg[row, 1 - j])
                - 0.14 * m[row]
                - 0.11 * stats.still[row].sum()
            )
            proof = dict(
                player=j,
                frame=int(e.now.frame + 1 + edit.tick),
                channel=edit.channel,
                offset=int(b) - 1,
                center=edit.number(rows),
                isolated=bool(single),
                signal=signal,
                context=info,
                contacts=[summarize(out, m, stats, k) for k in ix[a]],
            )
            choices.append(Route(pads[row, : m[row]].copy(), float(grade), "boundary", proof))
    work.note("boundary", witnesses=len(choices))
    choices.sort(key=lambda r: -r.value)
    selected = []
    seen = set()
    for r in choices:
        key = r.rows.tobytes()
        if key not in seen:
            selected.append(r)
            seen.add(key)
    return counters.answer(e, rng, work, selected, count=168, width=min(3, width))


def mine(folder, rng, threads, *, windows=50, quota=70):
    """Replay a game in order. Scan inputs immediately before contacts.
    Export hypotheses independently of a viewer accepting the original.
    """
    config = json.loads((folder / "config.json").read_text())
    match = Match(**config["match"])
    pads = np.load(folder / "inputs.npy", allow_pickle=False).view(np.recarray)
    result = []
    counts = Counter()
    tests = Counter()
    with Engine(match, threads) as e:
        trace = e.restart(pads)
        hits = np.flatnonzero(trace.h.kind.any(1))
        selected = set(rng.choice(hits, size=min(windows, len(hits)), replace=False))
        e.reset()
        prev = 0
        root = 0
        for hit in hits:
            start = max(prev, int(hit) - 33)
            prev = int(hit) + 1
            if hit not in selected or hit - start < 4:
                continue
            e.advance(pads[root:start])
            root = start
            if e.now.done:
                break
            rows = pads[start : min(len(trace), hit + 24)]
            end = hit - start + 1
            choices = sample(e.now, rows, trace[start:], end, rng, quota)
            if not choices:
                continue
            d, t, c, z, ix, changed = sweep(e, rows, choices, stop=False)
            assert np.array_equal(t[0], trace[start : start + len(rows)])
            counts["windows"] += 1
            counts["sweeps"] += len(choices)
            counts.update({k: int(v.sum()) for k, v in changed.items()})
            changed_rows = np.logical_or.reduce(list(changed.values()))
            useful = relevant(z, ix, choices)
            counts["converted"] += int(useful.any(1).sum())
            for index, edit in enumerate(choices):
                obs = trace[start + edit.tick - 1] if start + edit.tick else e.now
                ctx = context(obs, edit.player)
                name = family(ctx, edit.channel)
                tests[name] += 1
                if not changed_rows[index]:
                    continue
                neighbors = ix[index]
                votes = useful[index]
                useful_offsets = [int(i - 1) for i in np.flatnonzero(votes)]
                prefix = hashlib.sha256(pads[: start + edit.tick].tobytes()).hexdigest()
                result.append(
                    dict(
                        group=name,
                        context=ctx,
                        frame=int(obs.frame + 1),
                        input=edit.number(rows),
                        port=edit.player,
                        channel=edit.channel,
                        until=int(end - edit.tick),
                        prefix=prefix,
                        seed=match.seed,
                        chars=list(match.chars),
                        stage=match.stage,
                        signal=[k for k, v in changed.items() if v[index]],
                        useful=useful_offsets,
                        isolated=useful_offsets == [0],
                        outcomes=[summarize(t, c, z, row) for row in neighbors],
                    )
                )
        counts["frames"] = e.steps
    return dict(
        path=str(folder.resolve()),
        seed=match.seed,
        tests=dict(tests),
        counts=dict(counts),
        observations=result,
    )


def group(studies, *, minimum=3):
    """Promote only repeated state families. Count one decision per prefix,
    and require it to generalize to a different seed even within the family.
    """
    checked = Counter()
    proposals = defaultdict(list)
    seen = set()
    for study in studies:
        checked.update(study["tests"])
        for obs in study["observations"]:
            identity = (obs["seed"], obs["prefix"], obs["port"], obs["channel"])
            if obs["useful"] and identity not in seen:
                proposals[obs["group"]].append(obs)
                seen.add(identity)
    out = {}
    for name, repeated in proposals.items():
        confirmed = []
        for obs in repeated:
            state = neighborhood(obs["context"])
            peers = {
                p["seed"]
                for p in repeated
                if p["seed"] != obs["seed"]
                and p["prefix"] != obs["prefix"]
                and sum(x != y for x, y in zip(neighborhood(p["context"]), state)) <= 4
            }
            if len(peers) < minimum - 1:
                continue
            confirmed.append((len(peers), dict(state=state, before=obs["until"])))
        if not confirmed:
            continue
        confirmed.sort(key=lambda q: -q[0])
        out[name] = dict(
            tries=checked[name],
            converted=len(confirmed),
            seeds=len(set(obs["seed"] for obs in repeated)),
            rate=(len(confirmed) + 1) / (checked[name] + 12),
            centers=[v for _, v in confirmed[:18]],
        )
    return dict(schema=VERSION, patterns=out)


def check_split(library, seeds):
    """Use evaluation-only provenance. The live search reads only patterns.json."""
    library = Path(library)
    record = library.with_suffix(".sources.json")
    if not record.is_file():
        raise ValueError("Regroup the original studies before evaluation to identify training seeds")
    source = json.loads(record.read_text())
    if source["sha256"] != hashlib.sha256(library.read_bytes()).hexdigest():
        raise ValueError("Pattern file does not match its training record")
    overlap = set(source["seeds"]).intersection(seeds)
    if overlap:
        raise ValueError(f"Pattern training and evaluation share seeds {sorted(overlap)}")
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path, nargs="+")
    p.add_argument("--regroup", action="store_true", help="use saved *-study.json files as inputs")
    p.add_argument("--out", type=Path, default=HERE / "measurements" / "boundaries")
    p.add_argument("--windows", type=int, default=50)
    p.add_argument("--quota", type=int, default=70)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--seed", type=int, default=508132)
    a = p.parse_args()
    from showmatch import destination, save_json

    out = destination(a.out)
    studies = []
    for k, folder in enumerate(a.games):
        study = (
            json.loads(folder.read_text())
            if a.regroup
            else mine(
                folder, np.random.default_rng([a.seed, k]), a.threads, windows=a.windows, quota=a.quota
            )
        )
        print(k, folder, study["counts"])
        save_json(out / f"{k:02}-study.json", study)
        studies.append(study)
    library = group(studies)
    save_json(out / "patterns.json", library)
    save_json(
        out / "patterns.sources.json",
        dict(
            sha256=hashlib.sha256((out / "patterns.json").read_bytes()).hexdigest(),
            seeds=sorted({study["seed"] for study in studies}),
        ),
    )
    save_json(
        out / "totals.json", dict(sum((Counter(study["counts"]) for study in studies), Counter()))
    )
    print("Recurrent groups", list(library["patterns"]))


if __name__ == "__main__":
    main()
