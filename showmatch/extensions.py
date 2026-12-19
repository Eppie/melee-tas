"""Extend a hit already in the game into a continuous moving combo.

A defender can defeat a line by becoming actionable even once before
the next hit. A new move has to follow the opening contact. Look for
a hit that needs the pursuer's airborne drift, or at least five distinct
attacks with two separate chases across open space.
"""

import numpy as np

import challenges
import duels
import events as ev
import geometry
import initiative
import paths


def uninterrupted(t, m, k):
    # A branch stops on the next contact. Ignore padding and the result
    # of that hit. The caller has checked the initial stun separately.
    prior = np.arange(t.shape[1])[None, :] < m[:, None] - 1
    return ~((t.p.hitstun[:, :, k] <= 0) & prior).any(axis=1)


def seeds(e, batch, width):
    rows, t, m, z = batch
    p = e.last.p[0]
    victims = np.flatnonzero((e.last.h[0].kind == 1) & (p.hitstun >= 6))
    if len(victims) != 1:
        return []
    k = int(victims[0])
    j = 1 - k
    if p[j].hitstun or e.last.h[0].source[k] != j or p[k].percent > 148:
        return []
    hit = t.h[:, -1, k]
    move = hit.action
    old = int(e.last.h[0].action[k])
    fresh = (move != old) & ~((move == old + 5) & (old >= 65) & (old <= 69))
    use = (
        (hit.kind == 1)
        & (hit.source == j)
        & fresh
        & (m <= 46)
        & (z.dmg[:, k] > 1)
        & (z.dmg[:, j] == 0)
        & (z.whiff.sum(1) == 0)
        & (t.p.hitstun[:, -1, k] >= 5)
        & (t.p.action_id[:, -1, j] == move)
        & ((z["flags"][:, k] & ev.TRUE) != 0)
    )
    if not use.any():
        return []
    use &= uninterrupted(t, m, k) & initiative.clean(z)
    stage = geometry.layout(e.now)
    use &= np.logical_not(challenges.helping(p, t, m, z, k, stage.edge))
    if not use.any():
        return []
    actor = t.p[:, -1, j]
    target = t.p[:, -1, k]
    height = actor.pos_y - geometry.below(t[:, -1], actor.pos_x, actor.pos_y, allow=4, stage=stage)
    landing = (actor.speed_y_self < -0.20) & (height < 6) & (height > -3)
    score = (
        0.11 * np.minimum(z.stride[:, j], 31)
        + 2.3 * landing
        + 1.1 * (target.hitstun < 35)
        + 0.04 * np.minimum(target.hitstun, 28)
        - 0.17 * m
    )
    result = []
    for i in duels.diverse(use, score, [move, hit.hitbox, actor.pos_x // 8, height // 5], width):
        proof = dict(
            origin="setup",
            player=j,
            contact=int(t.frame[i, -1]),
            starter=int(move[i]),
            travel=round(float(z.stride[i, j]), 2),
            damage=round(float(z.dmg[i, k]), 2),
            extending=int(e.now.frame),
        )
        result.append(initiative.Start(duels.clamp(rows[i, : m[i]].copy()), j, proof, float(score[i])))
    return result


def describe(e, t, proof):
    """Count body attacks, including the starting blow, on the unbroken stun clock."""
    j = proof["player"]
    k = 1 - j
    if (
        not len(t)
        or proof["extending"] != int(e.now.frame)
        or e.last.h[0].kind[k] != 1
        or e.last.h[0].source[k] != j
        or not e.last.p[0][k].hitstun
        or (t.p.hitstun[:-1, k] <= 0).any()
        or (t.h.kind[:, j] != 0).any()
    ):
        return
    hits = np.flatnonzero(t.h.kind[:, k] != 0)
    if len(hits) < 3 or hits[-1] != len(t) - 1:
        return
    if (t.h.kind[hits, k] != 1).any() or (t.h.source[hits, k] != j).any():
        return
    beats = paths.history(e.last, t)
    contacts = [b for b in beats if b.kind == "hit"]
    if [b.frame for b in contacts] != t.frame[hits].tolist():
        return
    changes = [b.frame for a, b in zip(contacts, contacts[1:]) if not paths.same_attack(a, b)]
    if changes != [r["frame"] for r in proof["replies"] if not r["tick"]] or len(changes) < 2:
        return
    source = int(e.last.h[0].action[k])
    start = contacts[0].moves[j]
    if source == start or (65 <= source <= 69 and start == source + 5):
        return
    if e.last.p[0][j].char_id == 10:
        from partners import SPIN

        if source in SPIN and start in SPIN:
            return
    return [int(e.now.frame), contacts[0].frame, *changes]


def changes(rows, t, frames, j):
    """Release just one sample of the pursuer's horizontal stick in flight.

    Prefer a long displacement. Keep C-stick and buttons, the complete
    defense, and every frame of the approach before this flight intact.
    """
    beginning = frames[0]
    ordered = []
    for a, b in zip(frames, frames[1:]):
        start, end = max(0, a - beginning), b - beginning - 1
        if end - start < 3:
            continue
        p = t.p[start:end, j]
        delta = abs(float(t.p.pos_x[end, j] - p.pos_x[0]))
        if delta < 8:
            continue
        v = rows[start:end, j]
        pure = (
            (abs(v["main_x"]) >= 32)
            & (v["buttons"] == 0)
            & (v["c_x"] == 0)
            & (v["c_y"] == 0)
            & (v["l"] == 0)
            & (v["r"] == 0)
        )
        indices = np.flatnonzero((p.on_ground == 0) & (p.hitlag == 0) & pure)
        if not len(indices):
            continue
        for h in np.unique(np.linspace(0, len(indices) - 1, min(len(indices), 7)).astype(int)):
            ordered.append((delta, int(indices[h]) + start, end))
    return sorted(ordered, key=lambda r: -r[0])


def probe(e, rows, t, proof, work=None):
    frames = describe(e, t, proof)
    if frames is None:
        return
    j = proof["player"]
    k = 1 - j
    candidates = changes(rows, t, frames, j)
    count = min(26, len(candidates))
    if work is not None:
        count = work.fit(count, len(rows))
    if not count:
        return
    trials = np.repeat(rows[None], count, axis=0)
    for i, (_, at, end) in enumerate(candidates[:count]):
        trials["main_x"][i, at, j] = 0
    test, m = e.run(trials)
    for i, (distance, at, end) in enumerate(candidates[:count]):
        if m[i] <= end:
            continue
        missed = test[i]
        # Same attacker animation at the intended impact. No early
        # contact and no change to any preceding hit.
        if (
            missed.h.kind[end].any()
            or missed.p.action_id[end, j] != t.p.action_id[end, j]
            or not np.array_equal(t.h[:end], missed.h[:end])
            or abs(float(missed.p.pos_x[end, j] - t.p.pos_x[end, j])) < 0.01
        ):
            continue
        return dict(
            contacts=frames,
            frame=int(t.frame[at]),
            axis=int(rows["main_x"][at, j]),
            impact=int(t.frame[end]),
            move=int(t.h.action[end, k]),
            travel=round(distance, 3),
            shift=round(float(missed.p.pos_x[end, j] - t.p.pos_x[end, j]), 4),
        )


def consequence(e, rows, proof):
    """Test through the original combo, not just its first changed collision.

    Stop the comparison on the first frame without hitstun. Inputs after
    that point assumed a different launch. A sample may change the timing
    of an early hit yet only cost the attacker a much later follow-up.
    """
    k = 1 - proof["player"]
    j = 1 - k
    mark = proof["drift"]
    start = int(e.now.frame) + 1
    at = mark["impact"] - start
    alt = rows.copy()
    alt["main_x"][mark["frame"] - start, j] = 0
    t, m = e.run(alt[None])
    n = int(m[0])
    changed = t[0, :n]
    if n <= at or changed.h.kind[at].any():
        raise ValueError("Counterfactual no longer misses at the original impact")
    gap = np.flatnonzero(changed.p.hitstun[:, k] == 0)
    end = min(int(gap[0]) + 1, n) if len(gap) else n
    h = changed.h[:end, k]
    hits = np.flatnonzero((h.kind == 1) & (h.source == j))
    later = hits[hits > at]
    caught = None
    if len(later):
        next_ = int(later[0])
        swing = changed.p[at : next_ + 1, j]
        if (
            h.action[next_] == mark["move"]
            and (swing.action_id == mark["move"]).all()
            and (np.diff(swing.action_frame) >= 0).all()
        ):
            caught = start + next_
    return alt[:end], dict(
        end=start + end - 1,
        outcome="miss_on_frame",
        impact=mark["impact"],
        same_attack=caught,
        through_stun=(hits + start).tolist(),
        first_without_stun=start + int(gap[0]) if len(gap) else None,
        damage=round(float(changed.p.percent[end - 1, k] - e.now.p[k].percent), 2),
    )


def runs(before, t):
    """Find existing four-attack strings directly in a continuous trace.

    Start from the last contact of the opening move and stop at the first
    contact of the last move. No information from the proposal tree is used.
    """
    group = []
    base = int(before.frame[0]) + 1
    for b in paths.history(before, t):
        j = b.actor
        i = b.frame - base
        valid = (
            b.kind == "hit" and j in (0, 1) and t.h.kind[i, 1 - j] == 1 and t.h.source[i, 1 - j] == j
        )
        if group:
            prev = group[-1][-1]
            if not valid or j != prev.actor or (t.p.hitstun[prev.frame - base : i, 1 - j] <= 0).any():
                if len(group) >= 4:
                    yield group
                group = []
        if valid:
            if group and paths.same_attack(group[-1][-1], b):
                group[-1].append(b)
            else:
                group.append([b])
    if len(group) >= 4:
        yield group


def inspect(e, passage, t, group):
    """Measure a sample in a chosen game, independently of the planner."""
    start = group[0][-1]
    entry = dict(
        from_frame=start.frame,
        through=group[-1][0].frame,
        player=start.actor,
        extending=start.frame,
        replies=[dict(frame=g[0].frame, tick=False) for g in group[2:]],
    )
    mark = probe(e, passage, t, entry)
    if not mark:
        return
    entry.update(drift=mark, contact=mark["impact"])
    _, comparison = consequence(e, passage, entry)
    entry["counterfactual"] = comparison
    # Label after-the-fact discoveries separately from plans the director
    # selected. A result from this pass never gets search credit.
    return dict(entry, solver="recorded", observed=True)


def scan(e, rows):
    """Recheck completed games after release, including generations by other planners."""
    root = e.checkpoint()
    try:
        e.reset()
        before = e.last.copy()
        t = e.advance(rows)
        groups = list(runs(before, t))
        cursor = 0
        found = []
        e.reset()
        for group in groups:
            a = group[0][-1].frame + 123
            b = group[-1][0].frame + 123
            e.advance(rows[cursor:a])
            cursor = a
            result = inspect(e, rows[a:b], t[a:b], group)
            if result:
                found.append(result)
        return found
    finally:
        e.rollback(root)


def pursuit(e, t, proof):
    """Accept a longer carry when two separate attacks actually close a gap.

    Measure both axes so rising through a platform also counts. A drifting
    victim can't create the whole effect. The attacker has to cover ground
    in the direction of the target. No claim is made about a one-frame miss.
    """
    frames = describe(e, t, proof)
    if not frames or len(frames) < 5 or frames[-1] - frames[0] > 36 * (len(frames) - 1):
        return
    j = proof["player"]
    k = 1 - j
    p = t.p
    positions = np.stack((p.pos_x, p.pos_y), axis=-1).astype(float)
    distance = np.linalg.norm(positions[:, j] - positions[:, k], axis=1)
    caught = []
    for a, b in zip(frames, frames[1:]):
        lo, hi = a - frames[0], b - frames[0] - 1
        if hi <= lo:
            continue
        apex = int(distance[lo:hi].argmax()) + lo
        separation = distance[apex]
        closed = separation - distance[hi]
        if separation < 19 or closed < 6:
            continue
        aim = positions[apex, k] - positions[apex, j]
        travel = float(np.dot(aim, positions[hi, j] - positions[apex, j]) / separation)
        if travel >= 8 and travel * 1.5 >= closed:
            caught.append(
                dict(
                    frame=b,
                    distance=round(float(separation), 3),
                    closed=round(float(closed), 3),
                    toward=round(travel, 3),
                )
            )
    if len(caught) >= 2:
        return dict(contacts=frames, catches=caught)
