"""Follow a tech roll, then try the same pursuit against another tech.

One input on the collision frame selects the direction. Both attackers see
the same situation until the trajectories actually separate. Successful
responses must land during the two tech animations. The same two attacks
have to miss if the defender picks the other direction.
"""

import numpy as np

from arena import blank
import duels
import events as ev
import initiative
import proposals as pr
import reads


def describe(attack, other, t, m, j, split):
    """Validate a pair after the ordinary two-by-two pursuit tests."""
    k = 1 - j
    different = np.flatnonzero(np.asarray(attack)[:, k] != np.asarray(other)[:, k])
    if len(different) != 1:
        return
    tick = int(different[0])
    if not 0 <= tick < split < min(m[0], m[3]) - 3:
        return
    p = t.p
    if not np.array_equal(attack[: split + 1, j], other[: split + 1, j]):
        return
    a = attack[tick, k].copy()
    a["main_x"] = other[tick, k]["main_x"]
    if a != other[tick, k]:
        return
    active = p.action_id[[0, 3], tick, k]
    if active[0] not in (200, 201) or active[1] not in (199, 200, 201) or active[0] == active[1]:
        return
    if tick and np.isin(p.action_id[0, tick - 1, k], [199, 200, 201]):
        return
    for u, act in zip((0, 3), active):
        hit = int(m[u]) - 1
        if not (p.action_id[u, tick:hit, k] == act).all():
            return
    x = p.pos_x[:, :, k]
    if abs(x[0, tick] - x[3, tick]) > 0.25 or abs(x[0, split] - x[3, split]) <= 0.25:
        return
    delta = float(x[0, m[0] - 1] - x[0, tick])
    move = float(p.pos_x[0, m[0] - 1, j] - p.pos_x[0, split, j])
    gap = float(x[0, tick] - p.pos_x[0, tick, j])
    if abs(delta) < 8 or gap * delta < 0 or move * np.sign(delta) < 6:
        return
    return dict(
        frame=int(t.frame[0, tick]),
        states=active.astype(int).tolist(),
        roll=round(delta, 3),
        follow=round(move, 3),
    )


def options(e, rng, k, count, horizon):
    """Try both early and delayed attacks. The roll itself is committed."""
    j = 1 - k
    s = pr.propose(rng, count)
    s.style[:, k] = -2
    s.style[:, j] = rng.choice([pr.STAND, pr.HOP, pr.FULL, pr.RUN_IN, pr.CROSS, pr.PIVOT, pr.JC], count)
    s.delay[:, j] = rng.integers(0, 15, count)
    s.objective[:, j] = rng.choice([pr.GENERIC, pr.CHASE, pr.PURSUE], count)
    data = blank(count, horizon)
    t, m = e.run(data, stop=1, scripts=s)
    z = ev.measure(e.last, t, m, threads=e.threads)
    r = np.arange(count)
    hits = t.h[:, -1, k]
    valid = (
        (m >= 4)
        & initiative.clean(z)
        & (hits.kind == 1)
        & (hits.source == j)
        & (z.dmg[:, k] >= 2)
        & (z.dmg[:, j] == 0)
        & (t.p.action_id[r, np.maximum(m - 2, 0), k] == e.now.p[k].action_id)
        & (z.whiff.sum(1) <= 1)
    )
    if not valid.any():
        return
    score = np.minimum(z.dmg[:, k], 16) * 0.16 + np.minimum(z.stride[:, j], 36) * 0.06 - 0.18 * m
    use = list(duels.diverse(valid, score, [m, hits.action, t.p.pos_x[:, -1, j] // 4], 28))
    return data[use], m[use], score[use], hits.action[use]


def cross(e, work, common, left, right, x, y, k, *, fast):
    """Test both attacks against both rolls on the same simulation clock."""
    j = 1 - k
    a, n, score, move = left
    b, r, value, strike = right
    v, u = np.indices((len(n), len(r))).reshape(2, -1)
    wait = n[v] - r[u]
    ok = (wait >= 0) & (wait <= 9)
    rank = score[v] + 0.5 * value[u] + (move[v] != strike[u]) * 1.6 - 0.09 * wait
    keep = list(duels.diverse(ok, rank, [move[v], strike[u], n[v] // 3, wait // 3], 32 if fast else 72))
    if not keep:
        return []
    start = len(common) + len(x)
    steps = int(n[v[keep]].max())
    count = work.fit(len(keep), 4 * (start + steps))
    if not count:
        return []
    keep = keep[:count]
    v, u = v[keep], u[keep]
    first = blank(count, start + steps)
    first[:, : len(common)] = common
    first[:, len(common) : start] = x
    first[:, start:] = a[v, :steps]
    second = first.copy()
    second[:, len(common) : start] = y
    second[:, start:] = b[u, :steps]
    # After the earlier matched hit, release the attacker's stick for the
    # remaining frames in the missed cross. Both defenses stay identical.
    second[:, start:, j][np.arange(steps) >= r[u, None]] = blank(1)[0, 0]
    duels.clamp(first)
    duels.clamp(second)
    split = np.full(count, start - 1)
    yes, t, m, z, sep = reads.matrix(e, first, second, j, start + n[v], split)
    out = []
    for d in np.flatnonzero(yes):
        length = int(m[d, 0])
        raw = first[d, :length]
        alt = second[d, :length]
        check = describe(raw, alt, t[d], m[d], j, start - 1)
        if not check:
            continue
        at = int(e.now.frame) + 1
        proof = dict(
            origin="read",
            player=j,
            starter=int(t.h.action[d, 0, -1, k]),
            contact=at + length - 1,
            reveal=at + start - 1,
            tech_roll=check,
            damage=round(float(z.dmg[d, 0, k]), 2),
            travel=round(float(z.stride[d, 0, j]), 2),
            separation=round(float(sep[d]), 3),
            alternative=dict(
                contact=at + int(m[d, 3]) - 1,
                move=int(t.h.action[d, 3, -1, k]),
                defense=initiative.difference(alt, raw, at, k),
                attack=initiative.difference(alt, raw, at, j),
            ),
        )
        out.append(initiative.Start(raw.copy(), j, proof, float(rank[keep[d]])))
    return out


def pursue(e, rng, rows, tick, k, work, *, fast):
    """Reopen a sampled landing, leaving both players' approach intact."""
    if tick < 0 or tick + 1 >= len(rows):
        return []
    saved = e.checkpoint()
    try:
        common = duels.clamp(rows[:tick].copy())
        if len(common):
            e.advance(common)
        if e.now.done:
            return []
        start = e.checkpoint()
        trial = blank(3, 10)
        length = min(10, len(rows) - tick)
        trial[:, :length] = rows[tick : tick + length]
        trial.main_x[:, 0, k] = [-80, 0, 80]
        trial.main_y[:, 0, k] = 0
        duels.clamp(trial)
        if work.fit(3, 10) < 3:
            return []
        t, m = e.run(trial, stop=1)
        state = t.p.action_id[:, 0, k]
        if sorted(state.tolist()) != [199, 200, 201]:
            return []
        # Keep the outward roll in the game if both alternative chases are earned.
        pos = t.p.pos_x[:, 0, k]
        direction = np.sign(pos[0] - t.p.pos_x[0, 0, 1 - k])
        order = np.argsort(-(t.p.pos_x[:, 9, k] - pos) * direction)
        a = int(order[0])
        if state[a] == 199:
            return []
        b = int(np.flatnonzero(state == 199)[0])
        other = next(i for i in range(3) if i not in (a, b))
        separated = np.flatnonzero(
            (abs(t.p.pos_x[a, :, k] - t.p.pos_x[b, :, k]) > 0.25)
            & (abs(t.p.pos_x[a, :, k] - t.p.pos_x[other, :, k]) > 0.25)
        )
        if not len(separated):
            return []
        cut = int(separated[0]) + 1
        if cut < 2 or m.min() <= cut:
            return []
        horizon = 42 - cut
        n = work.fit(322 if fast else 768, 3 * horizon)
        if n < 90:
            return []
        found = {}
        for side in (a, b, other):
            e.rollback(start)
            e.advance(trial[side, :cut])
            found[side] = options(e, rng, k, n, horizon)
            if not found[a]:
                return []
            if a == side or not found[side]:
                continue
            e.rollback(saved)
            done = cross(
                e, work, common, found[a], found[side], trial[a, :cut], trial[side, :cut], k, fast=fast
            )
            if done:
                return done
            if work.fit(n, horizon) < n:
                return []
        return []
    finally:
        e.rollback(saved)


def targets(batch, count):
    """Sample real tech opportunities with room to pursue, including on a platform."""
    _, t, m, z = batch
    i, k = np.nonzero((z["flags"] & ev.FLOOR) != 0)
    if not len(i):
        return []
    tick = z.tech_at[i, k] - 1
    j = 1 - k
    p = t.p[i, np.maximum(tick, 0)]
    at = np.arange(len(i))
    x = p.pos_x[at, k]
    gap = x - p.pos_x[at, j]
    height = p.pos_y[at, k] - p.pos_y[at, j]
    ok = (
        (tick >= 0)
        & (tick <= 46)
        & (m[i] >= tick + 3)
        & (p.hitstun[at, j] <= 6)
        & (abs(gap) <= 34)
        & (abs(height) <= 29)
        & np.isin(p.action_id[at, k], (199, 200, 201))
    )
    score = -abs(gap) - abs(height) * 0.55 - 0.24 * tick - 0.19 * abs(x)
    choices = duels.diverse(
        ok,
        score,
        [k, tick // 6, gap // 6, height // 9, p.action_id[at, j], x // 12],
        count,
    )
    return [(i[u], int(tick[u]), int(k[u])) for u in choices]


def seek(e, rng, batch, work, *, fast, width):
    """Reserve time for the continuation after the first successful pursuit."""
    rows, _, m, _ = batch
    found = []
    cap = min(80000 if fast else 202000, (work.cap - work.used) // 2)
    budget = duels.Budget(e, cap)
    for i, tick, k in targets(batch, 4 if fast else 6):
        if budget.fit(128, 3 * 40) < 128:
            break
        result = pursue(e, rng, rows[i, : m[i]], tick, k, budget, fast=fast)
        work.note("tech_chase", tick=tick, target=k, found=len(result))
        found.extend(result)
        if len(found) >= width:
            break
    return initiative.spread(
        found, width, lambda q: (q.actor, q.evidence["starter"], q.evidence["contact"])
    )
