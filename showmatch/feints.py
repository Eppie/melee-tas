"""A grab must lose to a real response, and win against a nearby input.
Search at an ordinary contact checkpoint. The original action and trigger
timing are recovered from the rollout, never from a stored continuation.
"""

import numpy as np
import capsules
import events
import duels
from contests import Route
from arena import blank, portable
import proposals as pr


def starts(e, d, o, c, j, rng, n):
    """Where could a grab have caught the incoming attack? Include
    run-ups and one-frame landings that lead into the active window.
    """
    k = 1 - j
    y = e.match.chars[j] == 14
    duration = 16 if y else 6
    hit = o.h.kind[:, -1]
    length = d.shape[1]
    # Fork while the grab could be started, not after a miss is observed.
    p = o.p[:, :, j]
    q = o.p[:, :, k]
    clock = np.arange(length)[None, :]
    ground = (
        (p.on_ground > 0)
        & (p.hitlag == 0)
        & (p.hitstun == 0)
        & (p.action_id > 13)
        & (
            ((p.action_id >= 14) & (p.action_id <= 24))
            | (p.action_id == 42)
            | (p.action_id == 43)
            | ((p.action_id >= 70) & (p.action_id <= 74))
            | ((p.action_id >= 199) & (p.action_id <= 201))
            | ((p.action_id >= 44) & (p.action_id <= 64) & (p.action_frame >= 12))
            | np.isin(p.action_id, [245, 246])
        )
    )
    ground &= (
        (clock + duration + 2 < c[:, None])
        & (clock + duration + 52 >= c[:, None])
        & (abs(p.pos_x - q.pos_x) < 49)
        & (abs(p.pos_y - q.pos_y) < 31)
        & (p.hurtbox_state == 0)
    )
    row, t = np.nonzero(ground)
    if len(row) == 0:
        return None
    end = np.minimum(t + duration, c[row] - 2)
    gap = abs(p.pos_x[row, end] - q.pos_x[row, end])
    height = abs(p.pos_y[row, end] - q.pos_y[row, end])
    cost = (
        0.45 * abs(gap - (12 if y else 8))
        + 0.34 * height
        + 0.19 * abs(c[row] - t - duration - 9)
        - 3 * (hit[row, j] == 1)
        + 2 * (~np.isin(p.action_id[row, t], [14, 15, 16, 17, 18, 19, 20, 21, 245]))
        + rng.uniform(0, 4, len(row))
    )
    count = min(len(row), n)
    ix = np.argsort(cost, kind="stable")[:count]
    row, t = row[ix], t[ix]
    # Hold all of the attacker's earlier commitments fixed. Their active
    # frames still need to be present after switching the other pad.
    kick = t + 1
    data = d[row].copy().view(np.recarray)
    target = data[:, :, j]
    ix = np.arange(len(row))
    target[clock >= kick[:, None]] = blank(1)[0, 0]
    turn = rng.integers(0, 4, len(ix))
    face = np.where(p.facing[row, t], 1, -1)
    toward = np.where(q.pos_x[row, t] > p.pos_x[row, t], 1, -1)
    speed = p.speed_ground_x_self[row, t]
    pivot = (turn == 1) | ((turn == 2) & (face != toward))
    target.main_x[ix[pivot], kick[pivot]] = toward[pivot] * 80
    late = (turn == 3) & (speed * face > 0)
    target.main_x[ix[late], kick[late]] = -face[late] * 80
    kick = kick + (pivot | late)
    target.buttons[ix, kick] = 16
    retry = ix[(turn > 0) & (kick + 2 < data.shape[1])]
    target.buttons[retry, kick[retry] + 2] = 16
    return data


def punish(e, rows, j):
    """The victim must still be recovering from a grab when hit."""
    op = 1 - j
    t, m = e.run(rows, stop=1)
    a = t.p.action_id[:, :, j]
    before = t.p[np.arange(len(m)), np.maximum(0, m - 2), j]
    grab = np.isin(a, [212, 214])
    lo = grab.argmax(1)
    age = m - 1 - lo
    actual = (t.h.kind[:, -1, j] == 1) & (t.h.kind[:, -1, op] == 0)
    ok = (
        actual
        & grab.any(1)
        & np.isin(before.action_id, [212, 214])
        & (age >= (16 if e.match.chars[j] == 14 else 6))
    )
    z = events.measure(e.last, t, m, threads=e.threads)
    ok &= ((z.miss == 0) & (z.clumsy <= 12) & (z.death_at == 0) & (z.idle <= 6)).all(1)
    return t, m, z, lo, ok


def alternate(e, rows, t, m, start, j, budget, *, count=14, geometry=False):
    """Choose perturbations on the escaping port, then replay both.
    Reject a putative dodge if the grab cannot be made to connect.
    """
    length = rows.shape[1]
    n = min(len(rows), budget.fit(len(rows) * count, length) // count)
    if n == 0:
        return []
    victim = 1 - j
    window = (16, 25) if e.match.chars[j] == 14 else (6, 12)
    data = np.repeat(rows[:n], count, axis=0).view(np.recarray)
    cols = data[:, :, victim]
    times = np.arange(length)[None, :]
    active = t.p.action_id[:n, :, victim]
    attack = ((active >= 44) & (active <= 69)) | (active >= 346)
    moving = times <= np.minimum(m[:n] - 2, start[:n] + window[1])[:, None]
    recent = moving & (times >= np.maximum(start[:n] - 18, 0)[:, None])
    first = np.where(attack & recent, times, length).min(1)
    first = np.minimum(first, start[:n] + window[0] - 1)
    first = np.clip(first, 1, length - 2)
    # Clear or delay an input on the escaping port. Cover both the
    # original motion and the final committed move.
    offsets = [0, -1, -2, -4, 1, 2, 3, 4]
    at = np.arange(n) * count
    names = []
    for k in range(count):
        index = at + k
        if k < 4:
            mask = times >= first[:, None] - [0, 1, 3, 5][k]
            if k in (1, 2):
                mask &= times <= first[:, None] + 1
            change = cols[index].copy()
            change[mask] = blank(1)[0, 0]
            cols[index] = change
            names.append(("neutral", None))
        elif k < 8:
            index_at = np.clip(first + offsets[k - 4], 0, length - 2)
            if k == 4:
                cols[index, index_at + 1] = cols[index, index_at]
                cols[index, index_at] = blank(1)[0, 0]
                names.append(("one_later", index_at))
            else:
                cols[index, index_at] = blank(1)[0, 0]
                names.append(("release", index_at))
        else:
            until = int(window[0]) - 1
            idx = np.clip(start[:n] + until - (k - 8), 0, length - 1)
            opposite = np.where(
                t.p.pos_x[np.arange(n), idx, victim] > t.p.pos_x[np.arange(n), idx, j], -80, 80
            )
            cols.main_x[index, idx] = opposite
            cols.main_y[index, idx] = 0
            names.append(("drift", idx))
    alt, steps = e.run(data, stop=1)
    caught = np.isin(alt.p.action_id[:, -1, victim], [223, 226])
    got = np.isin(alt.p.action_id[:, -1, j], [213, 215])
    moved = steps - np.repeat(start[:n] + 1, count)
    ok = (
        caught
        & got
        & (moved >= window[0] - 3)
        & (moved <= window[1] + 2)
        & (steps < np.repeat(m[:n], count))
    )
    if not ok.any():
        return []
    result = []
    ids = np.flatnonzero(ok)
    cases = set()
    for ix in sorted(ids, key=lambda i: (i % count < 4, abs(int(m[i // count]) - int(steps[i])))):
        k = ix // count
        trigger = ix % count
        at = int(steps[ix]) - 1
        term = int(m[k])
        rejected = data[ix, :term]
        changed = np.flatnonzero((rows[k, :term, victim] != rejected[:, victim]))
        if not len(changed) or int(changed[0]) >= at:
            continue
        if k in cases:
            continue
        cases.add(k)
        proposal = duels.clamp(rows[k, :term].copy())
        gap = None
        if geometry:
            pairs = []
            for sample in range(max(0, at - 2), min(at + 4, term - 1)):
                measure = capsules.distance(e, proposal, sample, victim)
                if measure:
                    pairs.append(measure)
            if pairs:
                gap = min(pairs, key=lambda pair: (not pair["depth"], pair["gap"]))
        x = t.p.pos_x[k]
        age = term - 1 - at
        dist = abs(x[at, victim] - x[at, j])
        crossing = np.sign(x[at, victim] - x[at, j]) != np.sign(x[start[k], victim] - x[start[k], j])
        hit = int(t.h.action[k, term - 1, j])
        score = (
            8.0
            + 3 * (len(changed) == 1)
            + 2.0 * (trigger == 4)
            + 2.0 * crossing
            - 0.08 * term
            - 0.10 * age
            - 0.11 * dist
            + 2.0 * (hit in (347, 348))
        )
        if gap:
            score += 3 * gap["depth"] + 2 / (1 + gap["gap"])
        proof = dict(
            grabber=j,
            grab=int(t.frame[k, start[k]]),
            on_change=int(alt.frame[ix, -1]),
            punish=int(t.frame[k, term - 1]),
            attack=int(hit),
            crossed=bool(crossing),
            edit=names[trigger][0],
            port=victim,
            changes=[
                dict(frame=int(e.now.frame + 1 + i), pad=[int(v) for v in rejected[i, victim].tolist()])
                for i in changed[:64]
            ],
        )
        if gap:
            proof["capsules"] = gap
        result.append(Route(proposal, float(score), "depth", proof))
        if len(result) >= 4:
            break
    return sorted(result, key=lambda r: -r.value)


def search(e, rng, budget, *, batch=None, n=1024, length=83, rounds=3, geometry=False, grabbers=(0, 1)):
    """Attack from the current spacing or a live approach. Stop at the
    missed grab's first punitive hit, so the other player can defend it.
    """
    results = []
    for turn in range(rounds):
        if turn == 0 and batch is not None:
            d, o, c = batch[:3]
        else:
            count = budget.fit(n, length)
            if count < 32:
                break
            d, o, c, s = pr.play(e, rng, count, length, 0.0, chase=True)
        for j in grabbers:
            count = budget.fit(n, d.shape[1])
            if count < 24:
                break
            alternate_rows = starts(e, d, o, c, j, rng, count)
            if alternate_rows is None:
                continue
            t, m, z, first, ok = punish(e, alternate_rows, j)
            score = (
                -0.12 * m
                + z.stride[:, 1 - j] * 0.11
                + z.dmg[:, j] * 0.27
                - 1.7 * z.whiff.sum(1)
                - 0.15 * z.still.sum(1)
            )
            p = t.p[:, -1, 1 - j]
            ix = list(duels.diverse(ok, score, [m, first, p.pos_x, p.pos_y, p.action_id], 32))
            budget.note("grab-punish", port=j, attempts=len(m), hits=int(ok.sum()), distinct=len(ix))
            if ix:
                options = alternate(
                    e, alternate_rows[ix], t[ix], m[ix], first[ix], j, budget, geometry=geometry
                )
                results.extend(options)
        if results:
            break
    return sorted(results, key=lambda r: -r.value)


def tighten(e, option, budget, *, columns=9, geometry=True):
    """Find the border of the grab on each port's motion. Retain only
    adjacent stick values changing the same punish into a caught fighter."""
    data = option.rows
    length = len(data)
    if budget.fit(161, length) < 161:
        return
    t, _ = e.run(data[None])
    j = option.proof["grabber"]
    victim = 1 - j
    p = t.p[0]
    initial = int(e.now.frame) + 1
    approach = option.proof["grab"] - initial
    decision = option.proof["on_change"] - initial
    prior = [int(edit["frame"]) - initial for edit in option.proof["changes"]]
    priority = []
    for k in range(2):
        fighter = p[:, k]
        x = data.main_x[:, k]
        # Try a real flick, landing, turn, or last unguided frame of drift.
        actions = fighter.action_id
        changed = np.r_[True, actions[1:] != actions[:-1]]
        moving = np.abs(fighter.speed_air_x_self) + np.abs(fighter.speed_ground_x_self) > 0.35
        ix = np.arange(length)
        merit = (
            2 * changed
            + 1.5 * moving
            + 0.8 * (x != 0)
            + 2.0 * np.isin(actions, [27, 28, 18, 20, 29, 43])
        )
        merit += 3.0 * np.isin(ix, prior) * (k == victim)
        merit -= (0.03 * abs(ix - approach)) + 0.35 * (data.main_y[:, k] != 0)
        merit[ix > min(length - 2, decision)] = -np.inf
        for i in np.argsort(-merit)[:columns]:
            if not np.isfinite(merit[i]):
                break
            priority.append((merit[i], k, int(i)))
    priority = sorted(priority, reverse=True)[: min(columns, budget.fit(161 * columns, length) // 161)]
    if not priority:
        return None
    count = len(priority) * 161
    pads = blank(count, length)
    pads[:] = data
    for group, (v, port, at) in enumerate(priority):
        pads.main_x[group * 161 : group * 161 + 161, at, port] = np.arange(-80, 81)
    portable(pads)
    t, m, z, lo, ok = punish(e, pads, j)
    caught = np.isin(t.p.action_id[:, -1, victim], [223, 226]) & np.isin(
        t.p.action_id[:, -1, j], [213, 215]
    )
    attack = t.h.action[:, -1, j]
    ok &= (attack == option.proof["attack"]) & (lo == approach)
    border = (ok[1:] & caught[:-1]) | (ok[:-1] & caught[1:])
    edge = np.flatnonzero(border & (np.arange(count - 1) % 161 != 160))
    candidates = []
    for ix in edge:
        hit = int(ix + int(ok[ix + 1]))
        grasp = int(ix + int(caught[ix + 1]))
        _, port, at = priority[ix // 161]
        original = pads[hit, at, port]
        neighbor = pads[grasp, at, port]
        if abs(int(original.main_x) - int(neighbor.main_x)) != 1 or original.main_y != neighbor.main_y:
            continue
        missing = int(m[grasp] - 1)
        if missing >= m[hit] - 1 or at >= missing:
            continue
        if not duels.clean(e, t[grasp : grasp + 1], m[grasp : grasp + 1])[0]:
            continue
        details = None
        if geometry:
            near = []
            for u in range(max(0, missing - 1), min(missing + 3, m[hit] - 1)):
                q = capsules.distance(e, pads[hit], u, victim)
                if q:
                    near.append(q)
            if near:
                details = min(near, key=lambda x: (not x["depth"], x["gap"]))
        merit = 8.0 * (details is not None and details["depth"])
        if details:
            merit += 4 / (1 + max(0.0, details["gap"]) * 6.0)
        change = dict(
            port=port,
            frame=initial + at,
            main_x=int(neighbor.main_x),
            original=int(original.main_x),
            grab=int(t.frame[grasp, -1]),
        )
        proposal = pads[hit, : m[hit]].copy()
        proof = dict(
            grabber=j,
            grab=option.proof["grab"],
            on_change=change["grab"],
            attack=int(attack[hit]),
            punish=int(t.frame[hit, -1]),
            edit="one_unit",
            port=port,
            neighbors=[change],
        )
        if details:
            proof["capsules"] = details
        candidates.append(Route(proposal, option.value + merit, "depth", proof))
    if candidates:
        return max(candidates, key=lambda r: r.value)
