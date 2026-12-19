"""Intercept a landing after a weak hit. Require the attacker to travel.

A hit only earns credit if the *same* attack still works after removing
the previous SDI. Also check the other diagonal of the counterfactual
matrix by removing the pursuer's run or drift on the way to the attack.
The game determines the actual landing, hit time, damage and hitbox.
"""

import numpy as np
from arena import blank, portable
from contests import Route
import events as ev
from geometry import below, layout
import duels
import proposals as pr
import roster


def lead_options(e, rng, work, *, n=2048, width=12, horizon=106):
    """Prefer hits that leave room to chase in either direction.
    Preserve weak contacts even if they lose an immediate damage ranking.
    """
    n = work.fit(n, horizon)
    if n < 24:
        return []
    s = pr.propose(rng, n)
    pr.converge(rng, e.now, s[: n // 4], horizon)
    data = blank(n, horizon)
    t, c = e.run(data, stop=1, scripts=s)
    z = ev.measure(e.last, t, c, threads=e.threads)
    p = t.p[:, -1]
    stage = layout(e.now)
    viable = duels.clean(e, t, c) & (z.death_at.sum(1) == 0) & (z.whiff.sum(1) <= 1)
    result = []
    for j in (0, 1):
        k = 1 - j
        valid = (
            viable
            & (z.dmg[:, k] > 0)
            & (z.dmg[:, j] == 0)
            & (p.hitlag[:, k] > 1)
            & (p.hitstun[:, k] >= 12)
        )
        if not valid.any():
            continue
        q = p[:, j]
        v = p[:, k]
        floor = below(t[:, -1], q.pos_x, q.pos_y, stage=stage)
        land = q.pos_y - floor
        # The release velocities are pre-DI. Ranking this forecast never
        # substitutes for sampling the actual responses at the next node.
        horizon = np.clip(v.hitstun.astype(float) - 6, 16, 32)
        time = horizon * (
            1 - 0.026 * horizon / np.maximum(0.2, np.hypot(v.speed_x_attack, v.speed_y_attack))
        )
        projected = v.pos_x + v.speed_x_attack * time
        separation = abs(projected - q.pos_x)
        reach = roster.attributes(e.match.chars[j])[-1]
        intercept = np.maximum(0, abs(projected) - stage.edge - reach)
        distance = np.abs(separation - (reach + 9))
        merit = (
            0.015 * (v.percent - q.percent)
            + 0.42 * np.minimum(6, z.dmg[:, k])
            - 0.06 * c
            - 0.23 * distance
            - 0.42 * intercept
            - 0.12 * np.maximum(0, land - 11)
            - 0.5 * np.maximum(0, abs(q.pos_x) - stage.edge)
            - 0.1 * np.maximum(0, -q.pos_y)
            - 0.32 * np.maximum(0, v.pos_y + time * (v.speed_y_attack - 1.6) - floor - 25)
            - 2.5 * z.whiff.sum(1)
            + 1.7 * (q.speed_y_self < -0.75)
            + 1.5 * (q.on_ground > 0)
            - 0.15 * z.idle.sum(1)
        )
        # Reserve a range of launch angles, aerial end-lag and spacing.
        for i in duels.diverse(
            valid, merit, [z.move[:, k], v.speed_x_attack // 0.65, v.pos_y // 9, c // 8], width
        ):
            result.append((merit[i], j, duels.clamp(data[i, : c[i]].copy())))
    result.sort(key=lambda row: -row[0])
    work.note("launches", available=len(result))
    return [rows for _, _, rows in result[:width]]


def clock(e, rng, s, data, j, start, end):
    """Sweep drift, fastfall, dash length, pivot and C-stick time.
    A second bank in the same simulation uses the reactive movement pilots.
    """
    p = e.last.p[0]
    k = 1 - j
    m = len(s)
    age = roster.attributes(int(p[j].char_id))[-2]
    ticks = data.shape[1]
    lag = int(p[k].hitlag)
    when = rng.integers(start, end, m)
    s.objective[:, j] = pr.TRADE
    s.attack[:, j] = rng.choice([5, 5, 5, 5, 5, 5, 6, 4, 1, 3], m)
    s.style[:, j] = rng.choice([pr.STAND, pr.CROSS, pr.PIVOT, pr.RUN_IN, pr.HOP, pr.DIVE], m)
    s.delay[:, j] = when + age
    s.objective[:, k] = rng.choice([pr.RECOVER, pr.CHASE, pr.GENERIC, pr.WALL], m)
    s.objective[: m // 4, k] = pr.FIXED_SDI
    # Enter a movement state as soon as landing lag ends, then throw
    # the attack on slightly different frames on either side of a turn.
    n = m * 3 // 5
    at = np.arange(ticks)[None, :]
    s.style[:n, j] = -2
    forward = np.sign(p[k].pos_x - p[j].pos_x) or 1
    lead = np.sign(p[k].pos_x + 0.84 * p[k].speed_x_attack * when[:n] - p[j].pos_x)
    lead = np.where(lead == 0, forward, lead)[:, None]
    run = rng.choice([-80, -60, 0, 0, 32, 65, 80, 80, 80, 80, 80, 80], (n, 1))
    turn = when[:n, None]
    base = rng.choice([1, 1, 1, -1, 0, 0], (n, 1))
    stop = turn - rng.choice([-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 7, 9], (n, 1))
    go = rng.integers(0, 10, (n, 1)) + max(0, int(p[j].hitlag) - 1)
    x = np.where(at < go, base * 80, np.where(at < stop, run, 0))
    pivot = rng.random((n, 1)) < 0.43
    x = np.where((at == turn - 1) & pivot, -80, x) * lead
    a = data[:n, :, j]
    a.main_x[:] = np.where(at >= turn, 0, x)
    timing = rng.integers(0, max(2, end - lag), (n, 1)) + lag
    down = (at == timing) & (at < turn - 2) & (rng.random((n, 1)) < 0.66)
    a.main_y[:] = np.where(down, -80, 0)
    a.main_x[down] = 0
    active = (at == turn) | ((at > turn) & (at <= turn + 5) & ((at - turn) % 2 == 0))
    a.c_x[:] = np.where(active, lead * 80, 0)
    if 65 <= p[j].action_id <= 69:
        a.l[:] = np.where((at < turn) & (at >= lag - 1) & (at % 5 == rng.integers(0, 5, (n, 1))), 78, 0)
    portable(data[:n])


def challenge(e, pads, j, lag, travel, commit, work):
    """Compare both releases and both attacks without changing their timing."""
    count, frames = pads.shape[:2]
    if not count or work.fit(count * 3, frames) < count * 3:
        return []
    data = np.tile(pads, (3, 1, 1)).view(np.recarray)
    k = 1 - j
    # First attack + neutral launch, stationary + original, stationary + neutral.
    for r in (0, 2):
        for field in ("main_x", "main_y", "c_x", "c_y"):
            data[field][r * count : (r + 1) * count, : max(lag - 1, 0), k] = 0
    for i in range(count):
        data.main_x[count + i :: count, : commit[i], j] = 0
    t, c = e.run(data, stop=1)
    z = ev.measure(e.last, t, c, threads=e.threads)
    checks = []
    for i in range(count):
        ix = np.arange(i, len(c), count)
        response = []
        for u in ix:
            response.append(
                dict(
                    frame=int(t.frame[u, -1]),
                    move=int(t.h.action[u, -1, k]),
                    damage=round(float(z.dmg[u, k]), 2),
                    counter=round(float(z.dmg[u, j]), 2),
                )
            )
        checks.append(
            dict(
                travel=round(float(travel[i]), 2),
                attacker=j,
                commit=int(e.now.frame + 1 + int(commit[i])),
                neutral=response[0],
                stationary=response[1],
                both=response[2],
            )
        )
    return checks


def response_matrix(e, rng, work, options, j, *, width=6, count=32):
    """Test distinct time/spacing choices against the same sampled defenses.

    The matrix is calculated after seeing the future. It measures coverage,
    never asserts an online reaction to an unrevealed input.
    """
    if not options:
        return
    choices = options[:width]
    k = 1 - j
    span = max(len(opt.rows) for opt in choices) + 4
    count = work.fit(count * (len(choices) + 1), span) // (len(choices) + 1)
    if count < 12:
        return
    # First sample entire responses. Replay those exact controller
    # sequences when crossing with each attack, with no pilot steering.
    scripts = pr.propose(rng, count)
    scripts.objective[:, k] = rng.choice([pr.RECOVER, pr.WALL, pr.CHASE, pr.HOMING, pr.GENERIC], count)
    scripts.style[:, j] = -2
    pads = blank(count, span)
    pads[:, : len(choices[0].rows), j] = choices[0].rows[:, j]
    e.run(pads, scripts=scripts)
    for i, route in enumerate(choices):
        pads[i, : len(route.rows), k] = route.rows[:, k]
    cross = np.tile(pads, (len(choices), 1, 1)).view(np.recarray)
    cross[:, :, j] = 0
    for i, route in enumerate(choices):
        cross[i * count : (i + 1) * count, : len(route.rows), j] = route.rows[:, j]
    t, c = e.run(cross, stop=1)
    z = ev.measure(e.last, t, c, threads=e.threads)
    damage = z.dmg[:, k].reshape(-1, count)
    counter = z.dmg[:, j].reshape(-1, count)
    clean = (z.miss.sum(1) == 0).reshape(-1, count)
    for i, route in enumerate(choices):
        held = clean[i]
        meets = damage[i] >= 0.83 * route.proof["damage"]
        answers = (damage[:, i] < 1) & clean[:, i]
        # Full vector of coverage and the chosen response's payoff against
        # each other attack. A single tested release counts only once.
        route.proof["comparison"] = dict(
            attacks=len(choices),
            tested=count,
            clean=int(held.sum()),
            covered=int((held & meets).sum()),
            reversed=int((held & (counter[i] > 0)).sum()),
            escaped=int((held & (damage[i] == 0)).sum()),
            beats=int(answers.sum()),
            column=[round(float(v), 2) for v in damage[:, i]],
            own_inputs_from=int(e.now.frame) + 1,
            attacks_committed=[o.proof["commit"] for o in choices],
            alternate_defenses=[
                int(e.now.frame) + 1 + int(first[0]) if len(first) else None
                for first in (np.flatnonzero(pads[u, :, k] != pads[i, :, k]) for u in range(count))
            ],
            coverage=[int(k) for k in np.flatnonzero(held & meets)],
            prevented=[int(k) for k in np.flatnonzero(answers)],
        )
        route.value += 2.8 * (held & meets).sum() / max(1, held.sum()) + 1.5 * answers.any()
    work.note("answers", attacks=len(choices), defenses=count)


def chase(e, rng, work, *, n=1672, length=64, require=True, challenge_count=32):
    options = []
    for j in (0, 1):
        k = 1 - j
        p = e.last.p[0]
        lag = int(p[k].hitlag)
        if lag < 2 or not p[k].hitstun or p[j].hitstun:
            continue
        age = roster.attributes(int(p[j].char_id))[-2]
        early = lag + 1
        late = min(length - age, early + max(17, int(p[k].hitstun) + 6))
        if early >= late:
            continue
        size = work.fit(n, length + 10)
        if size < 48:
            continue
        data = blank(size, length)
        scripts = pr.propose(rng, size)
        clock(e, rng, scripts, data, j, early, late)
        t, c = e.run(data, stop=1, scripts=scripts)
        z = ev.measure(e.last, t, c, threads=e.threads)
        travel = abs(t.p.pos_x[:, -1, j] - t.p.pos_x[:, lag - 2, j])
        move = t.h.action[:, -1, k]
        valid = (
            (z.dmg[:, k] >= 13)
            & (c >= 12)
            & (c <= 62)
            & (travel >= 6)
            & (t.h.kind[:, -1, k] == 1)
            & (z.dmg[:, j] == 0)
            & (z.death_at.sum(1) == 0)
            & (z.miss.sum(1) == 0)
            & (z.clumsy.max(1) < 12)
            & (z.whiff.sum(1) <= 1)
        )
        # A selected release must have some purpose. In particular, prefer
        # making the pursuer cover outward SDI over moving into the attack.
        shift = t.p.pos_x[:, lag - 2, k] - p[k].pos_x
        away = shift * np.sign(p[k].pos_x - p[j].pos_x)
        score = (
            0.78 * z.dmg[:, k]
            + 0.21 * np.minimum(26, travel)
            + 0.14 * away
            - 0.094 * c
            - 1.75 * z.whiff.sum(1)
        )
        score += 1.55 * (z.tech_at[:, k] > 0)
        limit = min(48, work.fit(48 * 3, length) // 3)
        ids = (
            np.fromiter(
                duels.diverse(valid, score, [move, c, travel // 3, z.box[:, k]], limit), dtype=int
            )
            if limit
            else []
        )
        if not len(ids):
            work.note("pursuit", attacker=j, hits=0)
            continue
        # Find the last motion entry associated with the actual hit. Keep
        # attack inputs from that point in the no-run counterfactual.
        pos = np.arange(length)[None, :]
        same = (t.p.action_id[ids, :, j] == move[ids, None]) & (pos < c[ids, None])
        first = np.where(same, pos, length).min(1)
        first = np.where(first == length, c[ids] - 4, first)
        commit = np.maximum(lag - 1, first - 1)
        checks = challenge(e, data[ids], j, lag, travel[ids], commit, work)
        for i, facts in zip(ids, checks):
            neutral = facts["neutral"]
            if (
                neutral["damage"] < 13
                or neutral["move"] != move[i]
                or abs(neutral["frame"] - int(t.frame[i, -1])) > 5
            ):
                continue
            amount = float(z.dmg[i, k])
            necessary = facts["stationary"]["damage"] < 0.85 * amount
            if require and not necessary:
                continue
            facts.update(
                necessary=bool(necessary),
                damage=round(amount, 2),
                move=int(move[i]),
                hit=int(t.frame[i, -1]),
                box=int(z.box[i, k]),
                escape=round(float(away[i]), 2),
            )
            value = score[i] + 0.3 * neutral["damage"] + 2.4 * necessary + 0.9 * (amount >= 18)
            options.append(Route(duels.clamp(data[i, : c[i]].copy()), float(value), "chase", facts))
        work.note("pursuit", attacker=j, hits=int(valid.sum()), tested=len(checks), earned=len(options))
    options.sort(key=lambda opt: -opt.value)
    if options and challenge_count:
        response_matrix(e, rng, work, options, options[0].proof["attacker"], count=challenge_count)
        # Keep verified alternatives first when the matrix was affordable.
        options.sort(key=lambda opt: ("comparison" not in opt.proof, -opt.value))
    return options


def ascent(e, rng, work, *, n=864, width=5, layers=4):
    """Resolve offstage commitments until there is a landing to attack.

    With both fighters low, trying a grounded swing immediately spends the
    budget before anyone has returned. Travel one collision at a time. A
    wall tech can interrupt a recovery well before either player reaches
    the surface, so sample the climb from that collision too.
    """
    root = e.checkpoint()
    live = [(0.0, blank(0))]
    ready = []
    edge = layout(e.now).edge
    try:
        for depth in range(layers):
            candidates = []
            for gain, prefix in live:
                e.rollback(root)
                if len(prefix):
                    e.advance(prefix)
                length = 100
                size = work.fit(n, length)
                if e.now.done or size < 64:
                    continue
                data = blank(size, length)
                s = pr.propose(rng, size)
                pr.scramble(e, rng, s[: size // 2], force=True)
                tail = s[size // 2 :]
                tail.objective = rng.choice(
                    [pr.WALL, pr.WALL, pr.CHASE, pr.RECOVER, pr.SURF, pr.AGGRESSION, pr.GENERIC],
                    tail.shape,
                )
                tail.attack = rng.choice([0, 1, 2, 3, 3, 3, 4, 7, 11, 11], tail.shape)
                tail.delay = rng.choice([0, 0, 1, 2, 3, 5, 7, 10, 17], tail.shape)
                t, m = e.run(data, stop=1, scripts=s)
                z = ev.measure(e.last, t, m, threads=e.threads)
                p = t.p[:, -1]
                flags = z["flags"]
                tech = (flags & (ev.WALL | ev.CEIL | ev.METEOR | ev.LEDGE)) != 0
                contact = (z.dmg > 0) | ((flags & ev.GRAB) != 0)
                dx = np.abs(p.pos_x[:, 0] - p.pos_x[:, 1])
                x = np.abs(p.pos_x)
                y = p.pos_y
                high = y.min(1)
                surface = (high >= -12) & (x.max(1) < edge + 38)
                valid = (
                    (z.miss.sum(1) == 0)
                    & (z.death_at.sum(1) == 0)
                    & (z.clumsy.max(1) < 12)
                    & ((flags & (ev.SHIELD | ev.BREAK)) == 0).all(1)
                    & (dx <= 75)
                    & (contact.any(1) | (surface & tech.any(1)))
                )
                merit = (
                    0.33 * gain
                    + 0.17 * np.minimum(high, 12)
                    - 0.17 * np.maximum(0, x.max(1) - edge - 8)
                    + 0.11 * z.dmg.sum(1)
                    + 3.5 * tech.any(1)
                    + 3.0 * (tech & contact[:, ::-1]).any(1)
                    - 0.09 * abs(dx - 15)
                    - 0.043 * m
                    - 1.7 * z.whiff.sum(1)
                    - 0.13 * np.maximum(0, m - 68)
                    + 0.45 * p.jumps_left.sum(1)
                )
                # Keep distinct direction and speed after a launch, even
                # when the contact itself is forced on every line.
                lag = np.maximum(0, m - 2)
                keys = [
                    z.move[:, 0],
                    z.move[:, 1],
                    high // 6,
                    p.pos_x[:, 0] // 4,
                    t.p.pos_x[np.arange(size), lag, 1] // 4,
                    m // 3,
                    p.speed_x_attack[:, 1] // 0.5,
                ]
                for i in duels.diverse(valid, merit, keys, width + 1):
                    item = (float(merit[i]), duels.join(prefix, duels.clamp(data[i, : m[i]].copy())))
                    if len(item[1]) >= 295:
                        continue
                    if surface[i]:
                        ready.append(item)
                    else:
                        candidates.append(item)
            live = sorted(candidates, key=lambda q: -q[0])[:width]
            work.note("ascent", depth=depth, live=len(live), above=len(ready))
            if not live or len(ready) >= width:
                break
        return [rows for _, rows in sorted(ready, key=lambda q: -q[0])[:width]]
    finally:
        e.rollback(root)


def search(e, rng, work):
    """Spend the fixed budget on a mixture of weak hits and follow-ups."""
    root = e.checkpoint()
    try:
        if max(e.last.p.hitlag[0]) >= 2:
            for opt in chase(e, rng, work)[:5]:
                yield opt.rows
        if e.last.p.pos_y.max() < -13:
            approaches = ascent(e, rng, work)
        else:
            approaches = [blank(0)] * 3
        for prefix in approaches:
            e.rollback(root)
            if not work.fit(1, 180000):
                break
            if len(prefix):
                e.advance(prefix)
                for opt in chase(e, rng, work, n=960)[:3]:
                    yield duels.join(prefix, opt.rows)
            here = e.checkpoint()
            leads = lead_options(e, rng, work, n=min(3072, work.fit(3072, 450)), width=16)
            for first in leads:
                e.rollback(here)
                e.advance(first)
                if e.now.done or not work.fit(1, 48000):
                    continue
                results = chase(e, rng, work, n=1488)
                for result in results[:3]:
                    yield duels.join(prefix, first, result.rows)
    finally:
        e.rollback(root)
