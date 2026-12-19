"""Extend a real incoming attack into armor, an escape or a moving string."""

import numpy as np
import duels
import events
import proposals as pr
from arena import blank
from contests import Route


def armor(e, rng, pads, t, m, limit=110):
    """Replace the last actionable approach before impact with a double jump.
    Keep Ganon fixed. Confirm the same hit would stun Yoshi on the old path.
    """
    y = e.match.chars.index(14)
    g = 1 - y
    ix = np.flatnonzero(
        (t.h.kind[:, -1, y] == 1) & (t.h.kind[:, -1, g] == 0) & (t.p.hitstun[:, -1, y] > 0) & (m >= 3)
    )
    if not len(ix):
        return []
    if len(ix) > limit:
        ix = rng.choice(ix, limit, replace=False)
    parent = np.repeat(ix, 6)
    n = len(parent)
    impact = m[parent] - 1
    row = np.arange(n)
    jump = np.maximum(0, impact - rng.choice([0, 0, 1, 2, 3, 4, 5, 7], n))
    before = np.maximum(0, jump - 1)
    p = t.p[parent, before, y]
    land = ((p.on_ground > 0) | (p.jumps_left == 0)) & (jump >= 6)
    start = jump - np.where(land, 6, 0)
    data = pads[parent].copy().view(np.recarray)
    q = data[:, :, y]
    tick = np.arange(data.shape[1])[None]
    q[tick >= start[:, None]] = blank(1)[0, 0]
    direction = np.sign(t.p.pos_x[parent, before, g] - p.pos_x)
    x = rng.choice([-80, -38, 0, 0, 47, 80, 80, 80], n) * direction
    q.main_x[:] = np.where(tick >= start[:, None], x[:, None], q.main_x)
    q.buttons[row[land], start[land]] = 1024
    q.buttons[row, jump] = 2048
    result, length = e.run(data, stop=1)
    z = events.measure(e.last, result, length, threads=e.threads)
    last = result.p[:, -1, y]
    valid = (
        (result.h.kind[:, -1, y] == 1)
        & (result.h.kind[:, -1, g] == 0)
        & (result.h.action[:, -1, y] == t.h.action[parent, -1, y])
        & (np.abs(m[parent] - length) <= 3)
        & (last.hitstun == 0)
        & np.isin(last.action_id, [27, 28])
        & (z.miss == 0).all(1)
        & (z.clumsy.sum(1) == 0)
        & (z.whiff.sum(1) == 0)
    )
    if not valid.any():
        return []
    score = -0.12 * length + 0.08 * z.stride.sum(1) - z.idle.sum(1) + 0.12 * z.dmg[:, y]
    keys = [last.pos_x // 5, last.pos_y // 4, result.h.action[:, -1, y], last.action_frame]
    picks = []
    for i in duels.diverse(valid, score, keys, 12):
        idx = parent[i]
        obs = dict(
            armor=int(result.frame[i, -1]),
            jump=int(e.now.frame + 1 + jump[i]),
            incoming=int(result.h.action[i, -1, y]),
            previous_stun=int(t.p.hitstun[idx, -1, y]),
            damage=round(float(z.dmg[i, y]), 2),
        )
        picks.append(Route(duels.clamp(data[i, : length[i]].copy()), float(score[i]), "armor", obs))
    return picks


def starters(e, rng, n, *, horizon=66):
    y = e.match.chars.index(14)
    s = pr.propose(rng, n)
    pr.closing(e, rng, s)
    d = blank(n, horizon)
    pr.aim_for_floor(e, rng, d, s, fraction=0.38)
    s.attack[:, y] = 4
    s.style[:, y] = rng.choice([pr.FULL, pr.HOP, pr.DIVE, pr.JUMP_AGAIN, pr.DROP], n)
    s.delay[:, y] = rng.choice([0, 0, 0, 1, 2, 3, 5, 7], n)
    ix = (s.objective[:, y] != pr.FIXED_SDI) & (rng.random(n) < 0.55)
    s.objective[ix, y] = pr.PURSUE
    t, m = e.run(d, stop=1, scripts=s)
    return d, t, m, events.measure(e.last, t, m, threads=e.threads)


def carry(e, rng, count, horizon=54):
    """Search the whole flight, including the space between multi-hits.
    Track the last hit of this aerial only. A second drill cannot extend it.
    """
    y = e.match.chars.index(14)
    g = 1 - y
    root = e.last.p[0]
    s = pr.propose(rng, count)
    d = blank(count, horizon)
    s.objective[:, g] = rng.choice([pr.CHASE, pr.WALL, pr.GENERIC, pr.PURSUE], count)
    k = np.arange(horizon)[None]
    # Full speed carry and a late change of direction allow the drill to
    # travel. Vary Ganon's SDI direction separately from the chase stick.
    direction = int(np.sign(root[g].pos_x - root[y].pos_x)) or 1
    velocity = int(np.sign(root[y].speed_air_x_self)) or direction
    ix = np.arange(3 * count // 4)
    s.style[ix, y] = -2
    move = rng.choice([direction, velocity, 1, -1], len(ix))
    a = move * rng.choice([0, 36, 58, 80, 80, 80], len(ix))
    b = rng.choice([-80, -48, 0, 54, 80], len(ix))
    turn = rng.integers(1, horizon + 12, len(ix))
    d.main_x[ix, :, y] = np.where(k < turn[:, None], a[:, None], b[:, None])
    d.l[ix, ::4, y] = 75
    shift = ix[: len(ix) // 2]
    away = move[shift] * rng.choice([1, 1, 1, 1, -1], len(shift))
    s.style[shift, g] = -2
    pulse = rng.integers(2, 9, len(shift))
    release = rng.integers(0, 7, len(shift))
    drift = away * rng.choice([40, 52, 63, 80], len(shift))
    d.main_x[shift, :, g] = np.where((k - release[:, None]) % pulse[:, None] == 0, drift[:, None], 0)
    d.main_y[shift, :, g] = np.where(
        (k - release[:, None]) % pulse[:, None] == 0,
        rng.choice([-1, 0, 1], len(shift))[:, None]
        * np.sqrt(6400 - drift * drift).astype(int)[:, None],
        0,
    )
    d.buttons[shift, ::13, g] = 32
    d.r[shift, ::13, g] = 140
    t, m = e.run(d, scripts=s)
    p = t.p[:, :, y]
    active = np.logical_and.accumulate(p.action_id == 69, axis=1)
    h = (t.h.kind[:, :, g] == 1) & (t.h.action[:, :, g] == 69) & active
    links = h.sum(1)
    last = np.max(h * (k + 1), axis=1).astype(np.int32)
    r = np.arange(count)
    index = r, np.maximum(0, last - 1)
    clean = duels.clean(e, t, np.maximum(1, last))
    vx = t.p.pos_x[index][:, g] - root[g].pos_x
    vy = p.pos_x[index] - root[y].pos_x
    valid = (links >= 3) & clean
    score = links * 1.15 + 0.28 * np.minimum(abs(vx), 16) + 0.25 * np.minimum(abs(vy), 16)
    score += 1.4 * ((vx * vy) > 0)
    keys = [links, vx // 3, vy // 3, p.pos_y[index] // 4]
    options = []
    for i in duels.diverse(valid, score, keys, 4):
        meta = dict(
            hits=[int(e.now.frame), *t.frame[i, h[i]].astype(int).tolist()],
            travel=np.round([float(vy[i]), float(vx[i])], 2).tolist(),
        )
        options.append(Route(duels.clamp(d[i, : last[i]].copy()), float(score[i]), "drill", meta))
    return options


def cash_out(e, rng, route, n=256, limit=43):
    """Find the next different contact from either side after the last hit."""
    start = e.checkpoint()
    try:
        e.advance(route.rows)
        if e.now.done:
            return []
        d, t, m, _ = pr.play(e, rng, n, limit, chase=True)
        z = events.measure(e.last, t, m, threads=e.threads)
        attack = t.h.action[:, -1]
        y = e.match.chars.index(14)
        g = 1 - y
        ok = (
            (z.miss == 0).all(1)
            & (z.death_at == 0).all(1)
            & (z.clumsy.sum(1) == 0)
            & (z.dmg.sum(1) > 0)
            & (attack[:, g] != 69)
            & (z.whiff.sum(1) == 0)
        )
        tech = (z["flags"] & (events.NIL | events.EC | events.SLIDE | events.WALL)) != 0
        value = 0.15 * z.dmg.sum(1) + 2.4 * tech.any(1) + 0.1 * z.stride.sum(1) - 0.16 * m
        keys = [z.move[:, 0], z.move[:, 1], m // 6]
        out = []
        for i in duels.diverse(ok, value, keys, 2):
            meta = dict(route.proof, follow=int(t.frame[i, -1]), reply=attack[i].astype(int).tolist())
            out.append(
                Route(
                    duels.join(route.rows, duels.clamp(d[i, : m[i]].copy())),
                    route.value + float(value[i]),
                    route.reason,
                    meta,
                )
            )
        return out
    finally:
        e.rollback(start)


def drill(e, rng, *, n=768, cap=500_000, width=4, log=None):
    root = e.checkpoint()
    y = e.match.chars.index(14)
    g = 1 - y
    budget = duels.Budget(e, cap)
    n = budget.fit(n, 66)
    if n < 1:
        return []
    d, t, m, z = starters(e, rng, n)
    p = t.p[:, -1]
    good = (
        (t.h.kind[:, -1, g] == 1)
        & (t.h.action[:, -1, g] == 69)
        & (t.h.kind[:, -1, y] == 0)
        & (z.miss == 0).all(1)
        & (z.clumsy.sum(1) == 0)
        & (z.whiff.sum(1) == 0)
    )
    rating = (
        0.12 * z.stride.sum(1)
        + 0.24 * np.minimum(p.pos_y[:, y], 27)
        - 0.16 * m
        + 2 * p.speed_y_self[:, y]
        - 0.23 * p.action_frame[:, y]
    )
    key = [p.pos_x[:, y] // 6, p.pos_y[:, y] // 5, p.action_frame[:, y]]
    unfinished = []
    out = []
    try:
        budget.note("incoming", hits=int(good.sum()))
        for i in duels.diverse(good, rating, key, width):
            e.rollback(root)
            intro = duels.clamp(d[i, : m[i]].copy())
            e.advance(intro)
            attempts = budget.fit(max(192, n // 2), 54)
            if not attempts:
                break
            for opt in carry(e, rng, attempts):
                opt.rows = duels.join(intro, opt.rows)
                opt.value += float(rating[i])
                unfinished.append(opt)
        budget.note("flurry", held=len(unfinished))
        e.rollback(root)
        for opt in sorted(unfinished, key=lambda r: -r.value)[: width + 1]:
            count = budget.fit(256, 43)
            if not count:
                break
            out += cash_out(e, rng, opt, n=count)
        budget.note("exit", through=len(out))
        if log is not None:
            log.extend(budget.log)
        return sorted(out, key=lambda opt: -opt.value)
    finally:
        e.rollback(root)
