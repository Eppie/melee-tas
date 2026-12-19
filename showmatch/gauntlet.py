"""Make the defender who just lost an edgeguard get back first and cover
the other player's recovery. A useful windup must beat a sample of routes
that reach the ledge without it. The survivor has to hit back.
"""

import numpy as np
from arena import blank
from contests import Route
import duels, proposals as pr


def lead(e, rng, work, n=2048, width=6):
    """Sample attacking off a slide, walk or ordinary aerial drift."""
    y = e.match.chars.index(14)
    g = 1 - y
    p = e.last.p[0]
    edge = duels.edge(e)
    side = 1 if p.pos_x.sum() > 0 else -1
    horizon = 44
    n = work.fit(n, horizon)
    if n < 24:
        return []
    d = blank(n, horizon)
    f = np.arange(horizon)
    i = np.arange(n)
    q = d[:, :, y]
    q.main_x[:] = rng.integers(20, 81, (n, 1)) * side
    hop = rng.integers(0, 9, n)
    if p[y].on_ground and p[y].action_id != 24:
        q.buttons[i, hop] = 1024
    else:
        hop[:] = 0
    when = hop + rng.choice([1, 2, 3, 3, 3, 4, 4, 5, 6], n)
    air = i[rng.random(n) < 0.82]
    q.buttons[air, when[air]] = 32
    q.r[air, when[air]] = 140
    ang = rng.integers(19, 79, n)
    q.main_x[i, when] = ang * side
    q.main_y[i, when] = -np.rint(np.sqrt(6390.0 - ang**2))
    at = when + rng.integers(1, 10, n)
    q.main_x[:] = np.where(k := f > when[:, None], side * 80, q.main_x)
    q.main_x[:] = np.where(k & (f <= when[:, None] + 2), 0, q.main_x)
    q.main_x[i, at] = 0
    q.buttons[i, at] = 256
    ff = (f == (at - rng.integers(1, 6, n))[:, None]) & (f > when[:, None])
    ff[: n // 2] = False
    q.main_y[ff] = -80
    q.main_x[ff] = 0
    d.main_x[:, :, g] = rng.choice([-80, -40, 0, 0, 60, 80, 80, 80], (n, 1)) * side
    changes = f >= rng.integers(4, 11, (n, 1))
    d.main_x[:, :, g][changes] = -80 * side
    s = pr.propose(rng, n)
    s.style[: 3 * n // 4] = -2
    o, m = e.run(duels.clamp(d), stop=1, scripts=s)
    a = o.p[:, -1, y]
    b = o.p[:, -1, g]
    valid = (
        (o.h.kind[:, -1, g] == 1)
        & (o.h.kind[:, -1, y] == 0)
        & (a.jumps_left > 0)
        & (a.on_ground == 0)
        & (a.speed_y_self > -1.7)
        & (abs(b.pos_x) > edge - 1)
        & (a.pos_y < 6)
        & duels.clean(e, o, m)
    )
    score = (
        -abs(b.pos_x * side - edge - 4) - 0.4 * abs(b.pos_y + 14) - 0.6 * abs(a.pos_y + 1) - 0.12 * m
    )
    work.note("challenge", choices=int(valid.sum()))
    return [
        duels.clamp(d[i, : m[i]].copy())
        for i in duels.diverse(
            valid, score, [a.pos_x * 2, b.pos_y, b.pos_x * 2, b.speed_y_attack], width
        )
    ]


def turn(e, rng, work, n=2304, width=5):
    """Deflect toward the wall, tech, and get back to floor level.
    Retain distinct jump phases and distances to the lip.
    """
    y = e.match.chars.index(14)
    g = 1 - y
    p = e.last.p[0]
    side = 1 if p.pos_x.sum() > 0 else -1
    edge = duels.edge(e)
    length = 78
    n = work.fit(n, length)
    if n < 32:
        return []
    lag = int(p[g].hitlag)
    k = np.arange(length)
    i = np.arange(n)
    d = blank(n, length)
    hold = rng.integers(0, lag + 27, n)
    d.main_x[:, :, y] = np.where(k < hold[:, None], 80, -80) * side
    b = d[:, :, g]
    trigger = rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, lag + 1], n)
    b.buttons[i, trigger] = 1056
    b.r[i, trigger] = 140
    b.main_x[:] = -80 * side
    start = lag + rng.integers(3, 24, n)
    cross = start + rng.integers(4, 23, n)
    slow = rng.integers(-57, 61, n)
    b.main_x[:] = np.where(k < cross[:, None], -80, slow[:, None]) * side
    if lag > 2:
        b.main_x[:, : lag - 2] = rng.choice([-80, -80, 0, 0, 80], (n, 1)) * side
        b.main_x[i, trigger] = rng.integers(-80, -33, n) * side
        b.main_y[i, trigger] = rng.integers(0, 78, n)
        b.main_x[:, lag - 2] = rng.integers(-80, 81, n)
        b.main_y[:, lag - 2] = rng.integers(-80, 81, n)
    b.buttons[i, start] = 1024
    t, m = e.run(duels.clamp(d), stop=1)
    a = t.p[:, :, y]
    b = t.p[:, :, g]
    wall = b.action_id == 203
    ready = (
        np.isin(b.action_id, [27, 28, 29, 42])
        & (b.speed_y_self < 0)
        & (b.pos_y < 12)
        & (b.pos_y > -1)
        & (abs(side * b.pos_x - edge) < 8)
        & (a.pos_y < -28)
        & (a.pos_y > -84)
        & (a.jumps_left > 0)
        & (abs(a.pos_x) > edge)
        & (k < m[:, None] - 1)
        & np.maximum.accumulate(wall, 1)
    )
    at = np.where(ready, k, -1).max(1)
    idx = i, np.maximum(at, 0)
    valid = (at >= 0) & duels.clean(e, t, (np.maximum(at, 0) + 1).astype(np.int32))
    grade = (
        -1.5 * abs(side * b.pos_x[idx] - edge + 1)
        - 0.13 * abs(a.pos_y[idx] + 55)
        - 0.15 * abs(side * a.pos_x[idx] - edge - 27)
        - 0.25 * abs(b.pos_y[idx])
    )
    work.note("wall_return", tech=int(wall.any(1).sum()), positions=int(valid.sum()))
    return [
        d[i, : at[i] + 1].copy()
        for i in duels.diverse(
            valid,
            grade,
            [a.pos_x[idx] // 4, a.pos_y[idx] // 6, b.pos_x[idx] * 2, b.action_id[idx]],
            width,
        )
    ]


def cover(e, rng, work, n=3072, limit=6):
    """Challenge jumping and air dodging around an edge-covering up tilt.
    Both paths start from a live state. Demand a reachable ledge against
    a neutral control, and check the challenge on precisely those pads.
    """
    y = e.match.chars.index(14)
    g = 1 - y
    p = e.last.p[0]
    side = 1 if p.pos_x.sum() > 0 else -1
    length = 133
    n = work.fit(n, 2 * length)
    if n < 16:
        return []
    d = blank(n, length)
    k = np.arange(length)
    i = np.arange(n)
    a = d[:, :, y]
    # Start jumping when the recovery is legal. Vary the drift away
    # and back, then attempt an angled dodge during ascent or descent.
    jump = rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 6, 8, 11, 16], n)
    pulse = (k >= jump[:, None]) & (k <= jump[:, None] + 20) & ((k - jump[:, None]) % 2 == 0)
    a.buttons[:] = np.where(pulse, 1024, 0)
    drift = rng.integers(-40, 81, n)
    cross = jump + rng.integers(6, 48, n)
    a.main_x[:] = np.where((k < jump[:, None] + 1) | (k >= cross[:, None]), -80, drift[:, None]) * side
    dodge = jump + rng.integers(38, 69, n)
    angle = rng.uniform(-0.36, 0.65, n)
    angle[::2] = rng.uniform(-0.13, 0.16, len(angle[::2]))
    a.buttons[i, dodge] = 32
    a.r[i, dodge] = 140
    a.main_x[i, dodge] = -np.rint(79.6 * np.sin(angle)) * side
    a.main_y[i, dodge] = np.rint(79.6 * np.cos(angle))
    # Yoshi's drift can take him below the ledge with no dodge as well.
    a.buttons[i[::5], dodge[::5]] = 0
    a.r[i[::5], dodge[::5]] = 0
    blank_run, _ = e.run(duels.clamp(d))
    reachable = (blank_run.p.action_id[:, :, y] == 252).any(1)
    if not reachable.any():
        work.note("uncontested", took=0)
        return []
    ids = np.flatnonzero(reachable)
    core = d[ids].copy()
    # Replay groups against the very same edgeguard.
    starts = rng.integers(0, 18, 4)
    chosen = np.arange(len(ids)) % len(starts)
    b = core[:, :, g]
    b.main_x[:] = np.where(k < starts[chosen, None] - 2, side * 23, 0)
    b.main_y[:] = np.where(k >= starts[chosen, None] - 2, 39, 0)
    b.buttons[:] = np.where(
        (k >= starts[chosen, None])
        & (k < starts[chosen, None] + 28)
        & ((k - starts[chosen, None]) % 2 == 0),
        256,
        0,
    )
    t, m = e.run(core, stop=1)
    moves = t.p.action_id
    ledge = moves[:, :, y] == 252
    when = ledge.argmax(1)
    wall = moves[:, :, g] == 56
    swung = wall.any(1)
    risk = (t.h.kind[:, -1, y] == 1) & (t.h.action[:, -1, y] == 56)
    counts = np.bincount(chosen, minlength=4)
    spoils = np.bincount(chosen[risk], minlength=4)
    valid = (
        swung
        & ledge.any(1)
        & (when < m - 1)
        & (spoils[chosen] >= 1)
        & (when > wall.argmax(1) + 24)
        & duels.clean(e, t, (when + 1).astype(np.int32))
    )
    work.note(
        "covered",
        unopposed=len(ids),
        windup=int(swung.sum()),
        beaten=int(risk.sum()),
        took=int(ledge.any(1).sum()),
        valid=int(valid.sum()),
    )
    rate = spoils[chosen] / counts[chosen]
    score = 10 * rate - 0.05 * when + 2 * (wall[np.arange(len(ids)), when])
    results = []
    for u in duels.diverse(valid, score, [chosen, when // 3, drift[ids] // 14], limit):
        total = int(counts[chosen[u]])
        blocked = int(spoils[chosen[u]])
        if total < 6 or blocked / total < 0.12:
            continue
        info = dict(
            viable=total,
            beaten=blocked,
            ledge=int(t.frame[u, when[u]]),
            attack=int(t.frame[u, wall[u].argmax()]),
        )
        results.append(Route(core[u, : when[u] + 1].copy(), float(score[u]), "escape", info))
    return results


def punish(e, rng, work, n=768, length=55):
    y = e.match.chars.index(14)
    g = 1 - y
    n = work.fit(n, length)
    if n < 32:
        return []
    data = blank(n, length)
    s = pr.propose(rng, n)
    s.style[: 3 * n // 4, y] = -2
    s.objective[n * 3 // 4 :, y] = pr.CUT_OFF
    s.style[:, g] = rng.choice([pr.PIVOT, pr.STAND, pr.FULL, pr.CROSS, pr.WAVE], n)
    row = np.arange(n)
    side = 1 if e.now.p[y].pos_x > 0 else -1
    a = data[:, :, y]
    k = np.arange(length)
    drop = rng.integers(6, 14, n)
    a.main_y[row, drop] = -80
    a.buttons[row, drop + 1] = 1024
    a.main_x[:] = (
        np.where(
            k < drop[:, None] + 1, 0, np.where(k < drop[:, None] + rng.integers(1, 12, (n, 1)), 80, -80)
        )
        * side
    )
    attack = drop + rng.integers(6, 20, n)
    a.c_y[row, attack] = 80
    t, m = e.run(data, scripts=s, stop=1)
    ok = duels.clean(e, t, m) & (t.h.kind[:, -1, g] == 1) & (t.h.kind[:, -1, y] == 0)
    return [
        duels.clamp(data[i, : m[i]].copy()) for i in duels.diverse(ok, -m, [m, t.h.action[:, -1, g]], 2)
    ]


def search(e, rng, work, n=1600, width=6):
    if set(e.match.chars) != {14, 25}:
        return []
    y = e.match.chars.index(14)
    g = 1 - y
    initial = e.last.p[0]
    root = e.checkpoint()
    out = []
    try:
        if initial[y].pos_y < -28:
            launch = [blank(0)]
        elif initial[g].hitlag and initial[g].hitstun:
            launch = [blank(0)]
        else:
            launch = lead(e, rng, work, n * 2, width)
        for strike in launch:
            e.rollback(root)
            if len(strike):
                e.advance(strike)
            if e.now.p[y].pos_y < -28 and e.now.p[g].pos_y > -3:
                poses = [blank(0)]
            else:
                poses = turn(e, rng, work, n=n, width=width)
            start = e.checkpoint()
            for pose in poses:
                e.rollback(start)
                if len(pose):
                    e.advance(pose)
                routes = cover(e, rng, work, n=n)
                covered = e.checkpoint()
                for route in routes:
                    e.rollback(covered)
                    e.advance(route.rows)
                    for reply in punish(e, rng, work, n=max(228, n // 3)):
                        out.append(
                            Route(
                                duels.join(strike, pose, route.rows, reply),
                                route.value,
                                "escape",
                                dict(route.proof, hit=int(e.now.frame) + len(reply)),
                            )
                        )
                if len(out) >= 4 or work.used >= work.cap:
                    return out
    finally:
        e.rollback(root)
    return out
