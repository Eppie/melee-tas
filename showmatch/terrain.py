"""Search moving floors and recoveries on Stadium and Yoshi's Story.

Only a measured payoff survives. The collision lines provide targets and
identify the surface at risk. The simulator alone decides whether a player
crossed one of them, teched, fired through it or lost a stock.
"""

import numpy as np

from arena import blank
from contests import Route
from geometry import RANDALL_HALF_WIDTH
import capsules
import duels
import events as ev
import proposals as pr


def live(e):
    s = e.now
    return (
        e.match.stage == "POKEMON_STADIUM"
        and int(s.stadium_type) not in (0, 5)
        and int(s.stadium_phase) in (0, 4, 5, 6)
    )


def interior(e):
    if e.match.stage == "YOSHIS_STORY":
        return near_cloud(e.now)
    if not live(e):
        return []
    return [
        j
        for j, p in enumerate(e.last.p[0])
        if p.hitstun and p.hitlag > 1 and abs(p.pos_x) < 76 and -25 < p.pos_y < 50
    ]


def floor(e):
    geom = capsules.surfaces(e)
    low = (geom[:, 5] < 14) & (geom[:, 7] < 14) & (geom[:, 0] == 0)
    solid = (geom[:, 2].astype(int) & 256) == 0
    return geom[low & solid & (abs(geom[:, 4] - geom[:, 6]) > 0.5)]


def height(lines, x):
    y = np.full_like(x, -np.inf, dtype=np.float64)
    for line in lines:
        x1, y1, x2, y2 = line[-4:]
        at = (np.minimum(x1, x2) <= x) & (x <= np.maximum(x1, x2))
        y[at] = np.maximum(y[at], y1 + (x[at] - x1) * ((y2 - y1) / (x2 - x1)))
    return y


def impulse(e, rng, n, length, j):
    d = blank(n, length)
    p = d[:, :, j]
    a = e.last.p[0, j]
    lag = int(a.hitlag)
    tick = np.arange(length)[None, :]
    i = np.arange(n)
    # A single quadrant-crossing input can move the collision point
    # past the end of a sloped floor. Also try repeated and opposed taps.
    direction = rng.uniform(-np.pi, 0, n)
    first = rng.integers(0, max(1, lag - 1), n)
    p.main_x[:, 0] = rng.choice([-80, 0, 0, 0, 80], n)
    p.main_x[i, first] = np.rint(80 * np.cos(direction))
    p.main_y[i, first] = np.rint(80 * np.sin(direction))
    mult = rng.random(n) < 0.46
    repeats = (tick % 2 == 0) & mult[:, None] & (tick < lag - 1)
    p.main_x[:] = np.where(repeats, np.rint(80 * np.cos(direction))[:, None], p.main_x)
    p.main_y[:] = np.where(repeats, np.rint(80 * np.sin(direction))[:, None], p.main_y)
    aim = rng.uniform(-np.pi, np.pi, n)
    p.main_x[mult, lag - 2] = np.rint(80 * np.cos(aim[mult]))
    p.main_y[mult, lag - 2] = np.rint(80 * np.sin(aim[mult]))
    p.c_y[:, lag - 2] = rng.choice([-80, -80, 0, 0, 80], n)
    p.main_x[:, lag - 1 :] = rng.choice([-80, -50, 0, 0, 50, 80], (n, 1))
    tap = i[rng.random(n) < 0.65]
    when = rng.integers(0, lag + 6, len(tap))
    p.buttons[tap, when] = 32
    p.r[tap, when] = 140
    p.buttons[tap, when + 1] = rng.choice([0, 1024], len(tap))
    return duels.clamp(d)


def cross(e, rng, j, work, n=1536, width=7, geometry=True):
    """Detect the first tech or launch below a solid interior floor.
    Return a legal prefix as soon as the recovery can be attempted.
    """
    p = e.last.p[0, j]
    if p.hitlag < 2:
        return []
    length = max(34, min(60, int(p.hitstun) + int(p.hitlag) + 2))
    n = work.fit(n, length)
    if n < 16:
        return []
    lines = floor(e) if geometry else None
    d = impulse(e, rng, n, length, j)
    s = pr.propose(rng, n)
    s.style[:, j] = -2
    s.style[:, 1 - j] = rng.choice([pr.RUN_IN, pr.PIVOT, pr.FULL, pr.HOP, pr.CROSS, pr.STAND], n)
    s.objective[:, 1 - j] = pr.CHASE
    t, m = e.run(d, stop=1, scripts=s)
    a = t.p[:, :, j]
    inside = (np.abs(a.pos_x) < 68) & (np.arange(length)[None, :] < m[:, None])
    line = inside & np.isin(a.action_id, [202, 203, 204])
    below = inside & (a.pos_y < -18)
    if geometry:
        below &= a.pos_y < height(lines, a.pos_x) - 13
    ix = below.any(1)
    deep = below.argmax(1)
    tech = line.any(1)
    tech_at = line.argmax(1)
    free = (a.hitstun == 0) & (a.hitlag == 0) & (np.arange(length)[None, :] >= deep[:, None])
    k = np.where(ix & free.any(1), free.argmax(1), np.where(tech, tech_at, deep))
    # Use the first frame the pilot can interrupt, including the
    # last frame of hitstun for jump or meteor-cancel attempts.
    k = np.where(ix & free.any(1), np.maximum(deep, k - 1), k)
    rows = np.arange(n)
    at = a[rows, k]
    valid = (ix | tech) & (at.action_id > 13) & (m > k + 1) & (at.stocks == p.stocks)
    z = ev.measure(e.last, t, np.minimum(m, k + 1).astype(np.int32), threads=e.threads)
    valid &= (z.miss.sum(1) == 0) & (z.death_at.sum(1) == 0) & (z.whiff.sum(1) == 0)
    # Keep different launch angles, tech states and points of return.
    score = 4.0 * tech + 9.0 * ix - 0.1 * k - 0.035 * np.abs(at.pos_x) + 0.05 * at.pos_y
    score += rng.random(n)
    fields = [
        at.action_id,
        at.pos_x // 6,
        at.pos_y // 8,
        at.speed_x_attack * 3,
        t.p.pos_x[rows, k, 1 - j] // 7,
    ]
    work.note("floor", buried=int(ix.sum()), wall=int(tech.sum()), valid=int(valid.sum()))
    picks = []
    for i in duels.diverse(valid, score, fields, width):
        step = int(deep[i] if ix[i] else tech_at[i])
        proof = dict(
            port=j,
            terrain=int(e.now.stadium_type),
            phase=int(e.now.stadium_phase),
            event=int(t.frame[i, step]),
            type="buried" if ix[i] else "wall",
            at=[round(float(q[i, step]), 3) for q in (a.pos_x, a.pos_y)],
        )
        picks.append(
            Route(duels.clamp(d[i, : int(k[i]) + 1].copy()), float(score[i]), "terrain", proof)
        )
    return picks


def on_cloud(trace, j):
    p = trace.p[..., j]
    return (
        (p.on_ground > 0)
        & (trace.cloud_y < -1)
        & (np.abs(p.pos_y - trace.cloud_y) < 0.15)
        & (np.abs(p.pos_x - trace.cloud_x) < RANDALL_HALF_WIDTH + 0.12)
    )


def cloud_control(e, route, work):
    """Try one changed stick sample. Hold the pursuit fixed through the counter."""
    j = route.proof["port"]
    n = route.proof["event"] - int(e.now.frame)
    count = work.fit(192, len(route.rows))
    if count < 1:
        return False
    edits = []
    pads = route.rows
    for i in range(n):
        for field in ("main_x", "main_y", "c_x", "c_y"):
            old = int(pads[field][i, j])
            if not old:
                continue
            for new in {old - 1, old + 1, 0, -old}:
                if abs(new) <= 80:
                    edits.append((abs(old - new), i, field, new))
    edits = sorted(edits)[: count - 1]
    test = np.repeat(pads[None], len(edits) + 1, axis=0)
    for k, (_, i, field, new) in enumerate(edits, start=1):
        test[field][k, i, j] = new
    valid = np.all(duels.clamp(test.copy()) == test, axis=(1, 2))
    if not valid[0]:
        return False
    t, m = e.run(test[valid])
    # Reject a changed input that still saves the landing, earns an
    # earlier response, or reaches the same opponent through a trade.
    cloud = on_cloud(t, j)
    counter = t.h.kind[:, :, 1 - j] > 0
    # Re-clamping the stored controls must preserve this exact landing and
    # attack. Discard a changed proposal before it reaches the main search.
    if not (
        cloud[0, n - 1]
        and counter[0, -1]
        and t.h.action[0, -1, 1 - j] == route.proof["move"]
        and t.h.source[0, -1, 1 - j] == j
        and t.frame[0, -1] == route.proof["hit"]
        and m[0] == len(pads)
    ):
        return False
    route.proof["tested"] = int(valid.sum()) - 1
    lost = np.flatnonzero(~cloud.any(1) & ~counter.any(1))
    if not len(lost):
        return True
    k = int(lost[0])
    _, i, field, new = edits[np.flatnonzero(valid)[k] - 1]
    taken = np.flatnonzero(t.h.kind[k, : m[k], j])
    route.proof["without"] = {
        "frame": int(e.now.frame) + 1 + i,
        "field": field,
        "from": int(pads[field][i, j]),
        "to": new,
        "hit_by_opponent": int(t.frame[k, taken[0]]) if len(taken) else None,
        "through": int(t.frame[k, -1]),
    }
    return True


def near_cloud(sample):
    """Look for a launch toward the cloud while an opponent can contest it."""
    if sample.cloud_y >= -1 or abs(sample.cloud_x) < 35:
        return []
    picks = []
    for j, a in enumerate(sample.p):
        if not (a.hitstun and 2 <= a.hitlag < 24):
            continue
        b = sample.p[1 - j]
        if (
            abs(a.pos_x - sample.cloud_x) > 45
            or abs(a.pos_x) < 26
            or not -9 < a.pos_y - sample.cloud_y < 65
            or abs(b.pos_x - a.pos_x) > 62
        ):
            continue
        picks.append(j)
    return picks


def cloud_starts(e, rng, j, work, n, width):
    """Reach Randall with real DI, jumps and techs. Read the moving surface at
    the landing tick, and give control back on the first frame of contact.
    """
    horizon = 56
    n = work.fit(n, horizon)
    if n < 32:
        return []
    d = impulse(e, rng, n, horizon, j)
    s = pr.propose(rng, n)
    pr.closing(e, rng, s)
    pr.scramble(e, rng, s[n // 2 :], force=True)
    s.style[:, j] = -2
    lag = int(e.now.p[j].hitlag)
    # Add drifts toward both ends of the cloud and a bank of late techs.
    pad = d[:, :, j]
    late = np.arange(n // 3)
    tap = rng.integers(lag, lag + 28, len(late))
    pad.buttons[late] = 0
    pad.r[late] = 0
    pad.buttons[late, tap] = 32
    pad.r[late, tap] = 140
    aim = np.sign(e.now.cloud_x - e.now.p[j].pos_x)
    pad.main_x[late, lag:] = rng.choice([0, 48, 80, 80, -80], (len(late), 1)) * aim
    # Retain ordinary rescue pilots as an independent comparison.
    s.style[2 * n // 3 :, j] = pr.HOP
    s.objective[2 * n // 3 :, j] = pr.RESCUE
    t, m = e.run(d, stop=1, scripts=s)
    p = t.p[:, :, j]
    landed = on_cloud(t, j) & (np.arange(horizon)[None, :] + 1 < m[:, None])
    k = landed.argmax(1)
    lengths = np.where(landed.any(1), k + 1, 1).astype(np.int32)
    z = ev.measure(e.last, t, lengths, threads=e.threads)
    r = np.arange(n)
    a, b = p[r, k], t.p[r, k, 1 - j]
    gap = np.hypot(a.pos_x - b.pos_x, a.pos_y - b.pos_y)
    valid = (
        landed.any(1)
        & (z.miss.sum(1) == 0)
        & (z.death_at.sum(1) == 0)
        & (z.clumsy.sum(1) < 6)
        & (z.whiff.sum(1) == 0)
        & (gap < 56)
    )
    work.note("Randall", landings=int(landed.any(1).sum()), clean=int(valid.sum()))
    score = -0.06 * k - 0.075 * gap + rng.random(n)
    keys = [a.action_id, a.pos_x * 2, b.pos_x // 4, b.action_id, k // 4]
    result = []
    for i in duels.diverse(valid, score, keys, width):
        at = t[i, k[i]]
        proof = dict(
            type="cloud",
            port=j,
            event=int(at.frame),
            at=[round(float(x), 3) for x in (a.pos_x[i], a.pos_y[i])],
            cloud=[round(float(x), 3) for x in (at.cloud_x, at.cloud_y)],
            action=int(a.action_id[i]),
        )
        result.append(Route(duels.clamp(d[i, : lengths[i]].copy()), float(score[i]), "terrain", proof))
    return result


def firefox(e, rng, n, horizon, j):
    d = blank(n, horizon)
    p = d[:, :, j]
    a = e.last.p[0, j]
    gap = int(a.hitstun) + int(a.hitlag)
    first = gap + rng.integers(0, 3, n)
    ix = np.arange(n)
    k = np.arange(horizon)[None, :]
    facing = np.sign(a.pos_x - e.now.p[1 - j].pos_x) or 1
    p.main_x[:] = rng.choice([-80, 0, 80], (n, 1))
    p.buttons[ix, first] = 1024
    start = first + 1 + rng.integers(0, 23, n)
    aim = facing * rng.uniform(-1.0, 1.0, (n, 1))
    p.main_y[ix, start] = 80
    p.buttons[ix, start] = 512
    p.main_x[ix, start] = 0
    p.main_x[:] = np.where(k > start[:, None], np.rint(np.sin(aim) * 80), p.main_x)
    p.main_y[:] = np.where(k > start[:, None], np.rint(np.cos(aim) * 80), p.main_y)
    # The pursuer chooses an intercept on the far side of the slope.
    # Include other approaches and attacks. The two inputs are resampled
    # independently instead of passively leaving someone at the endpoint.
    opponent = d[:, :, 1 - j]
    toward = np.sign(a.pos_x + aim[:, 0] * 35 - e.now.p[1 - j].pos_x)
    switch = rng.integers(4, horizon - 8, n)
    opponent.main_x[:] = np.where(
        k < switch[:, None], toward[:, None] * 80, rng.choice([-80, 0, 80], (n, 1))
    )
    opponent.main_x[ix, switch] = 0
    at = rng.integers(max(8, horizon // 2), horizon - 1, n)
    move = rng.choice([0, 1, 2, 3, 4, 5], n)
    opponent.buttons[ix, at] = np.select([move == 1, move == 2, move == 3], [256, 1024, 16], 0)
    opponent.c_y[ix, at] = np.select([move == 4, move == 5], [-80, 80], 0)
    opponent.l[:, 3:21:4] = 78
    opponent.l[ix, np.minimum(horizon - 1, at + 6)] = 76
    return duels.clamp(d)


def rise(e, rng, work, j, route, *, n=1024):
    """A buried player must return and hit the other side, or punish out
    of the tech. Never count falling through and dying as a conversion.
    """
    p = e.last.p[0, j]
    fox = p.char_id == 1 and route.proof["type"] == "buried"
    horizon = 100 if fox else 80 if route.proof["type"] == "buried" else 54
    n = work.fit(n, horizon)
    if n < 16:
        return []
    if fox:
        d = firefox(e, rng, n, horizon, j)
        t, m = e.run(d, stop=1)
    else:
        s = pr.propose(rng, n)
        pr.closing(e, rng, s)
        pr.scramble(e, rng, s, force=True)
        s.objective[: n // 2, j] = pr.CUT_OFF
        if route.proof["type"] == "cloud":
            s.objective[: n // 3, j] = pr.LINK
            s.delay[: n // 3, j] = rng.choice([0, 0, 0, 1, 2], n // 3)
            s.style[: n // 3, j] = rng.choice([pr.STAND, pr.PIVOT, pr.HOP, pr.JC, pr.FULL], n // 3)
        d = blank(n, horizon)
        t, m = e.run(d, stop=1, scripts=s)
    z = ev.measure(e.last, t, m, threads=e.threads)
    steps = np.arange(horizon)[None, :] < m[:, None]
    bottom = np.min(np.where(steps, t.p.pos_y[:, :, j], np.inf), 1)
    end = t.p[:, -1]
    bounced = (t.h.kind[:, -1, 1 - j] > 0) & (t.h.kind[:, -1, j] == 0)
    back = end.pos_y[:, j] > -10
    if route.proof["type"] == "cloud":
        back |= on_cloud(t[:, -1], j)
    ok = (
        bounced
        & (z.miss.sum(1) == 0)
        & (z.death_at.sum(1) == 0)
        & back
        & (z.clumsy.sum(1) == 0)
        & (z.whiff.sum(1) == 0)
    )
    if fox:
        ok &= (t.h.action[:, -1, 1 - j] == 356) & (bottom < -60)
    if not ok.any():
        return []
    score = (
        0.16 * z.dmg[:, 1 - j]
        - 0.08 * m
        + 0.07 * z.stride[:, 1 - j]
        + 0.5 * end.pos_y[:, j]
        - 0.23 * z.idle.sum(1)
    )
    score += 2 * ((z["flags"][:, j] & (ev.SLIDE | ev.NIL | ev.WALL | ev.METEOR)) != 0)
    if route.proof["type"] == "cloud":
        score = score - 0.5 * end.pos_y[:, j] + np.minimum(4.0, np.maximum(0.0, 40 - m) * 0.2)
    out = []
    for i in duels.diverse(ok, score, [end.pos_x[:, j] // 5, m, z.move[:, 1 - j]], 3):
        meta = dict(
            route.proof,
            hit=int(t.frame[i, -1]),
            move=int(z.move[i, 1 - j]),
            low=round(min(float(p.pos_y), float(bottom[i])), 3),
            returned=round(float(end.pos_y[i, j]), 3),
        )
        out.append(
            Route(
                duels.join(route.rows, duels.clamp(d[i, : m[i]].copy())),
                float(score[i]) + route.value,
                "terrain",
                meta,
            )
        )
    return out


def search(e, rng, work, *, n=1152, width=6, geometry=True):
    root = e.checkpoint()
    output = []
    try:
        for j in interior(e):
            e.rollback(root)
            if e.match.stage == "YOSHIS_STORY":
                leads = cloud_starts(e, rng, j, work, n, width)
            else:
                leads = cross(e, rng, j, work, n=n, width=width, geometry=geometry)
            for lead in leads:
                e.rollback(root)
                if work.fit(1, len(lead.rows) + 1) < 1:
                    break
                e.advance(lead.rows)
                sols = rise(e, rng, work, j, lead, n=max(288, n // 2))
                output.extend(sols)
        if output and e.match.stage == "YOSHIS_STORY":
            e.rollback(root)
            selected = []
            for route in sorted(output, key=lambda x: -x.value):
                if cloud_control(e, route, work):
                    selected.append(route)
                    if len(selected) >= 3:
                        break
            output = selected
        work.note("return", choices=len(output))
    finally:
        e.rollback(root)
    return sorted(output, key=lambda x: -x.value)
