"""Local controller searches at a collision, followed by a new search from
the first actionable frame. These solvers never change a fighter's state."""

import numpy as np
from arena import blank, portable
from proposals import propose, play
from paths import add
import events as ev
from rank import shortlist
from geometry import (
    layout, STADIUM, FOUNTAIN, DREAM, YOSHIS, RANDALL_HALF_WIDTH, fountain_height, stadium_base,
)


def lip_distance(x, y, stage, samples):
    """Rough distance to a lip. The actual ground and slide are tested in sim."""
    ax = np.abs(x)
    if stage == STADIUM:
        inner, outer = stage.platform_ends
        floor = np.hypot(ax - stage.edge, y)
        shelf = np.hypot(np.minimum(abs(ax - inner), abs(ax - outer)), y - stage.platform_y)
        # The base platforms disappear during transformations. Allow a
        # search anywhere on the new terrain and measure the actual slide.
        base = stadium_base(samples)
        return np.where(base, np.minimum(floor, shelf), np.maximum(ax - stage.edge, 0))
    if stage != FOUNTAIN:
        gaps=[np.hypot(ax-stage.edge,y)]
        if stage == YOSHIS:
            dx = np.abs(x - samples.cloud_x) - RANDALL_HALF_WIDTH
            cloud = np.hypot(dx, y - samples.cloud_y)
            gaps.append(np.where(samples.cloud_y < 0, cloud, np.inf))
        if stage==DREAM:
            height=np.where(x<0,30.142,30.243)
            gaps.extend(np.hypot(ax-x0,y-height) for x0 in (31.71,np.where(x<0,61.393,63.075)))
        else:
            gaps.extend(np.hypot(ax-x0,y-stage.platform_y) for x0 in stage.platform_ends)
        if stage.top_platform:
            x0,y0=stage.top_platform
            gaps.append(np.hypot(ax-x0,y-y0))
        return np.minimum.reduce(gaps)
    side = fountain_height(np.where(x > 0, samples.right, samples.left))
    side_dx = np.minimum(abs(ax - 21.), abs(ax - 49.5))
    return np.minimum.reduce(
        (
            np.hypot(ax - 63.35, y - 0.62),
            np.hypot(ax - 14.25, y - 42.75),
            np.hypot(side_dx, y - side),
        )
    )


def candidate(node):
    if node.beat.kind not in ("hit", "trade"):
        return None
    best = None
    for j, p in enumerate(node.end.p):
        if not p["hitstun"] or not 2 <= p["hitlag"] <= 17 or p["pos_y"] < -18:
            continue
        gap = lip_distance(p["pos_x"], p["pos_y"], layout(node.end), node.end)
        if gap > 6 * int(p["hitlag"]) + 3:
            continue
        merit = float(int(p["hitlag"]) * 3 - gap)
        if best is None or merit > best[0]:
            best = (merit, j)
    return best


def angle(radians):
    return np.rint(79.6 * np.cos(radians)).astype("i1"), np.rint(79.6 * np.sin(radians)).astype(
        "i1"
    )


def defense(rng, n, lag, side, extend=0, *, launch_di=False):
    d = blank(n, lag + 2 + extend)
    p = d[:, :, side]
    t = np.arange(lag - 1)[None, :]
    base = rng.uniform(-np.pi, np.pi, (n, 1))
    step = rng.uniform(0.74, 1.9, (n, 1)) * rng.choice([-1, 1], (n, 1))
    # Alternate between two directions, or return to neutral. Vary the
    # number of pulses independently of the final direction and ASDI.
    theta = base + step * (t % 2) + rng.normal(0, 0.09, (n, lag - 1))
    stop = rng.integers(0, lag + 2, (n, 1))
    use = (t < stop) & ((t % 2 == 0) | (rng.random((n, 1)) < 0.62))
    x, y = angle(theta)
    p.main_x[:, : lag - 1] = np.where(use, x, 0)
    p.main_y[:, : lag - 1] = np.where(use, y, 0)
    release = lag - 2 if launch_di else lag - 1
    p.main_x[:, release], p.main_y[:, release] = angle(rng.uniform(-np.pi, np.pi, n))
    last = rng.uniform(-2.72, -0.4, n)
    h, v = angle(last)
    p.c_x[:, lag - 2] = h
    p.c_y[:, lag - 2] = v
    p.c_y[:, lag - 1] = rng.choice([-80, -80, 0, 0], n)
    if not extend:
        stop = rng.random(n) < 0.62
        p.main_x[stop, lag - 1] = 0
        p.main_y[stop, lag - 1] = 0
        at = np.full(n, lag - 1)
    else:
        at = rng.integers(lag - 1, lag + extend, n)
    p.buttons[np.arange(n), at] = 32
    p.r[np.arange(n), at] = 255
    return portable(d)


def adjust(rng, base, side, lag, count):
    """Perturb selected drift/SDI samples by up to one stick unit at the
    finest resolution. Preserve the attacker's real approach to the launch."""
    rows = rng.integers(0, len(base), count)
    d = base[rows].copy().view(np.recarray)
    p = d[:, :, side]
    i = np.arange(count)
    for _ in range(2):
        when = rng.integers(0, lag, count)
        field = rng.choice(["main_x", "main_y", "c_y", "c_x"], p=[0.43, 0.43, 0.09, 0.05])
        if field.startswith("c"):
            when[:] = lag - 2
        mag = rng.choice([1, 2, 3, 6, 10, 16, 25, 45], count)
        delta = rng.integers(-mag, mag + 1)
        p[field][i, when] = np.clip(p[field][i, when].astype(int) + delta, -80, 80)
    return portable(d)


def slides(e, rng, node, n, extend=0, rounds=2):
    target = candidate(node)
    if not target:
        return []
    side = target[1]
    lag = int(node.end.p[side].hitlag)
    node.restore(e)
    d = defense(rng, n, lag, side, extend, launch_di=e.launch_di)
    s = propose(rng, n)
    s.style[:, side] = -2
    results = []
    seen = set()
    for attempt in range(rounds):
        o, c = e.run(d, stop=1, scripts=s if attempt == 0 else None)
        p = o.p[:, :, side]
        a = p.action_id
        tech = (a[:, :-1] >= 199) & (a[:, :-1] <= 201)
        hit = np.where(tech & (a[:, 1:] == 29))
        for i, t in zip(*hit):
            if t + 2 >= c[i] or t and a[i, t - 1] == a[i, t]:
                continue
            key = (
                round(float(p.pos_x[i, t + 1])),
                round(float(p.speed_air_x_self[i, t + 1]), 1),
                int(t),
            )
            if key in seen:
                continue
            seen.add(key)
            results.append(d[i, : t + 2].copy())
            if len(results) >= 6:
                return results
        if attempt + 1 == rounds or len(results) >= 2:
            break
        # The near misses include rolls and a neutral tech a few units too far
        # in. Select with continuous geometry before trying fine input changes.
        window = slice(lag - 1, None)
        dist = lip_distance(
            p.pos_x[:, window], p.pos_y[:, window], layout(node.end), o[:, window]
        )
        contact = (a[:, window] >= 199) & (a[:, window] <= 201)
        dist += np.where(contact, 0, 4)
        order = np.argsort(dist.min(1))
        if dist[order[0]].min() > 9:
            break
        d = adjust(rng, d[order[:12]], side, lag, n)
    return results


def convert(e, rng, node, plan, lead, n):
    """The maneuver gets a score only after a subsequent interaction."""
    node.restore(e)
    before = e.last.copy()
    route = e.advance(lead)
    d, o, c, _ = play(e, rng, n, 55)
    trace = np.concatenate((np.broadcast_to(route, (n, len(route))), o), axis=1).view(np.recarray)
    c += len(lead)
    z = ev.measure(before, trace, c)
    choices, score, focus = shortlist(node, plan, trace, c, z, cap=6)
    result = []
    for i in choices:
        pads = np.concatenate((lead, d[i, : c[i] - len(lead)]))
        line = add(node, pads, trace[i, : c[i]], z[i], grade=score[i])
        result.append((float(line.score + focus[i]), line))
    node.restore(e)
    return result
