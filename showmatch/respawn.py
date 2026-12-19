"""Approach the end of simultaneous respawn protection from either side.

With both players protected, either can take space for free. Sample
movement until just before the first vulnerable tick. Keep different
arrival combinations, then time attacks by replaying from those states.
"""

import numpy as np
from arena import blank
from contests import Route
from crossings import countdown
import duels
import events
from geometry import layout
import proposals as pr


def positions(e, rng, n, frames, width, style, work):
    pilots = pr.propose(rng, n)
    pilots.objective[:] = pr.TRANSIT
    data = blank(n, frames)
    trace, count = e.run(data, stop=1, scripts=pilots)
    final = trace.p[:, -1]
    z = events.measure(e.last, trace, count, threads=e.threads)
    # Each port can have a good path even when the sampled pair is
    # far apart. Predict plausible meetings from the two banks of end
    # positions, then test every proposed pairing in a single match.
    clean = (
        (count == frames)[:, None]
        & (z.death_at == 0)
        & (z.halo == 0)
        & (z.miss == 0)
        & (z.idle < 14)
        & (z.clumsy < 7)
        & (final.pos_y > -17)
    )
    pool = [np.flatnonzero(clean[:, j]) for j in (0, 1)]
    if len(pool[0]) and len(pool[1]):
        tries = n * 4
        a, b = [rng.choice(k, tries) for k in pool]
        x = final.pos_x[a, 0] - final.pos_x[b, 1]
        y = final.pos_y[a, 0] - final.pos_y[b, 1]
        score = (
            abs(abs(x) - 21)
            + 0.9 * abs(y)
            + rng.random(tries) * 8
            + 2.7 * (z.clumsy[a, 0] + z.clumsy[b, 1])
        )
        capacity = work.fit(n // 3, frames)
        chosen = np.unique(a * len(data) + b, return_index=True)[1]
        sel = chosen[np.argsort(score[chosen])[:capacity]]
        if len(sel):
            blend = data[a[sel]].copy()
            blend[:, :, 1] = data[b[sel], :, 1]
            extra, rows = e.run(blend, stop=1)
            stats = events.measure(e.last, extra, rows, threads=e.threads)
            data = duels.join(data, blend)
            z = np.concatenate([z, stats]).view(np.recarray)
            final = np.concatenate([final, extra.p[:, -1]]).view(np.recarray)
            count = np.concatenate([count, rows])
    dx = final.pos_x[:, 0] - final.pos_x[:, 1]
    dy = final.pos_y[:, 0] - final.pos_y[:, 1]
    edge = layout(e.now).edge
    radius = abs(final.pos_x.mean(1))
    valid = (
        (count == frames)
        & (z.miss.sum(1) == 0)
        & (z.death_at.sum(1) == 0)
        & (z.clumsy.sum(1) < 9)
        & (z.halo.sum(1) == 0)
        & (z.idle.sum(1) < 26)
        & (abs(dx) < 45)
        & (abs(dy) < 35)
        & (abs(final.pos_x).max(1) < edge + 13)
        & (final.pos_y.min(1) > -20)
    )
    cross = dx * (e.now.p[0].pos_x - e.now.p[1].pos_x) < 0
    turns = (
        (
            z["flags"]
            & (
                events.WAVE
                | events.MOON
                | events.BOOST
                | events.PIVOT
                | events.LEDGEDASH
                | events.TEETER
            )
        )
        != 0
    ).sum(1)
    grade = (
        np.minimum(z.stride.sum(1) * 0.025, 5.0)
        + np.minimum(z.steps.sum(1) * 0.35, 4.0)
        + 1.4 * turns
        - 0.28 * z.idle.sum(1)
        - 2 * z.whiff.sum(1)
        - 0.12 * abs(abs(dx) - 19)
        - 0.12 * abs(dy)
        - 0.7 * z.clumsy.sum(1)
    )
    if style == "cross":
        grade += 2.5 * cross
    if style == "edge":
        grade += 0.08 * radius
    if style == "air":
        grade += 0.055 * final.pos_y.min(1)
    grade += rng.random(len(grade))
    key = [dx // 9, dy // 8, final.pos_x[:, 0] // 20, final.on_ground[:, 0], final.on_ground[:, 1]]
    for i in duels.diverse(valid, grade, key, width):
        yield duels.clamp(data[i].copy()), float(grade[i]), bool(cross[i])


def contact(e, rng, n, until, width):
    size = until + 12
    pads = blank(n, size)
    scripts = pr.propose(rng, n)
    split = n // 2
    pr.converge(rng, e.now, scripts[:split], size)
    scripts.delay[:split] = until + rng.integers(-3, 4, (split, 1))
    pr.signatures(e, rng, scripts, split)
    pr.links(e, rng, scripts, split)
    t, c = e.run(pads, stop=1, scripts=scripts)
    z = events.measure(e.last, t, c, threads=e.threads)
    flags = z["flags"]
    # Measure the *actual* vulnerability transition at the impact.
    # A guard, air dodge or platform can change who is vulnerable.
    damage = z.dmg > 0
    transition = ((flags & events.FIRST) != 0) & damage
    hit = transition.any(1)
    trade = damage.all(1)
    valid = (
        (z.death_at.sum(1) == 0)
        & (z.miss.sum(1) == 0)
        & (z.halo.sum(1) == 0)
        & (z.clumsy.sum(1) < 8)
        & damage.any(1)
        & (np.abs(c - until) <= 6)
    )
    moving = np.minimum(z.stride.sum(1), 50) * 0.06 + 0.8 * np.minimum(4, z.steps.sum(1))
    score = (
        4.0 * hit
        + 4.0 * trade
        + moving
        - 1.2 * np.abs(c - until)
        - 0.32 * z.idle.sum(1)
        - z.whiff.sum(1) * 2.0
        + 0.14 * np.minimum(z.dmg.sum(1), 20)
    )
    # Retain a first hit by either port alongside a trade. Otherwise
    # almost every selected line from a meeting would be a trade.
    category = damage[:, 0].astype(int) + 2 * damage[:, 1].astype(int)
    short = list(duels.diverse(valid, score, [category], width))
    pool = duels.diverse(valid, score, [z.move[:, 0], z.move[:, 1], c], width)
    for i in list(dict.fromkeys(short + list(pool)))[:width]:
        yield (
            duels.clamp(pads[i, : c[i]].copy()),
            float(score[i]),
            dict(
                first=bool(hit[i]),
                trade=bool(trade[i]),
                moves=z.move[i, ::-1].tolist(),
                hit=int(t.frame[i, -1]),
            ),
        )


def approach(e, rng, *, style="cross", n=768, width=5, cap=260000):
    start = e.checkpoint()
    work = duels.Budget(e, cap)
    routes = []
    try:
        window = countdown(e)
        if not window:
            return []
        idle, available = window
        if available < 29:
            return []
        if len(idle):
            e.advance(idle)
        origin = e.checkpoint()
        # A few frames either way preserve different approach directions.
        until = int(rng.integers(18, min(36, available - 5)))
        length = available + 1 - until
        motion = work.fit(n, length)
        if motion < 48:
            return []
        options = list(positions(e, rng, motion, length, width + 2, style, work))
        for steps, value, cross in options:
            e.rollback(origin)
            e.advance(steps)
            amount = work.fit(min(608, n), until + 12)
            if amount < 56:
                break
            for end, score, info in contact(e, rng, amount, until, 3):
                proof = dict(
                    **info, style=style, cross=cross, expected=int(origin.last.frame[0]) + available + 1
                )
                routes.append(Route(duels.join(idle, steps, end), value + score, "respawn", proof))
    finally:
        e.rollback(start)
    solutions = sorted(routes, key=lambda r: -r.value)
    best = {}
    for route in solutions:
        key = tuple(map(bool, route.proof["moves"]))
        best.setdefault(key, route)
    kept = list(best.values())
    first = {id(r) for r in kept}
    return (kept + [r for r in solutions if id(r) not in first])[:width]
