"""Commit a quick series of independent attacks only if it keeps moving.

The ordinary beam often cuts a tip or weak hit right before the landing
that makes it useful. Look through the next few contacts with a separate
short horizon. Keep escapes, counters and changes of side in competition.
"""

from dataclasses import dataclass
import numpy as np
from arena import blank
from contests import Route
import duels
import events as ev
import proposals as pr
import geometry


@dataclass
class Line:
    rows: np.recarray
    score: float
    events: list
    travel: float = 0.0
    fast: int = 0
    true: int = 0
    change: int = 0
    displaced: int = 0


def attempts(e, rng, n, horizon):
    d = blank(n, horizon)
    s = pr.propose(rng, n)
    pr.closing(e, rng, s)
    pr.aim_for_floor(e, rng, d, s, fraction=0.38)
    pr.links(e, rng, s, fraction=0.62)
    pr.signatures(e, rng, s)
    t, m = e.run(d, stop=1, scripts=s)
    return d, t, m, ev.measure(e.last, t, m, threads=e.threads)


def extend(e, prev, batch, width, first=False):
    pads, t, m, z = batch
    p = t.p[:, -1, :]
    origin = e.last.p[0]
    damage = z.dmg
    flags = z["flags"]
    both = flags[:, 0] | flags[:, 1]
    harm = damage.sum(1)
    # Leave individual ticks of drill, nair and Dark Dive to dedicated
    # solvers. A jab may start a line but cannot sustain it.
    move = z.move[:, ::-1]
    jab = ((move >= 44) & (move <= 46)).any(1)
    good = (
        (harm > 1.1)
        & (m <= (53 if first else 37))
        & (z.miss.sum(1) == 0)
        & (z.death_at.sum(1) == 0)
        & (z.clumsy.sum(1) < 6)
        & (z.whiff.sum(1) == 0)
        & ((both & (ev.SHIELD | ev.BREAK | ev.GRAB)) == 0)
        & (move != 69).all(1)
        & (move < 341).all(1)
        & (abs(p.pos_x).max(1) < 104)
        & (p.pos_y.min(1) > -21)
    )
    if prev.events:
        good &= ~jab
        for event in prev.events[-3:]:
            good &= ~((move == event["moves"]) & (move > 0)).any(1)
    if not good.any():
        return []
    index = np.flatnonzero(good)
    target = damage[index].argmax(1)
    striker = 1 - target
    c = m[index]
    f = flags[index, target]
    x0 = origin.pos_x[target]
    start = origin.pos_x[striker]
    end = p.pos_x[index, striker]
    attack = p[index, striker]
    speed = z.stride[index]
    travel = speed.sum(1)
    true = (f & ev.TRUE) != 0
    precise = (
        both[index] & (ev.EC | ev.SLIDE | ev.NIL | ev.WALL | ev.PIVOT | ev.METEOR | ev.MOON | ev.FIRST)
    ) != 0
    active = np.maximum(1, c - int(origin.hitlag.max()))
    coming = np.sign(start - x0)
    close = (p.pos_x[index, target] - x0) * coming
    cover = np.abs(end - start)
    feed = (close > 4) & (cover < 4) & (abs(x0) < 70) & (origin.hitstun[target] > 0) & ~precise
    last = prev.events[-1]["actor"] if prev.events else None
    change = (striker != last) if last is not None else np.zeros(len(index), bool)
    surface = geometry.below(t[index, -1], end, attack.pos_y, allow=4, stage=geometry.layout(e.now))
    dy = attack.pos_y - surface
    descending = (attack.speed_y_self < -0.25) & (dy <= 5) & (dy >= -2)
    displaced = (cover > 8) | (travel > 19)
    score = (
        np.minimum(2.0, travel / (active + 1.0)) * 1.7
        + 0.12 * np.minimum(harm[index], 14)
        + 2.1 * true
        + 2.4 * precise
        + 1.15 * change
        + 1.3 * displaced
        - np.clip(c - 20, -5, 36) * 0.17
        - 1.8 * jab[index]
        - 0.28 * z.idle[index].sum(1)
        - 0.4 * z.clumsy[index].sum(1)
        - 7.0 * feed
    )
    if first:
        score -= 0.03 * c
    # Land as the opponent's launch resolves. This is a temporary priority
    # while choosing what to expand, removed when scoring the full result.
    priority = score + 3.8 * descending - 1.8 * (attack.pos_y > 28)
    prior = move[index, striker]
    keys = [striker, prior, p.pos_x[index].mean(1) // 10, dy // 5, c // 6]
    result = []
    for k in duels.diverse(~feed, priority, keys, width):
        i = index[k]
        step = dict(
            frame=int(t.frame[i, -1]),
            actor=int(striker[k]),
            moves=move[i].astype(int).tolist(),
            stun=bool(true[k]),
            duration=int(c[k]),
            travel=round(float(travel[k]), 2),
            landing=bool(descending[k]),
        )
        result.append(
            Line(
                duels.join(prev.rows, duels.clamp(pads[i, : c[k]].copy())),
                prev.score + float(score[k]),
                [*prev.events, step],
                prev.travel + float(travel[k]),
                prev.fast + int(not first and c[k] <= 29),
                prev.true + int(true[k]),
                prev.change + int(change[k]),
                prev.displaced + int(displaced[k]),
            )
        )
    return result


def useful(line):
    return (
        len(line.events) >= 3
        and line.fast >= 2
        and line.travel >= 0.62 * len(line.rows)
        and line.displaced >= 2
        and (line.true or line.change >= 2)
    )


def grow(e, rng, *, batch=None, n=400, width=4, layers=4, cap=220000, log=None):
    """Give the initial low hit a short lease. Look for multiple short
    intervals and earned movement, even if initiative switches twice."""
    budget = duels.Budget(e, cap)
    root = e.checkpoint()
    out = []
    try:
        if batch is None:
            b = budget.fit(n * 2, 53)
            if b < 32:
                return []
            batch = attempts(e, rng, b, 53)
        current = extend(e, Line(blank(0), 0.0, []), batch, width, True)
        if len(current) < width // 2:
            b = budget.fit(n, 53)
            if b >= 64:
                current += extend(
                    e, Line(blank(0), 0.0, []), attempts(e, rng, b, 53), width - len(current), True
                )
        budget.note("approach", kept=len(current))
        for level in range(1, layers):
            if not current:
                break
            pool = []
            for line in current:
                e.rollback(root)
                e.advance(line.rows)
                b = budget.fit(n, 37)
                if b < 32:
                    break
                leads = extend(e, line, attempts(e, rng, b, 37), max(2, width // 2))
                pool.extend(leads)
                out.extend(s for s in leads if useful(s))
            pool.sort(key=lambda s: -(s.score + 1.5 * s.events[-1]["landing"] + s.fast))
            current = []
            moves = set()
            for line in pool:
                key = (tuple(line.events[-1]["moves"]), tuple(line.events[0]["moves"]))
                if key not in moves:
                    moves.add(key)
                    current.append(line)
                if len(current) >= width:
                    break
            budget.note("reply", level=level, kept=len(current), paid=len(out))
        out.sort(key=lambda x: -(x.score + 1.5 * x.fast + 2.0 * x.change + 0.04 * x.travel))
        return [
            Route(
                q.rows,
                q.score,
                "string",
                dict(
                    links=q.events, rapid=q.fast, true=q.true, turns=q.change, travel=round(q.travel, 2)
                ),
            )
            for q in out[:6]
        ]
    finally:
        if log is not None:
            log.extend(budget.log)
        e.rollback(root)
