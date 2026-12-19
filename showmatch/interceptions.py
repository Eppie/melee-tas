"""Start an edge contest on the hit that sends a player offstage.

Project the launch only to choose where to try. To keep it, both fighters
must actually leave the safety of the platform, the victim in hitstun
and the attacker in pursuit. Either player can win the next exchange.
"""

import numpy as np

import duels
import events as ev
import initiative


RETURN = ev.LEDGE | ev.CEIL | ev.METEOR | ev.SLIDE | ev.WALL


def launches(edge, batch):
    """Rank a few initial attacks. All projections end here."""
    d, t, m, z = batch[:4]
    h = t.h[:, -1]
    p = t.p[:, -1]
    i = np.arange(len(m))
    k = h.kind.argmax(1)
    j = 1 - k
    into = i, k
    x = p.pos_x[into]
    side = np.where(x < 0, -1, 1)
    v = p.speed_x_attack[into] * side
    space = edge - np.abs(x)
    ok = (h.kind.sum(1) == 1) & (h.source[into] == j) & (z.dmg[into] > 1.5) & (z.dmg[i, j] == 0)
    ok &= (p.hitstun[into] >= 7) & (m <= 54) & (v > 0.4)
    ok &= (np.abs(p.pos_x).max(1) < edge) & (p.pos_y.min(1) >= -2)
    ok &= (space < np.minimum(45, 3 + v * np.minimum(22, p.hitstun[into]))) & (p.pos_y[into] < 32)
    ok &= p.pos_x[i, j] * side >= edge - 46
    ok &= initiative.clean(z) & (z.whiff.sum(1) <= 1)
    ok &= ((z["flags"] & (ev.GRAB | ev.CLANK)) == 0).all(1)
    if not ok.any():
        return
    residual = space - v * np.minimum(18, p.hitstun[into])
    cost = abs(residual + 11) * 0.135 + np.maximum(0, p.speed_y_attack[into] - 1.35) * 2.1
    reach = edge - p.pos_x[i, j] * side
    merit = 4.0 - cost + 0.047 * np.minimum(z.stride[i, j], 25) + 0.45 * p.jumps_left[i, j] - 0.04 * m
    merit -= 0.074 * abs(reach - 16) + np.maximum(0, p.pos_y[into] - 17) * 0.12
    return ok, merit, j, k, side, v


def seek(edge, batch, width):
    data = launches(edge, batch)
    if data is None:
        return []
    ok, merit, j, k, side, v = data
    pads, t, m, z = batch[:4]
    i = np.arange(len(m))
    fields = [j, side, z.move[i, k], t.p.pos_x[i, -1, k] // 6, v * 2, t.p.speed_y_attack[i, -1, k] * 2]
    pool = []
    for q in duels.diverse(ok, merit, fields, width):
        actor, other = int(j[q]), int(k[q])
        rows = duels.clamp(pads[q, : m[q]].copy())
        mark = dict(
            origin="setup",
            player=actor,
            contact=int(t.frame[q, -1]),
            starter=int(z.move[q, other]),
            damage=round(float(z.dmg[q, other]), 2),
            travel=round(float(z.stride[q, actor]), 2),
            pursue=int(side[q]),
        )
        pool.append(initiative.Start(rows, actor, mark, float(merit[q])))
    return pool


def prioritize(start, origin, edge, t, m, z, ok, priority):
    """Advance a chase only when it passes the lip. Keep both counterhits and extensions."""
    s = start.evidence["pursue"]
    p = t.p[:, -1]
    x = s * p.pos_x
    low = np.min(p.pos_y, 1)
    outside = (x.min(1) > edge - 5) & ((x.max(1) > edge + 2) | (low < -5))
    deep = (x.min(1) > edge + 2) | (p.pos_y.max(1) < -4)
    flags = z["flags"]
    save = ((flags & RETURN) != 0).any(1)
    risk = np.maximum(0, -low - 34)
    first = not start.links
    if first:
        # The launched fighter cannot simply walk off. Check when they
        # actually went over the side and how far the pursuer travelled.
        j = start.evidence["player"]
        k = 1 - j
        moving = (s * t.p.pos_x[:, :, k] > edge) & (t.p.hitstun[:, :, k] > 0)
        moving &= np.arange(t.shape[1]) < m[:, None] - 1
        travel = np.hypot(p.pos_x[:, j] - origin.pos_x[j], p.pos_y[:, j] - origin.pos_y[j])
        ok &= moving.any(1) & outside & (travel >= 10) & (m <= 57)
        ok &= (x[:, j] > edge + 1) | (p.pos_y[:, j] < -4)
    priority += 3.6 * outside + 1.8 * deep + 5.2 * save - 0.22 * risk
    if not first:
        priority += 3.5 * (z.dmg[:, start.actor] > 0) + 2.0 * (p.on_ground.any(1) & save)


def check(t, edge, proof):
    """Measure the played chase from the original launch to the next hit."""
    first = int(t.frame[0])
    begin = proof["contact"] - first
    j = proof["player"]
    k = 1 - j
    s = proof["pursue"]
    if s not in (-1, 1):
        return
    start = t.p[begin]
    if (
        max(abs(start.pos_x)) >= edge
        or start.pos_y.min() < -2
        or t.h.kind[begin, k] != 1
        or t.h.source[begin, k] != j
        or s * start.speed_x_attack[k] <= 0.4
    ):
        return
    r = proof["replies"][0]
    end = r["frame"] - first
    if not 0 < end - begin <= 57 or not (t.h.kind[end] == 1).any():
        return
    flight = t.p[begin:end, k]
    left = np.flatnonzero((s * flight.pos_x > edge) & (flight.hitstun > 0))
    if not len(left):
        return
    p = t.p[end]
    x = s * p.pos_x
    travel = float(np.hypot(p.pos_x[j] - start.pos_x[j], p.pos_y[j] - start.pos_y[j]))
    if min(x) <= edge - 5 or not (max(x) > edge + 2 or min(p.pos_y) < -5):
        return
    if travel < 10 or not (x[j] > edge + 1 or p.pos_y[j] < -4):
        return
    return dict(
        outside=int(t.frame[begin + left[0]]),
        hit=r["frame"],
        reach=round(travel, 3),
        x=np.round(p.pos_x.astype(float), 3).tolist(),
        y=np.round(p.pos_y.astype(float), 3).tolist(),
        reversal=bool(t.h.kind[end, j]),
    )
