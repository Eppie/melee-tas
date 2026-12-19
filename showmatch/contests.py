"""Local exchange proposals at a live checkpoint, including the countdown."""

from dataclasses import dataclass, field
import numpy as np

import duels
import events
import proposals as pr
from arena import blank


@dataclass
class Route:
    rows: np.recarray
    value: float
    reason: str
    proof: dict = field(default_factory=dict)


def parries(e, pads, trace, counts, limit=256):
    """Try a late response to a *real* incoming hit. No parry is credited
    just for entering a shield animation. Keep the attacker's pads fixed.
    """
    y = e.match.chars.index(14)
    g = 1 - y
    k = counts - 1
    ids = np.arange(len(pads))
    p = trace.p[:, :, y]
    ok = (
        (trace.h.kind[:, -1, y] == 1)
        & (trace.h.kind[:, -1, g] == 0)
        & (k >= 1)
        & (p.on_ground[ids, np.maximum(k - 1, 0)] > 0)
        & (p.hitstun[ids, np.maximum(k - 1, 0)] == 0)
    )
    ix = np.flatnonzero(ok)
    if not len(ix):
        return []
    # Use a spread of impacts, rather than trying consecutive variants of one.
    ix = ix[np.linspace(0, len(ix) - 1, min(limit, len(ix)), dtype=int)]
    parent = np.repeat(ix, 4)
    choose = np.arange(len(parent))
    pivot = choose % 2 == 1
    when = k[parent] - ((choose // 2) % 2)
    before = when - 1
    pivot &= before >= 0
    d = pads[parent].copy().view(np.recarray)
    port = d[:, :, y]
    port[choose, when] = blank(1)[0, 0]
    port.buttons[choose, when] = 32
    port.r[choose, when] = 140
    turn = choose[pivot], before[pivot]
    port[turn] = blank(1)[0, 0]
    port.main_x[turn] = np.where(p.facing[parent[pivot], np.maximum(before[pivot] - 1, 0)], -80, 80)
    out, m = e.run(d, stop=1)
    last = out.p[:, -1]
    valid = (
        (last.action_id[:, y] == 345)
        & (last.hitlag[:, g] > 0)
        & (last.hitlag[:, y] == 0)
        & ~out.h.kind[:, -1].any(1)
    )
    valid &= duels.clean(e, out, m)
    # Repeat *after* the turn. A pivot can make an attack miss by itself.
    # Demand the same threat when the shield press alone is removed.
    unprotected = np.flatnonzero(valid)
    if not len(unprotected):
        return []
    check = d[unprotected].copy().view(np.recarray)
    off = np.arange(len(check)), when[unprotected], y
    check.r[off] = 0
    check.buttons[off] = 0
    contrast, _ = e.run(check, stop=1)
    valid[unprotected] &= (contrast.h.kind[:, -1, y] == 1) & (
        contrast.h.action[:, -1, y] == trace.h.action[parent[unprotected], -1, y]
    )
    proof_at = np.zeros(len(valid), np.int32)
    proof_at[unprotected] = contrast.frame[:, -1]
    damage = np.zeros(len(valid))
    damage[unprotected] = contrast.p.percent[:, -1, y] - e.last.p.percent[0, y]
    z = events.measure(e.last, out, m, threads=e.threads)
    value = (
        0.8 * pivot
        + 2 * ((z["flags"][:, g] & (events.EC | events.WAVE)) > 0)
        - 0.1 * m
        - 0.35 * z.idle.sum(1)
        - 0.4 * z.clumsy.sum(1)
    )
    keys = [last.action_id[:, g], last.pos_x[:, g] // 3, last.pos_y[:, g] // 4, m]
    return [
        Route(
            duels.clamp(d[i, : m[i]].copy()),
            float(value[i]),
            "parry",
            dict(
                parry=int(out.frame[i, -1]),
                shield=int(e.now.frame) + 1 + int(when[i]),
                unshielded=int(proof_at[i]),
                incoming=int(trace.h.action[parent[i], -1, y]),
                damage=round(float(damage[i]), 2),
            ),
        )
        for i in duels.diverse(valid, value, keys, 12)
    ]


def action_starts(e, length=60):
    """Earliest successful dash probe for each character, measured from here."""
    pads = blank(length, length)
    towards = np.where(e.last.p.pos_x[0] < 0, 80, -80)
    k = np.arange(length)
    pads.main_x[:, :, :2] = (k[None, :, None] >= k[:, None, None]) * towards
    trial, _ = e.run(pads)
    dash = trial.p.action_id[k, k] == 20
    if not dash.any(0).all():
        raise ValueError("Could not locate free movement from the countdown")
    return dash.argmax(0)


def approach(e, rng, n, opening, length):
    """Sample drop, run-off and DJ waveland approaches from the two platforms.
    The second rollout chooses dodge timings by the rising fighter's height.
    """
    y = e.match.chars.index(14)
    g = 1 - y
    side = np.where(e.last.p.pos_x[0] < 0, 1, -1)
    rows = np.arange(n)
    frame = np.arange(length)[None, :]
    d = blank(n, length)
    for j in (g, y):
        pad = d[:, :, j]
        start = opening[j] + rng.choice([0, 0, 0, 0, 1, 2, 3], n)
        pad.main_x[:] = (frame >= start[:, None]) * int(side[j]) * 80
        drop = rng.random(n) < (0.8 if j == g else 0.26)
        q = rows[drop]
        k = start[drop]
        # From a running start, cross the shield-drop notch. Some proposals
        # intentionally straddle the notch. Keep only actual successful drops.
        for step in range(2):
            pad.buttons[q, k + step] = 32
            pad.r[q, k + step] = 140
        pad.main_x[q, k + 1] = rng.integers(40, 56, len(q)) * side[j]
        pad.main_y[q, k + 1] = -rng.integers(53, 56, len(q))
        if j == g:
            rising = drop & (rng.random(n) < 0.90)
            dj = start + rng.integers(5, 18, n)
            pad.buttons[rows[rising], dj[rising]] = 1024
            brake = rng.choice([0, 0, 1, 2, 3, 4, 6], n)
            mask = (frame >= dj[:, None]) & (frame < (dj + brake)[:, None]) & rising[:, None]
            pad.main_x[mask] = 0
        else:
            ff = start + np.where(drop, rng.integers(4, 12, n), rng.integers(10, 18, n))
            q = rows[rng.random(n) < 0.84]
            pad.main_x[q, ff[q]] = 55 * side[j]
            pad.main_y[q, ff[q]] = -57
    t, _ = e.run(d)
    p = t.p[:, :, g]
    level = e.last.p.pos_y[0, g] if e.last.p.on_ground[0, g] else 25.0
    cross = (
        ((p.action_id == 27) | (p.action_id == 28))
        & (p.speed_y_self > 0)
        & (p.pos_y > level + rng.uniform(-4.7, -1.0, n)[:, None])
    )
    q = rows[cross.any(1)]
    k = cross.argmax(1)[q] + 1
    ok = k < length
    q, k = q[ok], k[ok]
    d.buttons[q, k, g] = 32
    d.r[q, k, g] = 140
    d.main_x[q, k, g] = 80 * side[g]
    # On landing, release then dash again for a fresh turn input.
    p = t.p[:, :, y]
    land = (p.action_id == 42) & (frame > opening[y] + 8)
    k = land.argmax(1) + rng.integers(2, 6, n)
    q = rows[land.any(1) & (k < length - 1)]
    d.main_x[q, k[q], y] = 0
    return d


def intercept(e, rng, pads):
    """Choose an attack from a real airborne window. Reconsider the dash,
    drift or landing in response to the sampled closing distance.
    """
    y = e.match.chars.index(14)
    g = 1 - y
    n, length = pads.shape[:2]
    t, _ = e.run(pads)
    p = t.p[:, :, g]
    frames = np.arange(length)[None]
    # Attack from the slip or ordinary fall, including just after a waveland.
    slip = (p.action_id == 29) & (frames > 8)
    slip[:, :1] = False
    slip[:, 1:] &= p.on_ground[:, :-1].astype(bool)
    dropped = p.action_id == 244
    after = slip.any(1)
    k = np.where(after, slip.argmax(1), dropped.argmax(1))
    k += np.where(after, rng.integers(1, 8, n), rng.integers(1, 9, n))
    valid = (after | dropped.any(1)) & (k < length - 18)
    q = np.flatnonzero(valid)
    d = pads[q].copy().view(np.recarray)
    k = k[q]
    rows = np.arange(len(q))
    b = d[:, :, g]
    face = np.where(p.facing[q, k], 1, -1)
    moves = rng.choice([0, 1, 2, 3, 3, 4, 4], len(q))
    drift = rng.choice([-80, -40, 0, 0, 0, 25, 47, 64, 80], len(q)) * face
    change = k + rng.integers(1, 14, len(q))
    b.main_x[:] = np.where(frames >= change[:, None], drift[:, None], b.main_x)
    side = (moves == 1) | (moves == 2)
    b.c_x[rows[side], k[side]] = np.where(moves[side] == 1, 80, -80) * face[side]
    vert = moves >= 3
    b.c_y[rows[vert], k[vert]] = np.where(moves[vert] == 3, 80, -80)
    b.main_x[rows[moves == 0], k[moves == 0]] = 0
    b.buttons[rows[moves == 0], k[moves == 0]] = 256
    b.l[(frames > k[:, None]) & (frames % 4 == 1)] = 76
    # Some chases challenge with an armored double jump instead.
    hop = rows[rng.random(len(q)) < 0.28]
    a = d[:, :, y]
    leap = k[hop] + rng.integers(-8, 7, len(hop))
    a.buttons[hop, leap] = 1024
    a.buttons[hop, leap + 6] = 2048
    a.main_x[hop, leap + 6] = rng.choice([-80, 0, 80], len(hop))
    return d


def opening(e, rng, n=2048):
    e.reset()
    # Leave the inert fly-in untouched. Find each landing's first dash
    # by rolling from the countdown rather than prescribing a Go frame.
    idle = blank(78)
    e.advance(idle)
    ready = action_starts(e)
    d = intercept(e, rng, approach(e, rng, n, ready, 79))
    if not len(d):
        return []
    out, m = e.run(d, stop=1)
    choices = parries(e, d, out, m)
    y = e.match.chars.index(14)
    g = 1 - y
    z = events.measure(e.last, out, m, threads=e.threads)
    p = out.p[:, -1]
    protected = (p.hitstun[:, y] == 0) & np.isin(p.action_id[:, y], [27, 28])
    ok = (out.h.kind[:, -1, y] == 1) & (out.h.kind[:, -1, g] == 0) & protected & (z.miss == 0).all(1)
    value = (
        -0.1 * m
        + 2 * ((z["flags"][:, g] & (events.EC | events.WAVE)) > 0)
        - 0.35 * z.idle.sum(1)
        - 0.4 * z.clumsy.sum(1)
    )
    for i in duels.diverse(ok, value, [p.action_id[:, g], m, p.pos_x[:, y] // 4], 4):
        choices.append(
            Route(
                duels.clamp(d[i, : m[i]].copy()),
                float(value[i]),
                "armor",
                dict(armor=int(out.frame[i, -1]), damage=float(p.percent[i, y])),
            )
        )
    for route in choices:
        route.rows = duels.join(idle, route.rows)
    return sorted(choices, key=lambda o: -o.value)


def convert(e, rng, routes, n=320, width=6):
    """Require an actual follow-up from each pending defense.
    Counterfactuals for parries are evaluated before this function.
    """
    if not routes:
        return []
    start = e.checkpoint()
    options = []
    y = e.match.chars.index(14)
    g = 1 - y
    try:
        for route in routes[:width]:
            e.rollback(start)
            e.advance(route.rows)
            if e.now.done:
                continue
            s = duels.scripts(rng, n)
            s[:, y].style = rng.choice([pr.HOP, pr.JUMP_AGAIN, pr.JUMP_AGAIN, pr.FULL, pr.PIVOT], n)
            s[:, g].style = rng.choice([pr.HOP, pr.JC, pr.PIVOT, pr.DIVE, pr.STAND, pr.WAVE], n)
            s[:, g].attack = rng.integers(0, 9, n)
            s[:, y].delay = rng.choice([0, 0, 0, 1, 2, 4], n)
            d = blank(n, 56)
            o, m = e.run(d, stop=1, scripts=s)
            p = o.p[:, -1]
            z = events.measure(e.last, o, m, threads=e.threads)
            clean = (z.miss == 0).all(1) & (z.death_at == 0).all(1)
            # Let the opponent escape a second attack. Credit the initial
            # defense only if the player who made it turns it into pressure.
            valid = clean & (z.dmg[:, g] > 0) & (z.dmg[:, y] == 0)
            follow = z["flags"][:, y]
            score = (
                0.22 * np.minimum(z.dmg[:, g], 13)
                - 0.24 * m
                + 2 * ((follow & (events.PIVOT | events.EC | events.NIL | events.TEETER)) > 0)
                + 1 * ((z["flags"][:, g] & events.TRUE) > 0)
                - z.whiff.sum(1)
                - z.clumsy.sum(1)
            )
            for i in duels.diverse(valid, score, [z.move[:, g], p.pos_x[:, g] // 8], 2):
                info = dict(
                    route.proof,
                    follow=int(o.frame[i, -1]),
                    reply=int(z.move[i, g]),
                    converted=round(float(z.dmg[i, g]), 2),
                )
                options.append(
                    Route(
                        duels.join(route.rows, duels.clamp(d[i, : m[i]].copy())),
                        route.value + float(score[i]),
                        route.reason,
                        info,
                    )
                )
    finally:
        e.rollback(start)
    return sorted(options, key=lambda x: -x.value)
