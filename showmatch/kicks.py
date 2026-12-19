"""Split a double kick with two different defenses, then strike back.

Use the action clock and hitlag of the attacking move. The response
belongs to the first kick only if removing it restores that kick.
"""

import numpy as np

import contests
import duels
import proposals as pr
from arena import blank


def rising(e, rng, n, length=56):
    y = e.match.chars.index(14)
    g = 1 - y
    data = blank(n, length)
    s = pr.propose(rng, n)
    pr.closing(e, rng, s)
    pr.aim_for_floor(e, rng, data, s, fraction=0.74)
    s.attack[:, g] = 0
    s.style[:, g] = rng.choice([pr.HOP, pr.HOP, pr.HOP, pr.FULL, pr.JUMP_AGAIN], n)
    s.delay[:, g] = rng.choice([0, 0, 0, 1, 2, 3, 4, 5, 7], n)
    root = e.last.p[0]
    # Include a landing, turn or dash in place of another aerial.
    tick = np.arange(length)[None]
    q = np.arange(3 * n // 4)
    k = len(q)
    s.style[q, y] = -2
    a = data[:k, :, y]
    start = int(root[y].hitlag) + rng.integers(0, 17, k)
    toward = np.sign(root[g].pos_x - root[y].pos_x) or 1
    drift = rng.choice([-80, -55, 0, 0, 0, 45, 80, 80, 80], k) * toward
    run = rng.choice([-80, 0, 80, 80], k) * toward
    a.main_x[:] = np.where(tick >= start[:, None], run[:, None], drift[:, None])
    a.l[:, :22:4] = 76
    fast = int(root[y].hitlag) + rng.integers(0, 12, k)
    a.main_y[q, fast] = -80
    a.main_x[q, fast] = 0
    # Release the stick for one frame to allow a fresh dash.
    a.main_x[q, np.maximum(0, start - 1)] = 0
    probe, _ = e.run(data[:k], skip=0)
    land = probe.p.on_ground[:, :, y].astype(bool)
    at = land.argmax(1)
    a.l[:] = 0
    ix = q[(at > 0) & land.any(1)]
    a.l[ix, at[ix] - 1] = 76
    t, m = e.run(data, stop=1, scripts=s)
    return data, t, m


def first(e, rng, n, batch=None, limit=144):
    y = e.match.chars.index(14)
    g = 1 - y
    if batch is None:
        batch = rising(e, rng, n)
    d, t, m = batch
    p = t.p[:, -1]
    good = (
        (t.h.action[:, -1, y] == 65)
        & (p.action_id[:, g] == 65)
        & (p.action_frame[:, g] < 15)
        & (m < 55)
    )
    if not good.any():
        return []
    parried = contests.parries(e, d[good], t[good], m[good], limit)
    return parried


def second(e, rng, n=288, length=25):
    """Spend the first kick's hitlag getting airborne. Try a fresh double
    jump near the follow-up. A successful route needs a real change in
    hitstun if the second jump is withheld. Ganon is free to keep drifting.
    """
    y = e.match.chars.index(14)
    g = 1 - y
    d = blank(n, length)
    root = e.last.p[0]
    p = root[g]
    if p.action_id != 65 or p.action_frame > 12:
        return []
    diff = np.sign(p.pos_x - root[y].pos_x) or 1
    air = d[:, :, y]
    drift = d[:, :, g]
    tick = np.arange(length)[None]
    ix = np.arange(n)
    leap = rng.choice([0, 0, 0, 1, 2, 3], n)
    expected = 20 - int(p.action_frame) + int(p.hitlag) - 2
    leap2 = np.clip(expected - rng.integers(-1, 10, n), leap + 6, length - 1)
    air.buttons[ix, leap] = 1024
    air.buttons[ix, leap2] = 2048
    for phase, direction in zip(
        (leap, leap2, leap2 + 2),
        (
            rng.choice([-80, 0, 0, 55, 80, 80, 80], n),
            rng.choice([-80, -80, 0, 80, 80], n),
            rng.choice([-80, 0, 80, 80], n),
        ),
    ):
        air.main_x[:] = np.where(tick >= phase[:, None], (diff * direction)[:, None], air.main_x)
    drift.main_x[:] = (-diff * rng.choice([-80, -60, 0, 0, 40, 64, 80, 80, 80, 80], n))[:, None]
    t, m = e.run(d, stop=1)
    q = t.p[:, -1, y]
    ok = (
        (t.h.action[:, -1, y] == 65)
        & (q.hitstun == 0)
        & (t.p.action_frame[:, -1, g] >= 20)
        & np.isin(q.action_id, [27, 28])
        & (t.h.kind[:, -1, g] == 0)
        & (m > leap2)
    )
    active = ix[ok]
    if not len(active):
        return []
    check = d[active].copy().view(np.recarray)
    check.buttons[np.arange(len(active)), leap2[active], y] = 0
    u, _ = e.run(check, stop=1)
    ok[active] &= (u.h.action[:, -1, y] == 65) & (u.p.hitstun[:, -1, y] > 0)
    info = np.zeros(n, dtype=int)
    info[active] = u.p.hitstun[:, -1, y]
    speed = np.abs(t.p.pos_x[:, -1] - root.pos_x).sum(1)
    value = 0.036 * speed - 0.09 * m + 1.08 * (q.action_frame <= 1)
    return [
        contests.Route(
            duels.clamp(d[i, : m[i]].copy()),
            float(value[i]),
            "split",
            dict(
                jump=int(e.now.frame + 1 + leap2[i]),
                armored=int(t.frame[i, -1]),
                previous_stun=int(info[i]),
                age=int(q.action_frame[i]),
            ),
        )
        for i in duels.diverse(ok, value, [q.pos_x // 5, q.pos_y // 4, q.action_id], 5)
    ]


def split(e, rng, *, batch=None, cap=290_000, n=960, width=5, log=None):
    budget = duels.Budget(e, cap)
    here = e.checkpoint()
    try:
        # Follow incoming kicks wherever the contact beam already finds them.
        options = first(e, rng, 0, batch=batch) if batch else []
        if len(options) < 2 and budget.fit(n, 112) > 192:
            options += first(e, rng, budget.fit(n, 112))
        budget.note("first", parries=len(options))
        extends = []
        for op in sorted(options, key=lambda row: -row.value)[:width]:
            e.rollback(here)
            e.advance(op.rows)
            k = budget.fit(224, 50)
            if not k:
                break
            for follow in second(e, rng, k):
                follow.proof.update(op.proof)
                follow.rows = duels.join(op.rows, follow.rows)
                follow.value += op.value
                extends.append(follow)
        budget.note("second", armor=len(extends))
        e.rollback(here)
        finalists = (
            contests.convert(
                e,
                rng,
                sorted(extends, key=lambda row: -row.value),
                width=width,
                n=budget.fit(224, 56 * width),
            )
            if budget.fit(224, 56 * width)
            else []
        )
        budget.note("exit", paid=len(finalists))
        return finalists
    finally:
        if log is not None:
            log.extend(budget.log)
        e.rollback(here)
