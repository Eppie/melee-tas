"""Prove that a projectile survived another attack before it connected.

Keep a launcher's attack through a punish, or join one of the launcher's
own strikes to an earlier shot. Observe continuous ownership of one spawn
and the exact item that won the collision, including on its final frame.
"""

import numpy as np

import duels
import events as ev
import initiative


def observe(e, rows, victim, tag):
    """The caller verifies tag against the serial simulator at contact."""
    if len(rows) < 4 or not tag:
        return
    k = victim
    j = 1 - k
    t, m, shot = e.run(rows[None], follow=(tag["kind"], tag["spawn"]))
    if m[0] != len(rows) or t.h.kind[0, -1, k] != 2 or t.h.kind[0, -1, j]:
        return
    hits = t.h[0, :-1]
    direct = (hits.kind == 1) & (hits.source == [1, 0])
    if not direct.any() or (hits.kind == 2).any():
        return
    timeline = shot[0]
    visible = np.flatnonzero((timeline.exists != 0) & (timeline.owner == j))
    if not len(visible):
        return
    began = int(visible[0])
    at, port = (int(x) for x in np.argwhere(direct)[0])
    if not 0 <= began < at <= len(rows) - 3 or hits.kind[at, 1 - port]:
        return
    active = shot[0, began:-1]
    if not (active.exists != 0).all() or (active.owner != j).any():
        return
    damage = t.p.percent[0, at, port] - t.p.percent[0, at - 1, port]
    if damage < 2.0 or t.p.percent[0, -1, k] <= t.p.percent[0, -2, k]:
        return
    return dict(
        visible=int(t.frame[0, began]),
        first=int(t.frame[0, at]),
        actor=1 - port,
        move=int(hits.action[at, port]),
        damage=round(float(damage), 2),
        distance=round(
            float(np.hypot(active.pos_x[-1] - active.pos_x[0], active.pos_y[-1] - active.pos_y[0])), 3
        ),
        interrupted=bool(port == j),
    )


def opportunities(e, sample, work, item, *, limit=2):
    """Recover the winning item only for the best short passages."""
    d, t, n = sample[:3]
    seen = np.arange(t.shape[1])[None, :] < n[:, None]
    contact = (t.h.kind == 2).any(2) & seen
    direct = (t.h.kind == 1).any(2) & seen
    at = direct.argmax(1)
    when = contact.argmax(1)
    mask = direct.any(1) & (at >= 2) & (at <= 61) & (when >= at + 2) & (when <= at + 48)
    if not mask.any():
        return []
    i = np.arange(len(n))
    stop = (when + 1).astype(np.int32)
    z = ev.measure(e.last, t, stop, threads=e.threads)
    mask &= initiative.clean(z) & (z.whiff.sum(1) <= 1)
    mask &= ((z["flags"] & (ev.GRAB | ev.CLANK)) == 0).all(1)
    victim = t.h.kind[i, when].argmax(1)
    port = t.h.kind[i, at].argmax(1)
    score = (
        0.08 * np.minimum(18, z.dmg.sum(1))
        + 0.85 * (port != victim)
        + 0.04 * np.minimum(30, z.stride.sum(1))
        - 0.033 * when
        - 0.38 * z.idle.sum(1)
    )
    options = []
    fields = [port, victim, t.h.action[i, at, port], at // 5, when // 6]
    for a in duels.diverse(mask, score, fields, 20):
        k = int(victim[a])
        size = int(stop[a])
        if work.fit(2, size) < 2:
            break
        rows = duels.clamp(d[a, :size].copy())
        tag = item(e, rows, k)
        proof = observe(e, rows, k, tag)
        if not proof:
            continue
        harm = t.p.percent[a, when[a], k] - t.p.percent[a, when[a] - 1, k]
        evidence = dict(
            origin="shot",
            contact=int(t.frame[a, when[a]]),
            player=1 - k,
            starter=int(z.move[a, k]),
            damage=round(float(harm), 2),
            travel=round(float(z.stride[a, 1 - k]), 2),
            **tag,
            delayed=proof,
        )
        options.append(initiative.Start(rows, 1 - k, evidence, float(score[a])))
        if len(options) >= limit:
            break
    return options
