"""Powershield a live projectile, then cover the shooter's retreat.

The opportunity is a recorded, damaging item hit from the ordinary beam.
The first edit is just a trigger. We trace one spawn through a change in
ownership, require a matching incoming hit without the trigger, and search
both players again from the point the incoming projectile would have hit.
No game or stage state is modified.
"""

from dataclasses import dataclass
import numpy as np

import duels
import events as ev
import proposals as pr
from contests import Route


# Candidate item projections for the pilot's specials. These IDs are from
# melee/it/forward.h. A match alone has no value without an observed return.
THROWS = {
    0: (48,),
    1: (54,),
    4: (50,),
    6: (60, 64),
    7: (79,),
    8: (66,),
    9: (99,),
    10: (106,),
    12: (89, 90),
    13: (95, 94),
    16: (112,),
    17: (105,),
    20: (61, 65),
    21: (49,),
    22: (55,),
    23: (91, 92),
    24: (122,),
}


@dataclass
class Redirect:
    rows: np.recarray
    proof: dict
    score: float


def approaching(t, m, j):
    # j is the player who would take damage. Stop at the first contact.
    prev = t.p[np.arange(len(m)), np.maximum(0, m - 2), j]
    return np.flatnonzero(
        (t.h.kind[:, -1, j] == 2)
        & (t.h.kind[:, -1, 1 - j] == 0)
        & (m >= 5)
        & (prev.on_ground != 0)
        & (prev.hitstun == 0)
    )


def near(item, player):
    # The terminal row often no longer contains the projectile. Check its
    # last visible position as well as its swept position one tick later.
    x = item.pos_x - player.pos_x
    y = item.pos_y - player.pos_y - 6.0
    return np.minimum(x * x + y * y, (x + item.vel_x) ** 2 + (y + item.vel_y) ** 2) < 15**2


def intercepts(e, rng, work, batch, limit):
    d, t, m, z = batch
    choices = []
    for j in range(2):
        k = 1 - j
        types = THROWS.get(int(e.now.p[k].char_id), ())
        if not types or e.now.p[j].char_id == 14:
            continue
        ix = approaching(t, m, j)
        if not len(ix):
            continue
        eligible = ix[(z.miss[ix].sum(1) == 0) & (z.halo[ix].sum(1) == 0) & (z.whiff[ix].sum(1) == 0)]
        length = int(m[ix].max())
        take = work.fit(min(len(eligible), limit), length * 4 * len(types))
        if not take:
            continue
        parents = rng.choice(eligible, take, replace=False)
        pad = duels.clamp(d[parents, :length].copy().view(np.recarray))
        last = m[parents] - 1
        index = np.arange(take)
        for kind in types:
            # Recompute even the control from raw, portable inputs. Some
            # two-player volleys have several simultaneous projectile IDs.
            old, n, flight = e.run(pad, stop=1, follow=(kind, -1))
            prev = flight[index, last - 1]
            threat = (
                (n == last + 1)
                & (old.h.kind[:, -1, j] == 2)
                & (prev.owner == k)
                & (prev.exists != 0)
                & near(prev, old.p[:, -1, j])
            )
            pool = np.repeat(index[threat], 3)
            if not len(pool):
                continue
            rows = np.arange(len(pool))
            at = last[pool] - rows % 3
            trial = pad[pool].copy().view(np.recarray)
            # Keep both sticks and all existing buttons. A changed position
            # before the trigger cannot get credit for spoiling this shot.
            trial.buttons[rows, at, j] |= 32
            trial.r[rows, at, j] = 140
            alt, c, f = e.run(trial, stop=1, follow=(kind, -1))
            flip = (
                (f.exists[:, 1:] != 0)
                & (f.owner[:, 1:] == j)
                & (f.exists[:, :-1] != 0)
                & (f.owner[:, :-1] == k)
                & (f.spawn_id[:, 1:] == f.spawn_id[:, :-1])
            )
            shift = flip.argmax(1) + 1
            valid = (
                flip.any(1)
                & (shift >= at)
                & (shift <= at + 1)
                & (shift <= last[pool])
                & (f.spawn_id[rows, shift] == prev.spawn_id[pool])
                & (alt.p.action_id[rows, shift, j] == 182)
                & (c > last[pool])
                & (f.exists[rows, last[pool]] != 0)
                & (f.owner[rows, last[pool]] == j)
                & (alt.h.kind[rows, last[pool]].sum(1) == 0)
            )
            for q in rows[valid]:
                source = pool[q]
                stop = int(last[source])
                item = f[q, stop]
                shooter = alt.p[q, stop, k]
                dx = shooter.pos_x - item.pos_x
                if dx * item.vel_x < 0 or abs(item.vel_x) < 0.2:
                    continue
                time = dx / item.vel_x
                err = abs(shooter.pos_y + 6 - item.pos_y - time * item.vel_y)
                proof = dict(
                    defender=j,
                    trigger=int(alt.frame[q, at[q]]),
                    shield=int(alt.frame[q, shift[q]]),
                    without_trigger=True,
                    pivot=False,
                    threat=kind,
                    spawn=int(item.spawn_id),
                    incoming=int(old.frame[source, stop]),
                    saved_damage=round(float(z.dmg[parents[source], j]), 2),
                    owners=[k, j],
                    held_buttons=int(pad.buttons[source, at[q], j]),
                    unpressed=int(pad.r[source, at[q], j]),
                )
                choices.append(
                    Redirect(
                        trial[q, : stop + 1].copy(),
                        proof,
                        float(err * 0.35 + time * 0.63 - 0.05 * z.stride[parents[source]].sum()),
                    )
                )
    return sorted(choices, key=lambda r: r.score)


def search(e, rng, work, batch, *, width=4, count=96):
    """The shooter's next inputs are free. Require a matching item hit
    from the same spawn and owner before anybody else is struck.
    """
    root = e.checkpoint()
    answers = []
    try:
        leads = intercepts(e, rng, work, batch, 36 if width < 5 else 70)
        used = set()
        for option in leads:
            if len(used) >= width:
                break
            e.rollback(root)
            proof = option.proof
            j = proof["defender"]
            k = 1 - j
            key = (j, proof["incoming"], proof["shield"])
            if key in used:
                continue
            used.add(key)
            t = e.advance(option.rows)
            if len(t) != len(option.rows) or e.now.done:
                continue
            length = 37
            n = work.fit(count, length * 2)
            if n < 12:
                break
            d, o, m, _ = pr.play(e, rng, n, length, 0.06, chase=True)
            d = duels.clamp(d)
            u, c, f = e.run(d, stop=1, follow=(proof["threat"], proof["spawn"]))
            z = ev.measure(e.last, u, c, threads=e.threads)
            ix = np.arange(len(c))
            item = f[ix, np.maximum(0, c - 2)]
            good = (
                (u.h.kind[:, -1, k] == 2)
                & (u.h.kind[:, -1, j] == 0)
                & (z.dmg[:, k] > 0.001)
                & (z.whiff.sum(1) == 0)
                & (z.halo.sum(1) == 0)
                & (z.miss.sum(1) == 0)
                & (z.death_at.sum(1) == 0)
                & (z.clumsy.sum(1) < 4)
                & (item.exists != 0)
                & (item.owner == j)
                & (c >= 2)
                & near(item, u.p[:, -1, k])
            )
            if not good.any():
                continue
            urgency = np.minimum(2.0, 0.13 * z.stride.sum(1)) - 0.10 * c - 0.7 * z.idle.sum(1)
            # Prefer a return that catches a genuine attempt to fight or
            # move, over a neutral controller on an actionable opponent.
            activity = (
                (d.buttons[:, :, k] != 0)
                | (abs(d.main_x[:, :, k]) >= 23)
                | (abs(d.main_y[:, :, k]) >= 23)
            )
            active = np.any(activity & (np.arange(length)[None] < c[:, None]), axis=1)
            locked = (u.p.action_id[:, -1, k] >= 341) | (u.p.hitstun[:, 0, k] > 0)
            good &= active | locked
            if not good.any():
                continue
            best = np.argmax(np.where(good, urgency + 0.6 * active, -np.inf))
            detail = dict(
                proof,
                return_hit=int(u.frame[best, -1]),
                returned_damage=round(float(z.dmg[best, k]), 2),
                contested=int(good.sum()),
                tested=int(n),
            )
            answer = duels.join(option.rows, d[best, : c[best]])
            answers.append(Route(answer, float(4.0 + urgency[best]), "shield", detail))
    finally:
        e.rollback(root)
    work.note("projectile", leads=len(leads), returns=len(answers))
    return sorted(answers, key=lambda x: -x.value)
