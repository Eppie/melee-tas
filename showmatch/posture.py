"""Find a move that dodges by changing pose without moving either fighter's feet.

Change one controller while keeping both players' trajectories through the
last frame before contact. Verify that the changed hurtboxes actually miss
the active hitboxes in three dimensions. A later counter has to land.
"""

import numpy as np

from arena import blank
import capsules
import duels
import events as ev
import initiative
import partners


def classify(e, miss, original, victim):
    """Replay two versions of the incoming threat including its impact frame."""
    k, j = victim, 1 - victim
    if len(miss) < 2 or len(miss) != len(original) or not np.array_equal(miss[:, j], original[:, j]):
        return
    both = np.stack([miss, original])
    if not np.array_equal(both, duels.clamp(both.copy())):
        return
    pair = partners.present(e)
    t, m, *follower = e.run(both, stop=1, partners=pair)
    if (m != len(miss)).any():
        return
    z = ev.measure(e.last, t, m)
    if not (
        t.h.kind[1, -1, k] == 1
        and t.h.source[1, -1, k] == j
        and z.dmg[1, k] >= 2
        and not z.dmg[1, j]
        and not z.dmg[0].any()
        and not t.h.kind[0, -1].any()
        and initiative.clean(z).all()
        and not ((z["flags"] & (ev.GRAB | ev.CLANK | ev.PS)) != 0).any()
    ):
        return
    p = t.p
    if pair and partners.owners(t.h, p, follower[0])[1, -1, k] != 0:
        return
    # A damage animation replaces the victim's pose on impact. Compare
    # poses before contact, then check the successful evasion in 3D.
    diff = np.flatnonzero(np.asarray(miss)[:, k] != np.asarray(original)[:, k])
    if not len(diff) or not 1 <= len(miss) - 1 - diff[0] <= 7:
        return
    for f in ("pos_x", "pos_y"):
        if not np.array_equal(p[f][0], p[f][1]):
            return
    for f in ("action_id", "action_frame", "facing"):
        if not np.array_equal(p[f][0, :-1, j], p[f][1, :-1, j]):
            return
    if t.p.action_id[0, -1, j] != t.h.action[1, -1, k]:
        return
    state = p.action_id[:, -2, k]
    if state[0] == state[1] and p.action_frame[0, -2, k] == p.action_frame[1, -2, k]:
        return
    if (p.invulnerable[0, -2:, k] != 0).any() or (p.hurtbox_state[0, -2:, k] != 0).any():
        return
    if np.isin(p.action_id[0, -2:, k], [178, 179, 180, 181, 182, 199, 200, 201, 202, 203, 204]).any():
        return
    nearest = capsules.distance(e, miss, len(miss) - 1, k)
    if not nearest or not 0 < nearest["gap"] < 5:
        return
    return dict(
        before=int(state[1]),
        after=int(state[0]),
        previous_tick=round(float(p.action_frame[1, -2, k]), 4),
        chosen_tick=round(float(p.action_frame[0, -2, k]), 4),
        altered=int(len(diff)),
        victim=k,
        gap=round(nearest["gap"], 5),
        hitbox=nearest["attack"],
        bone=nearest["bone"],
        depth=nearest["depth"],
        start=int(e.now.frame) + 1 + int(diff[0]),
        overlap_2d=round(nearest["flat_overlap"], 5),
    )


def seek(e, batch, work, *, width=2, fast=True):
    """Test alternatives to an already verified direct body hit."""
    pads, t, n, z = batch[:4]
    i = np.arange(len(n))
    h = t.h[:, -1]
    which = h.kind == 1
    k = which.argmax(axis=1)
    j = 1 - k
    cap = min(60, pads.shape[1])
    eligible = initiative.clean(z) & (n >= 4) & (n <= cap)
    eligible &= (h.kind.sum(axis=1) == 1) & (h.source[i, k] == j)
    eligible &= (z.dmg[i, k] >= 2) & (z.dmg[i, j] == 0)
    before = t.p[i, np.maximum(n - 3, 0), k]
    a = before.action_id
    open_ = ((a >= 14) & (a <= 23)) | ((a >= 25) & (a <= 35)) | ((a >= 39) & (a <= 42))
    eligible &= open_ & (before.hitlag == 0) & (before.hitstun == 0)
    if not eligible.any():
        return []
    score = 0.14 * np.minimum(14, z.dmg[i, k]) + 0.44 * before.on_ground - 0.03 * n
    maximum = 28 if fast else 66
    count = work.fit(maximum, 20 * cap)
    if count < 1:
        return []
    idx = list(duels.diverse(eligible, score, [k, n // 4, a, z.move[i, k], before.pos_x // 5], count))
    if not idx:
        return []
    # A neutral release, crouch, jump startup, jab or a different attack.
    # No rolls, spotdodges, shields or waiting for invulnerability.
    menu = np.array(
        [
            [0, 0],
            [0, -80],
            [256, 0],
            [256, -40],
            [256, 40],
            [1024, 0],
            [256, -80],
            [0, 0],
            [0, -80],
            [256, 0],
        ]
    )
    options = np.repeat(idx, 20)
    port = k[options]
    r = np.arange(len(options))
    length = n[options]
    attack = menu[r % len(menu)]
    delay = np.array([1, 2, 2, 2, 2, 1, 2, 4, 4, 4, 3, 3, 5, 5, 5, 2, 4, 7, 7, 7])[r % 20]
    at = np.maximum(0, length - 1 - delay)
    # Compare the samples after the same trigger and gate conversion used by playback.
    data = duels.clamp(pads[options, :cap].copy().view(np.recarray))
    sel, step = np.nonzero((np.arange(cap) >= at[:, None]) & (np.arange(cap) < length[:, None]))
    positions = sel, step, port[sel]
    data[positions] = blank(1)[0, 0]
    data.main_y[positions] = attack[sel, 1]
    data.buttons[r, at, port] = attack[:, 0]
    trial, stop = e.run(data, stop=1)
    pos = trial.p[r, length - 1]
    ok = (stop >= length) & ~trial.h.kind[r, length - 1].any(1)
    ok &= (pos.pos_x == t.p.pos_x[options, -1]).all(1) & (pos.pos_y == t.p.pos_y[options, -1]).all(1)
    active = trial.p[r, length - 2, port]
    alt = t.p[options, length - 2, port]
    ok &= (active.action_id != alt.action_id) | (active.action_frame != alt.action_frame)
    ok &= (active.invulnerable == 0) & (active.hurtbox_state == 0)
    key = score[options] + 1.5 * ((active.action_id >= 39) & (active.action_id <= 41)) - 0.15 * delay
    choices = []
    for b in duels.diverse(ok, key, [options, active.action_id, delay], 12 if fast else 22):
        a = options[b]
        size = int(length[b])
        if work.fit(3, size) < 3:
            break
        actor = int(port[b])
        original = duels.clamp(pads[a, :size].copy())
        miss = data[b, :size].copy()
        result = classify(e, miss, original, actor)
        if not result:
            continue
        evidence = dict(
            origin="avoid",
            contact=int(e.now.frame) + size,
            defender=actor,
            avoided=int(z.move[a, actor]),
            grab=False,
            damage=round(float(z.dmg[a, actor]), 2),
            action=int(pos.action_id[b, actor]),
            crossed=False,
            control=initiative.difference(original, miss, int(e.now.frame) + 1, actor),
            pose=result,
        )
        choices.append(initiative.Start(miss, actor, evidence, float(key[b])))
        if len(choices) >= width:
            break
    return choices
