"""Look for a follow-up that depends on landing the weaker part of a move.

Vary one stick sample on the approach. Require the same move on the same
animation tick against the same defender at the same position. The stronger
hitbox has to connect too. Test the next attack with identical inputs and
again with the extra hitlag removed from the timing comparison.
"""

import numpy as np
import duels
import initiative
import events as ev


def seek(e, batch, work, *, width=3, fast=True):
    pads, t, m, z = batch[:4]
    i = np.arange(len(m))
    h = t.h[:, -1]
    k = h.kind.argmax(1)
    j = 1 - k
    limit = min(pads.shape[1], 60)
    good = initiative.clean(z) & (m >= 4) & (m <= limit)
    good &= (h.kind.sum(1) == 1) & (h.source[i, k] == j)
    good &= (z.dmg[i, k] >= 2.0) & (z.dmg[i, j] == 0)
    good &= (h.action[i, k] == t.p.action_id[i, -1, j]) & (t.p.hitlag[i, -1, j] > 0)
    good &= ((z["flags"] & (ev.GRAB | ev.CLANK | ev.PS)) == 0).all(1)
    if not good.any():
        return []
    delays = np.repeat([1, 2, 3, 4, 6, 8, 10, 13, 17, 22], 2)
    extra = len(delays)
    ceiling = work.fit(32 if fast else 81, limit * extra)
    if not ceiling:
        return []
    rank = 0.045 * np.minimum(z.stride[i, j], 25) - 0.03 * m + 0.05 * np.minimum(14, z.dmg[i, k])
    groups = [j, h.action[i, k], h.hitbox[i, k], m // 4]
    initial = list(duels.diverse(good, rank, groups, ceiling))
    src = np.repeat(initial, extra)
    a, b = j[src], k[src]
    h0 = h[src]
    p0 = t.p[src, -1]
    n = m[src]
    at = np.maximum(n - 1 - np.tile(delays, len(initial)), 0)
    before = duels.clamp(pads[initial, :limit].copy().view(np.recarray))
    after = np.repeat(before, extra, axis=0).view(np.recarray)
    r = np.arange(len(src))
    pos = r, at, a
    sign = np.where(r % 2 == 0, 1, -1)
    after.main_x[pos] = sign * 80
    after.main_y[pos] = 0
    trial, count = e.run(after, stop=1)
    x = trial.h[:, -1]
    p = trial.p[:, -1]
    ok = (n == count) & (x.kind.sum(1) == 1) & (x.kind[r, b] == 1) & (x.source[r, b] == a)
    ok &= (x.action[r, b] == h0.action[r, b]) & (x.hitbox[r, b] != h0.hitbox[r, b])
    ok &= (p.action_id[r, a] == p0.action_id[r, a]) & (p.action_frame[r, a] == p0.action_frame[r, a])
    ok &= p.facing[r, a] == p0.facing[r, a]
    ok &= (p.pos_x[r, b] == p0.pos_x[r, b]) & (p.pos_y[r, b] == p0.pos_y[r, b])
    shift = p.percent[r, b] - p0.percent[r, b]
    ok &= abs(shift) >= 1.0
    if not ok.any():
        return []
    info = ev.measure(e.last, trial, count, threads=e.threads)
    damage = np.minimum(z.dmg[src, b], info.dmg[r, b])
    ok &= initiative.clean(info) & (damage >= 1.5) & (info.dmg[r, a] == 0)
    ok &= ((info["flags"] & (ev.GRAB | ev.CLANK | ev.PS)) == 0).all(1)
    weak = np.where(shift > 0, h0.hitbox[r, b], x.hitbox[r, b])
    value = (
        1.5
        + 0.46 * np.minimum(9, abs(shift))
        + 0.05 * np.minimum(15, damage)
        - 0.035 * n
        + 0.04 * np.minimum(18, z.stride[src, a])
    )
    pool = []
    for row in duels.diverse(ok, value, [a, h0.action[r, b], weak, n // 7], width):
        u = int(a[row])
        v = 1 - u
        time = int(n[row])
        low = before[row // extra, :time].copy()
        high = after[row, :time].copy()
        if shift[row] < 0:
            low, high = high, low
        changed = initiative.difference(high, low, int(e.now.frame) + 1, u)
        data = dict(
            origin="setup",
            contact=int(e.now.frame) + time,
            player=u,
            starter=int(x.action[row, v]),
            damage=round(float(damage[row]), 2),
            travel=round(float((z.stride[src[row], u] if shift[row] > 0 else info.stride[row, u])), 2),
            stronger=changed,
        )
        pool.append(initiative.Start(low, u, data, float(value[row])))
    return pool


def shifted(rows, at, delay):
    """Hold the sample going into hitlag for any extra frozen frames."""
    return duels.join(rows[:at], np.repeat(rows[at : at + 1], delay, axis=0), rows[at:])


def compare(e, rows, proof):
    """An A/B test on the first two hits. No claims about other follow-ups."""
    j = proof["player"]
    k = 1 - j
    root = int(e.now.frame)
    contact = proof["contact"] - root - 1
    reply = proof["replies"][0]
    n = reply["frame"] - root
    if not (
        reply["actor"] == j
        and not reply["tick"]
        and reply["true"]
        and not reply["trade"]
        and reply["move"] != proof["starter"]
        and not reply["item"]
        and 0 < contact < n - 1
        and n <= len(rows)
    ):
        return
    controls = proof["stronger"]
    if len(controls) != 1 or not root < controls[0][0] < proof["contact"]:
        return
    play = rows[:n]
    other = initiative.restore(play, root + 1, j, controls)
    for field in ("buttons", "c_x", "c_y", "l", "r"):
        if not np.array_equal(play[field], other[field]):
            return
    pair = np.stack([play, other])
    if not np.array_equal(pair, duels.clamp(pair.copy())):
        return
    t, counts = e.run(pair)
    if (counts != n).any() or t.h.kind[:, :contact].any():
        return
    h = t.h[:, contact, k]
    p = t.p[:, contact]
    if not (
        (h.kind == 1).all()
        and (h.source == j).all()
        and (h.action == proof["starter"]).all()
        and (p.action_id[:, j] == proof["starter"]).all()
        and p.action_frame[0, j] == p.action_frame[1, j]
        and p.facing[0, j] == p.facing[1, j]
        and h.hitbox[0] != h.hitbox[1]
        and p.percent[1, k] - p.percent[0, k] >= 1
        and not t.h.kind[:, contact, j].any()
        and np.array_equal(t.p.pos_x[0, : contact + 1, k], t.p.pos_x[1, : contact + 1, k])
        and np.array_equal(t.p.pos_y[0, : contact + 1, k], t.p.pos_y[1, : contact + 1, k])
    ):
        return
    if t.h.kind[0, contact + 1 : -1].any() or t.h.kind[1, contact + 1 :].any():
        return
    if not (
        t.h.kind[0, -1, k] == 1
        and t.h.source[0, -1, k] == j
        and not t.h.kind[0, -1, j]
        and t.h.action[0, -1, k] == reply["move"]
        and t.p.action_id[0, -1, j] == reply["move"]
        and (t.p.hitstun[0, contact:-1, k] > 0).all()
    ):
        return
    extra = p.hitlag[1].astype(int) - p.hitlag[0].astype(int)
    if extra[j] != extra[k] or not 0 <= extra[j] <= 16:
        return
    gap = int(extra[j])
    if gap:
        later = shifted(other, contact, gap)
        result, len_ = e.run(later[None])
        if len_[0] != len(later) or result.h.kind[0, contact + 1 :].any():
            return
        matched = result[0]
    else:
        matched = t[1]
    # The aligned alternative must get to the same follow-up animation.
    # Reject an input simply lost to more hitlag or a different landing.
    q = matched.p[-1]
    a = t.p[0, -1]
    if (
        q.action_id[j] != a.action_id[j]
        or q.action_frame[j] != a.action_frame[j]
        or q.facing[j] != a.facing[j]
        or (q.stocks != p.stocks[0]).any()
    ):
        return
    apart = np.hypot(q.pos_x[k] - a.pos_x[k], q.pos_y[k] - a.pos_y[k])
    if apart < 3:
        return
    hit = p.percent[:, k] - t.p.percent[:, contact - 1, k]
    if abs(float(hit[0]) - proof["damage"]) > 0.02:
        return
    return dict(
        frame=reply["frame"],
        delay=gap,
        boxes=h.hitbox.astype(int).tolist(),
        damage=np.round(hit.astype(float), 3).tolist(),
        separation=round(float(apart), 3),
        animation=round(float(a.action_frame[j]), 3),
    )


def confirm(e, options, work):
    """Discard unproven differences before spending on another response."""
    verified = []
    for choice in options:
        if not work.fit(1, 3 * len(choice.rows) + 16):
            break
        mark = compare(e, choice.rows, dict(choice.evidence, replies=choice.links))
        if mark:
            choice.evidence = dict(choice.evidence, hitboxes=mark)
            verified.append(choice)
    return verified
