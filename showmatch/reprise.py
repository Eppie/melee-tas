"""Reprise a platform exchange at the end of shared respawn invulnerability.

A clank fixes the starting point. Search for a waveland exit at the correct
time, refine it in raw controller units, then combine with Falcon's return.
The first hit must coincide with the first frame of vulnerability.
"""

import numpy as np
from arena import blank, portable
from proposals import propose, TRANSIT
from platforms import Lip, slip_options, pursue
from paths import add
import events as ev


def land(e, rng, n, rem, ready):
    # Target interval of 4 to 9 frames before invulnerability wears off.
    row = np.arange(n)
    w = rem - rng.integers(14, 26, n)
    jump = np.maximum(ready, w - rng.integers(6, 21, n))
    w = np.maximum(w, jump + 5)
    side = rng.choice([-1, 1], n)
    t = np.arange(rem)[None, :]
    d = blank(n, rem)
    marth = d[:, :, 1]
    dirs = rng.choice([-1, 1], n)
    drift = rng.integers(-80, 81, n)
    cycle = rng.integers(3, 10, n)
    marth.main_x[:] = np.where(((t - ready) // cycle[:, None]) % 2, 80, -80) * dirs[:, None]
    marth.main_x[:] = np.where(
        t >= (jump - rng.integers(1, 9, n))[:, None], -80 * side[:, None], marth.main_x
    )
    marth.main_x[:] = np.where(
        t >= (jump + rng.integers(0, 5, n))[:, None], drift[:, None], marth.main_x
    )
    marth.buttons[(t >= jump[:, None]) & (t < jump[:, None] + rng.integers(1, 6, n)[:, None])] = (
        1024
    )
    theta = np.deg2rad(rng.uniform(18, 79, n))
    marth.buttons[row, w] = 32
    marth.r[row, w] = 255
    marth.main_x[row, w] = np.rint(np.sin(theta) * 79.6) * side
    marth.main_y[row, w] = np.rint(-np.cos(theta) * 79.6)
    marth.main_x[t > w[:, None]] = 0
    s = propose(rng, n)
    s.style[:, 1] = -2
    s.objective[:, 0] = TRANSIT
    o, c = e.run(portable(d), scripts=s)
    return d, o


def slips(o, rem):
    m = o.p[:, :, 1]
    a = m.action_id
    ok = (m.on_ground[:, :-1] > 0) & (a[:, 1:] == 29) & (np.abs(m.pos_y[:, 1:] - 42.75) < 0.01)
    x = abs(m.pos_x[:, 1:])
    v = m.speed_air_x_self[:, 1:] * np.sign(m.pos_x[:, 1:])
    stamp = np.arange(2, rem + 1)
    ok &= (rem - stamp >= 4) & (rem - stamp <= 9)
    ok &= (x < 14.48) & (v < 0.145) & (v >= 0)
    i, j = np.where(ok)
    return i, j + 2


def score(o, rem):
    m = o.p[:, :, 1]
    a = m.action_id
    idx = rem - 1 - np.array([4, 5, 6, 7, 8, 9])
    # Last grounded frame should be one friction step short of falling off.
    x = abs(m.pos_x[:, idx - 1])
    v = m.speed_ground_x_self[:, idx - 1] * np.sign(m.pos_x[:, idx - 1])
    score = abs(x - 14.325) + abs(v - 0.10) * 1.85 + abs(m.pos_y[:, idx - 1] - 42.75)
    score += np.where(a[:, idx - 1] == 43, 0, 1)
    # Collect close exits as well, including just over or under time.
    k = np.arange(rem - 13, rem)
    speed = m.speed_air_x_self[:, k] * np.sign(m.pos_x[:, k])
    extra = abs(abs(m.pos_x[:, k]) - 14.35) + abs(speed - 0.04) * 2 + abs(m.pos_y[:, k] - 42.75)
    extra += np.where((a[:, k] == 29) & (a[:, k - 1] == 43), 0, 5)
    extra += np.maximum(0, k - (rem - 5)) * 0.22
    extra += np.maximum(0, (rem - 10) - k) * 0.22
    return np.minimum(score.min(1), extra.min(1))


def tinker(rng, d, rem, n, cost):
    choose = np.argsort(cost)[:50]
    rank = np.maximum(0, 1 - np.arange(len(choose)) * 0.019) / (cost[choose] + 0.35)
    selected = rng.choice(choose, n, p=rank / rank.sum())
    rows = d[selected].copy().view(np.recarray)
    w = (rows.r[:, :, 1] > 0).argmax(1)
    ix = np.arange(n)
    jump = (rows.buttons[:, :, 1] == 1024).argmax(1)
    p = rows[:, :, 1]
    angle = np.arctan2(p.main_x[ix, w], -p.main_y[ix, w].astype(float))
    angle += np.deg2rad(rng.normal(0, rng.choice([0, 1, 3, 7, 12], n)))
    x = np.rint(79.6 * np.sin(angle))
    y = np.rint(-79.6 * np.cos(angle))
    sh = rng.choice([-4, -2, -1, -1, 0, 0, 0, 0, 0, 0, 1, 1, 2, 4], n)
    when = np.clip(w + sh, jump + 4, rem - 4)
    p.r[ix, w] = 0
    p.buttons[ix, w] = 0
    p.main_y[ix, w] = 0
    p.main_x[ix, w] = p.main_x[ix, w - 1]
    mask = np.arange(rem)[None, :] > when[:, None]
    p.main_x[mask] = 0
    use = rng.integers(0, 2, n)
    at = rng.integers(jump + 1, when, n)
    value = p.main_x[ix, at].astype(int)
    p.main_x[ix, at] = np.clip(value + use * rng.integers(-75, 76, n), -80, 80)
    at = rng.integers(jump + 1, when, n)
    gap = rng.choice([1, 2, 4, 10, 28, 121], n)
    p.main_x[ix, at] = np.clip(
        p.main_x[ix, at].astype(int) + rng.integers(-gap, gap + 1, n), -80, 80
    )
    p.main_x[ix, when] = x
    p.main_y[ix, when] = y
    p.buttons[ix, when] = 32
    p.r[ix, when] = 255
    return portable(rows)


def derive(e, rng, rem, ready, n=4096):
    d, o = land(e, rng, n, rem, ready)
    fixed = d[:, :, 0].copy()
    f = o.p[:, :, 0].copy()
    for itr in range(3):
        cost = score(o, rem)
        ids, times = slips(o, rem)
        if len(ids) > 0:
            yield d, o, ids, times, fixed, f
        if itr == 2 or min(cost) > 4:
            break
        more = tinker(rng, d, rem, n, cost)
        d = more
        o, c = e.run(more, stop=1)


def combine(e, rng, rem, d, o, ids, times, fixed, f):
    start = e.checkpoint()
    seen = set()
    for i, t in zip(ids, times):
        m = o.p[i, t - 1, 1]
        side = int(np.sign(m.pos_x))
        key = round(float(abs(m.pos_x)) * 1000), round(float(m.speed_air_x_self) * 1000), t
        if abs(m.speed_air_x_self) > 0.117 or abs(m.pos_x) > 14.437 or key in seen:
            continue
        seen.add(key)
        if len(seen) > 6:
            break
        target = f[:, t - 1]
        valid = (
            (target.action_id > 13) & (abs(target.pos_x) < 19) & (abs(target.pos_y - 42.75) < 10)
        )
        if not valid.any():
            continue
        grade = (
            abs(target.pos_x - side * 2)
            + abs(target.pos_y - 42.75)
            + np.sum(f.action_id[:, :t] == 14, axis=1) * 2
        )
        grade[~valid] = np.inf
        ids2 = np.argsort(grade)[:32]
        test = blank(len(ids2), t)
        test[:, :, 1] = d[i, :t, 1]
        test[:, :, 0] = fixed[ids2, :t]
        e.rollback(start)
        out, c = e.run(test, stop=1)
        sums = ev.measure(e.last, out, c)
        valid = (
            (out.p.action_id[:, -1, 1] == 29)
            & (abs(out.p.pos_x[:, -1, 1] - m.pos_x) < 0.002)
            & (sums.miss.sum(1) == 0)
            & (c == t)
        )
        if not valid.any():
            continue
        eligible = valid & (sums.clumsy.max(1) < 10) & (sums.idle.max(1) <= 4)
        for u in np.flatnonzero(eligible)[:4]:
            e.rollback(start)
            e.advance(test[u])
            lip = Lip(14.35 * side, side)
            for move in [66, 68, 65, 69, 67]:
                opts = slip_options(e, rng, lip, move, 146, None, False)
                for q, seq, at, mv, k in opts[:1]:
                    if at != rem - t:
                        continue
                    snap = e.checkpoint()
                    e.advance(seq)
                    links = pursue(e, rng, lip, [move], budget=9, limit=5, size=140)
                    e.rollback(snap)
                    if len(links) >= 2:
                        frames = [int(start.last.frame[0]) + rem] + [frame for frame, _, _ in links]
                        tape = np.concatenate([test[u], seq] + [row[2] for row in links])
                        return frames, tape
    e.rollback(start)


def assemble(e, parent, hits, tape):
    parent.restore(e)
    before = e.last.copy()
    trace = e.advance(tape)
    offset = 0
    line = parent
    for i, frame in enumerate(hits):
        end = frame - parent.frame
        section = trace[offset:end]
        z = ev.measure(before, section)[0]
        hit = z[0]["flags"]
        if z.miss.any() or not hit & ev.HIT or z[1].dmg:
            return
        if i == 0:
            if not hit & ev.FIRST:
                return
            first = 6.0 - 0.4 * z.idle.sum() - 0.5 * z.clumsy.sum()
            grade = float(first)
        else:
            if not hit & ev.TRUE or not z[1]["flags"] & ev.EC:
                return
            grade = 3.8
        line = add(line, tape[offset:end], section, z, grade=grade)
        offset = end
        before = trace[end - 1 : end]
    final = trace[offset:]
    z = ev.measure(before, final)[0]
    if z.miss.any() or not z[1]["flags"] & ev.EC:
        return
    return add(line, tape[offset:], final, z, kind="move")


def reprise(e, rng, parent, n=4096):
    parent.restore(e)
    test = e.advance(blank(117))
    ready = np.flatnonzero(np.isin(test.p.action_id[:, 1], [14, 245, 29]))
    open_frames = np.flatnonzero((test.p.hurtbox_state == 0).all(1))
    if not len(open_frames) or not len(ready):
        return
    rem = int(open_frames[0]) + 1
    free = int(ready[0]) + 1
    if rem - free < 29 or test.p.pos_y[free - 1, 1] < 35:
        return
    parent.restore(e)
    for rows in derive(e, rng, rem, free, n=n):
        choice = combine(e, rng, rem, *rows)
        parent.restore(e)
        if choice:
            result = assemble(e, parent, *choice)
            if result:
                return result
            parent.restore(e)
