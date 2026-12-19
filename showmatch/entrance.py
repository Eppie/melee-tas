"""Find simultaneous approaches to a useful part of a platform."""

import numpy as np
from arena import portable, blank
from platforms import Lip


def drifts(rng, n, length, side):
    data = blank(n, length)
    p = data[:, :, side]
    row = np.arange(n)
    t = np.arange(length)[None, :]
    direction = 1 - 2 * side
    jump = rng.integers(0, 12, n)
    p.main_x[:] = direction * 80
    p.buttons[((t - jump[:, None]) >= 0) & ((t - jump[:, None]) < 7)] = 1024
    p.main_x[:] = np.where(
        t < (jump + rng.integers(-1, 16, n))[:, None],
        direction * 80,
        rng.choice([80, -80, 0, 0, 40, -55], n)[:, None],
    )
    p.main_x[:] = np.where(
        t < (jump + rng.integers(14, 24, n))[:, None], p.main_x, rng.integers(-80, 81, n)[:, None]
    )
    # Late double jump permits no-impact lands when the other fighter is slipping.
    dj = rng.random(n) < (0.12 if side else 0.32)
    second = jump + rng.integers(8, 22, n)
    p.buttons[row[dj], second[dj]] = 1024
    angle = np.radians(rng.integers(10, 75, n))
    when = jump + rng.integers(15, 30, n)
    if side == 0:
        use = rng.random(n) < 0.62
        ux = rng.choice([1, -1], n)
    else:
        use = rng.random(n) < 0.94
        ux = np.ones(n)
    p.buttons[row[use], when[use]] = 32
    p.r[row[use], when[use]] = 255
    p.main_x[row[use], when[use]] = np.rint(np.sin(angle[use]) * 79.65) * ux[use]
    p.main_y[row[use], when[use]] = np.rint(-np.cos(angle[use]) * 79.65)
    p.main_x[(t > when[:, None]) & use[:, None]] = 0
    p.main_y[(t >= when[:, None]) & (~use[:, None])] = -80
    return data


def arrivals(e, rng, batches=2, size=4096):
    sources = []
    targets = []
    for side in [0, 1]:
        for b in range(batches):
            data = drifts(rng, size, 66, side)
            o, _ = e.run(portable(data))
            p = o.p[:, :, side]
            if side:
                eligible = (
                    (p.action_id[:, 1:] == 29)
                    & (p.on_ground[:, :-1] == 1)
                    & (abs(p.pos_y[:, 1:] - 42.75) < 0.01)
                )
                x = p.pos_x[:, 1:]
                v = p.speed_air_x_self[:, 1:]
                eligible &= (
                    (x >= 14.34) & (x < 14.455) & (v < 0.128) & (v >= 0) & (p.facing[:, 1:] == 0)
                )
                for i, f in zip(*np.where(eligible)):
                    sources.append(
                        (
                            float(v[i, f]) + (float(x[i, f]) - 14.35),
                            int(f + 2),
                            data[i, :, side].copy(),
                        )
                    )
            else:
                ready = (
                    (p.action_id == 14)
                    & (abs(p.pos_y - 42.75) < 0.01)
                    & (p.pos_x >= -12)
                    & (p.pos_x <= 2)
                )
                first = ready & ~np.pad(ready[:, :-1], ((0, 0), (1, 0)))
                for i, j in zip(*np.where(first)):
                    score = abs(p.pos_x[i, j] + 6) + 4 * abs(p.speed_ground_x_self[i, j])
                    if p.action_id[i, j - 1] in (25, 26, 27, 28, 29):
                        score -= 5
                    targets.append((float(score), int(j + 1), data[i, :, side].copy()))
    combos = []
    for penalty, at, p2 in sorted(sources, key=lambda a: a[:2]):
        if at > 58:
            continue
        matches = [
            (score + 2 * (at + 4 - landing), landing, line)
            for score, landing, line in targets
            if at - 7 <= landing <= at + 4
        ]
        for score, landing, p1 in sorted(matches, key=lambda a: a[:2])[:2]:
            d = blank(at)
            d[:, 1] = p2[:at]
            d[: min(at, landing), 0] = p1[: min(at, landing)]
            combos.append((score + 90 * penalty + at * 0.5, d, p1[at:landing]))
    return sorted(combos, key=lambda a: a[0])


def skip_across(e, rng, n=3072, horizon=62):
    """Double jump into a waveland. Find immediate cancels on a different lip."""
    d = blank(n, horizon)
    row = np.arange(n)
    sign = -1 if e.now.p[1].pos_x > 0 else 1
    p = d[:, :, 1]
    t = np.arange(horizon)[None, :]
    dj = rng.integers(0, 10, n)
    p.main_x[:] = sign * 80
    p.main_x[t < dj[:, None]] = np.broadcast_to(rng.choice([-80, 0, 80], n)[:, None], (n, horizon))[
        t < dj[:, None]
    ]
    p.buttons[row, dj] = 1024
    fall = rng.random(n) < 0.22
    at = dj + rng.integers(2, 40, n)
    angle = np.deg2rad(rng.integers(0, 79, n))
    p.main_x[row, at] = np.rint(np.sin(angle) * 79.6) * sign
    p.main_y[row, at] = np.rint(-np.cos(angle) * 79.6)
    p.buttons[row, at] = 32
    p.r[row, at] = 255
    p.main_x[t > at[:, None]] = 0
    p.main_y[t < dj[:, None]] = np.where((t < dj[:, None]) & fall[:, None], -80, 0)[t < dj[:, None]]
    o, _ = e.run(portable(d))
    return d, o.p[:, :, 1]


def turn_back(e, rng, frames, n=4096):
    """Exit teeter, turn and waveland back across the platform, a given time later."""
    d = blank(n, frames)
    row = np.arange(n)
    p = d[:, :, 1]
    t = np.arange(frames)[None, :]
    start = np.sign(e.now.p[1].pos_x)
    dash = rng.integers(0, 9, n)
    jump = dash + rng.integers(1, 10, n)
    when = np.minimum(jump + rng.integers(5, 20, n), frames - 2)
    p.main_x[:] = -80 * start
    p.main_x[t < dash[:, None]] = 0
    p.buttons[(t >= jump[:, None]) & (t < (jump + 4)[:, None])] = 1024
    p.buttons[(t >= jump[:, None] + 4) & (t < when[:, None])] = np.broadcast_to(
        rng.choice([0, 1024], n)[:, None], (n, frames)
    )[(t >= jump[:, None] + 4) & (t < when[:, None])]
    p.main_x[:] = np.where(t >= (jump + 3)[:, None], rng.integers(-80, 81, n)[:, None], p.main_x)
    angle = np.radians(rng.uniform(20, 77, n))
    p.buttons[row, when] = 32
    p.r[row, when] = 255
    p.main_x[row, when] = np.rint(np.sin(angle) * 79.6) * start
    p.main_y[row, when] = np.rint(-np.cos(angle) * 79.6)
    p.main_x[t > when[:, None]] = 0
    return d


def encore(e, rng, rounds=6, size=4096):
    from platforms import slip_options

    start = e.checkpoint()
    clock = int(e.now.frame)
    wait = e.advance(blank(155))
    e.rollback(start)
    vulnerable = np.flatnonzero(wait.p[:, 0].hurtbox_state == 0)
    if not len(vulnerable):
        return
    rem = int(vulnerable[0]) + 1
    d, m = skip_across(e, rng, 2 * size)
    a = m.action_id
    i, j = np.where(
        (a[:, :-1] == 43)
        & (np.roll(a, 1, axis=1)[:, :-1] == 236)
        & (a[:, 1:] == 245)
        & (m.pos_x[:, 1:] < -14.2)
    )
    ordered = np.argsort(abs(rem - 45 - j) + rng.random(len(j)) * 3)
    for attempt in range(rounds):
        if not len(i):
            break
        k = ordered[attempt % len(i)]
        step = d[i[k], : j[k] + 2]
        e.rollback(start)
        e.advance(step)
        left = rem - len(step)
        if left < 24:
            continue
        d2 = turn_back(e, rng, left, size)
        o, _ = e.run(portable(d2))
        p = o.p[:, :, 1]
        ii, jj = np.where(
            (p.on_ground[:, :-1] > 0)
            & (p.action_id[:, 1:] == 29)
            & (p.pos_x[:, 1:] <= -14.34)
            & (p.pos_y[:, 1:] > 42.749)
            & (p.speed_air_x_self[:, 1:] > -0.122)
        )
        options = []
        for u, y in zip(ii, jj):
            when = left - y - 2
            if not 4 <= when <= 9:
                continue
            s = p[u, y + 1]
            if s.pos_x < -14.44:
                continue
            slack = np.argmax(d2[u, :, 1].main_x != 0)
            options.append((float(slack + abs(s.speed_air_x_self) * 70 + abs(when - 5)), u, y + 2))
        end = e.checkpoint()
        for _, u, at in sorted(options):
            e.rollback(end)
            e.advance(d2[u, :at])
            lip = Lip(-14.35, -1)
            for move in [66, 68, 65, 69, 67]:
                possible = slip_options(e, rng, lip, move, 192, None, False)
                for score, seq, hit, _, _ in possible:
                    if at + hit != left:
                        continue
                    yield (np.concatenate((step, d2[u, :at], seq)), clock + rem, move, lip)
        e.rollback(start)


def aerial_start(e, rng, first, power):
    """Try immediate damage on the right lip rather than a shield setup."""
    from platforms import slip_options, pursue

    lip = Lip(14.35, 1)
    start = e.checkpoint()
    best = None
    for move in (66, 68, 65, 69):
        e.rollback(start)
        for _, tape, at, _, _ in slip_options(e, rng, lip, move, 320, first, False)[:2]:
            e.rollback(start)
            hit = int(e.now.frame) + at
            e.advance(tape)
            links = pursue(e, rng, lip, [move], budget=10 * power, limit=5, size=192)
            contacts = [(hit, move)] + [(f, m) for f, m, _ in links]
            score = 2 * len(set(m for f, m in contacts)) + len(contacts)
            if not best or score > best[0]:
                best = (score, np.concatenate([tape] + [q[2] for q in links]), contacts)
            if score >= 12:
                return best
    return best


def opening(e, rng, power=1, mode="pressure"):
    """A reusable opportunity at game start on Fountain, solved from the live seed."""
    from platforms import shield_chain, pursue

    e.reset()
    ready = blank(111)
    e.advance(ready)
    saved = e.checkpoint()
    best = None
    for _ in range(3):
        e.rollback(saved)
        for _, entry, first in arrivals(e, rng)[: 4 * power]:
            e.rollback(saved)
            e.advance(entry)
            if mode == "aerial":
                option = aerial_start(e, rng, first, power)
                if option:
                    value, attack, points = option
                    if not best or value > best[0]:
                        best = (value, np.concatenate([ready, entry, attack]), [], points)
                    if value >= 11:
                        break
                continue
            chain = shield_chain(e, rng, Lip(14.35, 1), first, tries=26)
            if not chain:
                continue
            pre = np.concatenate([ready, entry] + [row[2] for row in chain])
            points = [(f, m) for f, m, _ in chain]
            held = e.checkpoint()
            for j, (cross, hit, move, lip) in enumerate(encore(e, rng, rounds=8)):
                checkpoint = e.checkpoint()
                e.rollback(held)
                e.advance(cross)
                links = pursue(e, rng, lip, [move], budget=12 * power, limit=5, size=192)
                e.rollback(checkpoint)
                finish = [(hit, move)] + [(f, m) for f, m, _ in links]
                score = 2 * len(set(m for f, m in finish)) + len(finish)
                if not best or score > best[0]:
                    best = (
                        score,
                        np.concatenate([pre, cross] + [q[2] for q in links]),
                        points,
                        finish,
                    )
                if score >= 13 or j >= 5 * power:
                    break
            if best and best[0] >= min(12, 7 + power * 2):
                break
        if best:
            break
    if best:
        _, tape, points, finish = best
        e.restart(tape)
        return tape, points, finish
    e.rollback(saved)
    return ready, [], []
