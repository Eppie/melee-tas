"""Find useful routes while a player is out of play.

One player's last survival attempt is pinned. Only accept edits that preserve
when and how they died. Use spare time to solve an approach for the next stock.
"""

import numpy as np
from geometry import layout
from arena import portable, blank
import events as ev
from paths import add, attach


def other(d, side, opponent, at=0):
    fixed = opponent[at : at + d.shape[1]]
    d[:, : len(fixed), 1 - side] = fixed


def toward_teeter(e, rng, side, opponent, n=4096, frames=57):
    d = blank(n, frames)
    other(d, side, opponent)
    p = d[:, :, side]
    row = np.arange(n)
    direction = 1 if e.now.p[side].pos_x >= 0 else -1
    at = np.arange(frames)[None, :]
    dash = rng.integers(-2, 3, n)[:, None]
    jump = rng.integers(0, 19, n)[:, None] + dash
    start = np.maximum(dash, 0)
    p.main_x[:] = np.where(at < start, 0, direction * 80)
    early = rng.integers(0, 8, n)
    fall = rng.random(n) < 0.21
    p.main_y[:] = np.where((at == early[:, None]) & fall[:, None], -80, 0)
    p.buttons[:] = np.where((at == jump) & ~fall[:, None], 1024, 0)
    turn = rng.integers(0, 7, n)
    p.main_x[:] = np.where(at > (jump + turn[:, None]), rng.integers(-80, 81, n)[:, None], p.main_x)
    p.main_x[p.main_y != 0] = 0
    when = np.maximum(0, jump[:, 0] + rng.integers(4, 25, n))
    angle = np.radians(rng.integers(0, 86, n))
    p.buttons[row, when] = 32
    p.r[row, when] = 255
    p.main_x[row, when] = np.rint(np.sin(angle) * 79.6) * direction
    p.main_y[row, when] = np.rint(-np.cos(angle) * 79.6)
    p.main_x[:] = np.where(
        at > when[:, None], rng.choice([0, 0, 0, 34, 60], n)[:, None] * direction, p.main_x
    )
    p.main_y[:] = np.where(at > when[:, None], 0, p.main_y)
    o, c = e.run(portable(d))
    f = o.p[:, :, side]
    a = f.action_id
    i, j = np.where(
        (a == 245)
        & (np.roll(a, 1, axis=1) != 245)
        & (abs(f.pos_x) > layout(e.now).edge - 0.35)
        & (f.facing == (direction > 0))
    )
    boost = (a[i, j - 1] == 43) & (a[i, j - 2] != 43)
    cost = j - 16 * boost + 3 * (a[i, 0] == 14) + np.sum(a[i] == 236, axis=1)
    for k in np.argsort(cost)[:10]:
        yield d[i[k], : j[k] + 1].copy()


def drop(e, side, opponent):
    """From teeter, turn into the stage, dash for a frame, shield, fast-fall."""
    if e.now.p[side].action_id not in (245, 246):
        return
    count = 18
    d = blank(count, 27)
    other(d, side, opponent)
    p = d[:, :, side]
    p.main_x[:, :2] = -np.sign(e.now.p[side].pos_x) * 80
    p.buttons[:, 2] = 32
    p.r[:, 2] = 255
    row = np.arange(count)
    p.main_y[row, 3 + row % 5] = -80
    p.main_x[row, 2] = np.resize([-80, 0, 80], count)
    o, _ = e.run(portable(d))
    a = o.p.action_id[:, :, side]
    ok = (a[:, 0] == 18) & (a[:, 1] == 20) & (a[:, 2] == 251) & (a == 252).any(1)
    i = np.flatnonzero(ok)
    if not len(i):
        return
    k = i[(a[i] == 252).argmax(1).argmin()]
    return d[k, : (a[k] == 252).argmax() + 1]


def ledgedash(e, side, opponent):
    """Return from the ledge, scoring the remaining invulnerability at the
    first free grounded frame, with no pause after the catch animation."""
    n = 3360
    r = np.arange(n)
    d = blank(n, 42)
    other(d, side, opponent)
    inward = -int(np.sign(e.now.p[side].pos_x))
    p = d[:, :, side]
    at = np.arange(d.shape[1])[None, :]
    release = 5 + (r // 480) % 7
    p.main_x[r, release] = -inward * 80
    jump = release + 1 + (r // 160) % 3
    p.buttons[r, jump] = 1024
    p.main_x[:] = np.where(at >= jump[:, None], inward * 80, p.main_x)
    air = jump + 4 + (r // 8) % 20
    angle = np.deg2rad(4 + (r % 8) * 7)
    if e.now.p[side].char_id==25:
        angle[r%2==0]=0
    p.main_x[r, air] = np.rint(np.cos(angle) * 79.6) * inward
    p.main_y[r, air] = np.rint(-np.sin(angle) * 79.6)
    p.buttons[r, air] = 32
    p.r[r, air] = 255
    p.main_x[at > air[:, None]] = 0
    o, _ = e.run(portable(d))
    q = o.p[:, :, side]
    a = q.action_id
    ready = (a == 14) | (a == 245)
    i = np.flatnonzero((a == 43).any(1) & ready.any(1) & ((a == 253).sum(1) <= 1))
    if not len(i):
        return
    j = ready[i].argmax(1)
    merit = 11 * (q.hurtbox_state[i, j] > 0) - j - 0.22 * abs(q.pos_x[i, j]) + 5 * (a[i, j] == 245)
    k = merit.argmax()
    return d[i[k], : j[k] + 1].copy()


def tdrop(e, rng, ko, winner, attempts=3, size=4096):
    """Look back to the first free frame and redirect an empty KO celebration."""
    parent = ko.parent
    parent.restore(e)
    before = e.last.copy()
    old = e.advance(ko.pads)
    # Redirect the free part of the celebration. Preserve the original
    # strike, drift and L-cancel through the first landing. Starting a
    # neutral rollout during the hit can erase the last trigger edge.
    base = ko.pads.copy()
    free = np.flatnonzero(old.p.action_id[:, winner] == 14)
    if not len(free):
        floor = np.flatnonzero(old.p.on_ground[:, winner])
        if not len(floor):
            return
        base[int(floor[0]) + 1 :, winner] = 0
        parent.restore(e)
        ref = e.advance(base)
        free = np.flatnonzero(ref.p.action_id[:, winner] == 14)
    if not len(free):
        return
    start = int(free[0])
    parent.restore(e)
    e.advance(base[:start])
    origin = e.checkpoint()
    pinned = base[start:, 1 - winner]
    for _ in range(attempts):
        e.rollback(origin)
        for entry in toward_teeter(e, rng, winner, pinned, size):
            e.rollback(origin)
            e.advance(entry)
            fall = drop(e, winner, pinned[len(entry) :])
            if fall is None:
                continue
            e.advance(fall)
            back = ledgedash(e, winner, pinned[len(entry) + len(fall) :])
            if back is None:
                continue
            tape = np.concatenate((base[:start], entry, fall, back))
            if len(tape) <= len(old):
                continue
            parent.restore(e)
            o = e.advance(tape)
            lost = 1 - winner
            if not np.array_equal(o.p[: len(old), lost], old.p[:, lost]):
                continue
            if len(o) != len(tape) or ev.measure(before, o).miss.any():
                continue
            end = attach(e, parent, tape[: len(old)], "KO")
            return attach(e, end, tape[len(old) :], "T-drop")


def staging(e, rng, node, n=768, limit=5, callback=False):
    """Return multiple setups just before respawn. The next search has to book a hit."""
    from proposals import propose, TRANSIT

    node.restore(e)
    present = node.end.p["action_id"] > 13
    if present.all():
        return [node]
    checkpoint = e.checkpoint()
    test = blank(176)
    test.main_y[:, :2] = -80
    neutral = e.advance(test)
    e.rollback(checkpoint)
    available = (neutral.p.action_id[:, ~present] > 13).all(1)
    if not available.any():
        return []
    t = int(np.flatnonzero(available)[0])
    if t == 0:
        return [node]
    if not present.any():
        arrival = attach(e, node, test[:t], "respawn")
        return wake_duel(e, rng, arrival, n=n, width=min(limit, 4), callback=callback) or [arrival]
    j = int(np.argmax(present))
    scripts = propose(rng, n)
    scripts.objective[:, j] = TRANSIT
    d = blank(n, t)
    o, c = e.run(d, stop=1, scripts=scripts)
    z = ev.measure(e.last, o, c)
    p = o.p[:, :, j]
    a = p.action_id
    stage = layout(e.now)
    height = p.pos_y[:, -1]
    if stage.live_floors:
        height = height - (o.left if j == 0 else o.right)[:, -1]
    ready = (p.on_ground[:, -1] > 0) | (
        (abs(p.pos_x[:, -1]) < stage.edge - 1.35) & (height > -3)
    )
    valid = (c == t) & (z.death_at.sum(1) == 0) & (z.miss.sum(1) == 0) & ready
    if not valid.any():
        return []
    turns = ((a[:, 1:-1] == 18) & (a[:, :-2] == 20) & (a[:, 2:] != 18)).sum(1)
    sticky = (
        (a[:, 1:] == 21)
        & (a[:, :-1] == 20)
        & (p.speed_ground_x_self[:, 1:] * (p.facing[:, 1:].astype(int) * 2 - 1) < 0)
    ).sum(1)
    slides = ((a[:, 1:] == 29) & (p.on_ground[:, :-1] > 0)).sum(1)
    ledge = ((a[:, 1:] == 252) & (a[:, :-1] != 252)).sum(1)
    moon = ((a == 20) & (p.speed_ground_x_self * (p.facing.astype(int) * 2 - 1) < -0.15)).sum(1)
    flags = z["flags"][:, j]

    def unique(f):
        return ((flags & f) > 0).astype(float)

    grade = (
        3 * unique(ev.LEDGEDASH)
        + 3 * unique(ev.NIL)
        + 1.8 * unique(ev.TEETER)
        + 4 * unique(ev.WAVE)
    )
    grade += 0.22 * np.minimum(moon, 9) + 1.2 * np.minimum(sticky, 2) + 1.05 * np.minimum(turns, 4)
    # A Charlie walk must go directly from the turnaround into another
    # backdash, moonwalk and one-frame backwards run. Count it just once.
    if not any(b.flags[j] & ev.BOOST for b in node.history):
        grade += 2 * unique(ev.BOOST) + 5 * (z.boost_laps[:, j] >= 2)
    grade += 1.05 * np.minimum(slides, 3) - 0.7 * np.maximum(0, turns - 6)
    grade -= (
        0.7 * z.idle[:, j]
        + 0.45 * z.clumsy[:, j]
        + 0.8 * z.whiff[:, j]
        + np.maximum(ledge - 1, 0) * 3
    )
    grade -= 0.065 * abs(p.pos_x[:, -1]) + 0.06 * abs(height - 28)
    grade += 0.012 * z.travel[:, j] + rng.random(n) * 0.18
    if node.end.p[j].char_id in (14,25):
        direct=((a[:,1:]==43)&np.isin(a[:,:-1],[27,28])&
                (np.abs(d.main_x[:,1:,j])==80)&(d.main_y[:,1:,j]==0)).sum(1)
        grade+=2.7*np.minimum(3,direct)+.035*z.travel[:,j]
        grade-=.6*z.clumsy[:,j]
    grade[~valid] = -np.inf
    options = []
    seen = set()
    for i in np.argsort(-grade):
        if not np.isfinite(grade[i]):
            break
        key = (int(p.pos_x[i, -1] // 13), int(p.pos_y[i, -1] // 11), int(a[i, -1]))
        if key in seen:
            continue
        seen.add(key)
        options.append(add(node, d[i], o[i], z[i], kind="respawn", grade=float(grade[i]) * 0.35))
        if len(options) >= limit:
            break
    return options


def wake_duel(e, rng, arrival, n=1024, width=4, callback=False):
    """Fill concurrent invincibility with escalating clanks. Start damage as
    the shared timer expires. Re-check the timer after each exchange."""
    from proposals import propose, converge
    from explore import pool

    frontier = [arrival]
    for round in range(2):
        choices = []
        for node in frontier:
            node.restore(e)
            size = n if round else max(n, 512)
            s = propose(rng, size)
            converge(rng, e.now, s, 59)
            s.attack[:] = rng.choice([5, 5, 5, 6, 7, 8], s.shape)
            s.delay[:] = rng.integers(22, 56, (size, 1))
            d = blank(size, 61)
            o, c = e.run(d, stop=1, scripts=s)
            z = ev.measure(e.last, o, c)
            flags = z["flags"]
            idx = np.flatnonzero(
                ((flags[:, 0] & flags[:, 1] & ev.CLANK) != 0)
                & (z.miss.sum(1) == 0)
                & (c + node.frame - arrival.frame <= 95)
            )
            if not len(idx):
                continue
            moves = o.p.action_id[idx, c[idx] - 2]
            symmetry = moves[:, 0] == moves[:, 1]
            power = (moves == 60).sum(1)
            pivot = ((flags[idx] & ev.PIVOT) > 0).sum(1)
            grade = (
                2.5
                + 2 * symmetry
                + power * 1.3
                + 2.2 * pivot
                - 0.45 * z.idle[idx].sum(1)
                - 0.075 * c[idx]
            )
            grade -= 2.2 * z.whiff[idx].sum(1) + z.clumsy[idx].sum(1)
            grade += 0.4 * rng.random(len(idx))
            for k in np.argsort(-grade)[:15]:
                i = idx[k]
                line = add(node, d[i, : c[i]], o[i, : c[i]], z[i], grade=float(grade[k]))
                choices.append((line.score, line))
        if not choices:
            break
        frontier = pool(choices, width)
        if round == 0 and callback:
            from reprise import reprise

            # Try a new damage chain where a previous stock had shield
            # pressure. Prioritize recoil that left both over the top platform.
            top = [x for _, x in choices if min(x.beat.y) > 42 and max(x.beat.y) < 43]
            for node in top[:2]:
                result = reprise(e, rng, node, n=max(3072, n * 2))
                if result:
                    return [result]
    # Prefer a clean hit on the first vulnerable frame. Cross-ups, trades
    # and immediate counters get separate opportunities to continue.
    answers = []
    for parent in frontier:
        parent.restore(e)
        checkpoint = e.checkpoint()
        trace = e.advance(blank(165))
        e.rollback(checkpoint)
        vulnerable = np.flatnonzero(
            (trace.p.hurtbox_state == 0).all(1) & (trace.p.action_id > 13).all(1)
        )
        if not len(vulnerable):
            continue
        t = int(vulnerable[0] + 1)
        d = blank(2 * n, t + 19)
        s = propose(rng, len(d))
        converge(rng, e.now, s[:n], t + 19)
        s.delay[:n] = t + rng.integers(-4, 4, (n, 1))
        o, c = e.run(d, stop=1, scripts=s)
        z = ev.measure(e.last, o, c)
        idx = np.flatnonzero((z.dmg.sum(1) > 0) & (z.miss.sum(1) == 0) & (z.clumsy.sum(1) < 10))
        if not len(idx):
            continue
        grade = 0.18 * z.dmg[idx].sum(1) + 5 * (c[idx] == t) - 0.55 * np.abs(c[idx] - t)
        grade += ((z["flags"][idx] & (ev.PIVOT | ev.EC | ev.NIL | ev.WAVE)) != 0).sum(1) * 1.8
        grade -= z.idle[idx].sum(1) * 0.5 + 2 * z.whiff[idx].sum(1)
        for k in np.argsort(-grade)[: width * 2]:
            i = idx[k]
            line = add(parent, d[i, : c[i]], o[i, : c[i]], z[i], grade=float(grade[k]))
            answers.append((line.score, line))
    return pool(answers, width)
