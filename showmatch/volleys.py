"""Follow one thrown egg until it resolves, including changes of ownership."""

from dataclasses import dataclass
import numpy as np
import duels
import events
import proposals as pr
import roster
from arena import blank
from contests import Route


@dataclass
class Flight:
    pads: np.recarray
    owner: int
    spawn: int
    flips: tuple
    value: float


def meet(e, rng, data, s, owner, throw):
    """Sample movement during the flight instead of dropping into the
    generic pilot's attack whenever two fighters are within range.
    Jumping out of reflection can put either fighter back on the floor
    before the next intercept. Leave several plausible grabs in the mix.
    """
    n, length = data.shape[:2]
    initial = e.last.p[0]
    y = e.match.chars.index(14)
    for j in range(2):
        p = initial[j]
        direction = 1 if initial[1 - j].pos_x > p.pos_x else -1
        pads = data[:, :, j]
        if throw and j == owner:
            if p.hitlag or p.hitstun or not p.on_ground:
                continue
            # Probe launch angles and B-charge independently. A throw that
            # fell short of the other player is rarely worth revisiting.
            ix = np.arange(n // 2)
            at = rng.integers(0, 7, len(ix))
            frames = np.arange(length)[None] - at[:, None]
            charge = rng.integers(1, 16, len(ix))
            angle = rng.integers(30, 81, len(ix)) * direction
            pads.buttons[ix] = np.where((frames >= 0) & (frames < charge[:, None]), 512, 0)
            pads.main_y[ix] = np.where(frames == 0, 80, 0)
            pads.main_x[ix] = np.where(
                frames < 0, direction * 80, np.where((frames > 0) & (frames < 26), angle[:, None], 0)
            )
            s.style[ix, j] = -2
            continue
        if throw and (p.hitlag or p.hitstun or not p.on_ground):
            continue
        ix = np.arange(n * (1 if throw else 3) // (2 if throw else 4))
        k = len(ix)
        s.style[ix, j] = -2
        tick = np.arange(length)[None]
        x = rng.choice([0, 25, 34, 45, 55, 62, 80, 80], k) * direction
        start = rng.integers(0, 12 if throw else 4, k)
        reach = rng.integers(1, 24, k)
        # Retreat into a pivot or an incoming dash. Some receivers
        # change speed on the way into shield to change the return angle.
        dash = rng.choice([-80, -80, -55, 0, 0, 80, 80, 80], k) * direction
        if throw:
            start += rng.integers(0, 21, k)
            dash = np.where(np.abs(p.pos_x + dash * 0.27) > 86, -dash, dash)
        pads.main_x[ix] = np.where(
            tick < start[:, None],
            dash[:, None],
            np.where(tick < (start + reach)[:, None], x[:, None], 0),
        )
        takeoff = rng.integers(0, 4, k)
        if throw:
            takeoff += rng.integers(0, 28, k)
        jump = ix[rng.random(k) < (0.85 if j == owner and not throw else 0.39)]
        pads.buttons[jump, takeoff[jump]] = 1024
        if j == y:
            cancel = jump[rng.random(len(jump)) < 0.75]
            second = takeoff[cancel] + rng.integers(6, 10, len(cancel))
            pads.buttons[cancel, second] = 1024
            pads.main_x[cancel, second] = rng.choice([-80, 0, 80], len(cancel))
        else:
            slide = jump[rng.random(len(jump)) < 0.83]
            when = takeoff[slide] + rng.integers(6, 10, len(slide))
            angle = rng.choice([0, 40, 52, 62, 68, 74, 78], len(slide))
            pads.buttons[slide, when] = 32
            pads.r[slide, when] = 140
            pads.main_x[slide, when] = (
                np.where(rng.random(len(slide)) < (0.56 if throw else 0.21), -angle, angle) * direction
            )
            pads.main_y[slide, when] = -np.sqrt(6400 - angle * angle).astype(int)
        grab = ix[rng.random(k) < (0.06 if throw else 0.48)]
        when = rng.integers(1, 21, len(grab))
        if throw:
            when += rng.integers(12, 36, len(grab))
        pads.buttons[grab, when] = 16


def proposals(e, rng, owner, throw, n, length):
    data = blank(n, length)
    s = pr.propose(rng, n)
    receiver = 1 - owner
    s.attack[:, receiver] = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 7, 8], n)
    s.style[:, receiver] = rng.choice(
        [pr.RUN_IN, pr.RUN_IN, pr.JC, pr.PIVOT, pr.STAND, pr.PARRY, pr.CROSS, pr.TURN], n
    )
    s.delay[:, receiver] = rng.integers(0, 11, n)
    if throw:
        s.attack[:, owner] = 11
        s.style[:, owner] = rng.choice([pr.STAND, pr.STAND, pr.STAND, pr.HOP, pr.FULL], n)
        s.delay[:, owner] = rng.integers(0, 8, n)
    pr.aim_for_floor(e, rng, data, s, fraction=0.35)
    meet(e, rng, data, s, owner, throw)
    return data, s


def targets(t, m, flight, receiver):
    """Gather actual hits and crossings close enough for a late shield.
    A successful reflection must still be observed in the item stream.
    """
    player = t.p[:, :, receiver]
    gap = (flight.pos_x - player.pos_x) ** 2 + (flight.pos_y - player.pos_y - 6) ** 2
    mask = (
        (flight.exists != 0)
        & (flight.state == 1)
        & (flight.owner != receiver)
        & (np.arange(t.shape[1])[None] < m[:, None])
        & (player.hitstun == 0)
    )
    idx = np.arange(len(t))
    at = m - 1
    item = flight[idx, at]
    hit = (
        (t.h.kind[idx, at, receiver] == 2)
        & (item.exists != 0)
        & (item.owner == 1 - receiver)
        & np.isin(item.state, [1, 2])
        & (gap[idx, at] < 20**2)
    )
    gap = np.where(mask, gap, np.inf)
    when = gap.argmin(1)
    return np.flatnonzero((gap[idx, when] < 24**2) | hit), np.where(hit, at, when), hit


def reflect(e, rng, source, data, ix, when, hit, *, limit=240):
    """Release an action if necessary, face the threat and power shield.
    Both inputs are replayed from the current root. No rewrites of an
    earlier bounce, even when the item has already changed sides twice.
    """
    j = 1 - source.owner
    if not len(ix):
        return []
    if len(ix) > limit:
        ix = ix[np.argsort(-hit[ix].astype(float) + rng.random(len(ix)))[:limit]]
    parents = np.repeat(ix, 5)
    idx = np.arange(len(parents))
    k = when[parents]
    shield = np.clip(k + 1 - (idx % 5), 0, data.shape[1] - 1)
    # Keep the original path through the approach. Alter only the last
    # movement decision before each prospective intercept.
    release = np.maximum(0, shield - rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 6], len(parents)))
    length = min(data.shape[1], int(k.max()) + 3)
    pads = data[parents, :length].copy().view(np.recarray)
    b = pads[:, :, j]
    frames = np.arange(length)[None]
    b[frames >= release[:, None]] = blank(1)[0, 0]
    turn = np.flatnonzero((release < shield) & (rng.random(len(parents)) < 0.5))
    b.main_x[turn, shield[turn] - 1] = rng.choice([-80, 80], len(turn))
    b.buttons[idx, shield] = 32
    b.r[idx, shield] = 140
    t, m, f = e.run(pads, stop=1, follow=(86, source.spawn))
    prev = np.concatenate([np.full((len(t), 1), source.owner), f.owner[:, :-1]], axis=1)
    flipped = (f.exists > 0) & (f.owner == j) & (prev == source.owner) & (f.state == 1)
    step = flipped.argmax(1)
    here = idx, step
    # A new spawn initially belongs to the thrower. Never count its
    # creation as a reflection.
    ok = (
        flipped.any(1)
        & (step >= shield)
        & (step <= shield + 2)
        & (step < m)
        & (t.h.kind[here].sum(1) == 0)
        & (t.p.action_id[idx, step, j] != 181)
    )
    ok &= duels.clean(e, t, (step + 1).astype(np.int32))
    p = t.p[idx, step, source.owner]
    dx = p.pos_x - f.pos_x[here]
    dy = p.pos_y + 6 - f.pos_y[here]
    vx = f.vel_x[here]
    vy = f.vel_y[here]
    # The next catcher can run. Test when the returning arc first passes
    # within his reachable area, accounting for residual egg throw lag.
    ready = np.where(np.isin(p.action_id, [364, 365]), np.maximum(0, 55 - p.action_frame), 0)
    penalty = np.full(len(p), 1000.0)
    for dt in range(2, 39, 2):
        sep_x = np.maximum(0.0, abs(dx - vx * dt) - 1.6 * np.maximum(0, dt - ready) - 4.0)
        sep_y = np.abs(dy - vy * dt + 0.04 * dt * (dt + 1))
        cost = sep_x + sep_y + np.maximum(0, ready - dt) * 2.0
        penalty = np.minimum(penalty, cost)
    value = (
        1.1 * hit[parents]
        - 0.36 * penalty
        - 0.02 * step
        + 2 * (p.on_ground != 0)
        - 0.11 * abs(dy + 3)
        - 0.8 * (vx * dx < 0)
    )
    keys = [f.pos_x[here] // 4, f.pos_y[here] // 3, p.pos_x // 4, p.pos_y // 3, vx * 3, step // 3]
    options = []
    for i in duels.diverse(ok, value, keys, 8):
        pads_i = duels.clamp(pads[i, : step[i] + 1].copy())
        options.append(
            Flight(
                duels.join(source.pads, pads_i),
                j,
                int(f.spawn_id[i, step[i]]),
                (*source.flips, int(t.frame[i, step[i]])),
                float(value[i]),
            )
        )
    return options


def volley(e, rng, *, n=768, width=4, turns=4, cap=1_200_000, spawn=-1, owner=None, log=None):
    """Explore compatible paths, keeping other attacks alive around the egg.
    No input is chosen by consulting the reference recordings.
    """
    root = e.checkpoint()
    budget = duels.Budget(e, cap)
    y = e.match.chars.index(14)
    live = [Flight(blank(0), y if owner is None else owner, spawn, (), 0.0)]
    finished = []
    try:
        for turn in range(turns + 1):
            next_turn = []
            for source in live:
                e.rollback(root)
                if len(source.pads):
                    e.advance(source.pads)
                throw = source.spawn < 0
                length = 99 if throw else 54
                count = budget.fit(n if not turn else max(96, n // 3), length)
                if count < 32:
                    break
                data, s = proposals(e, rng, source.owner, throw, count, length)
                t, m, f = e.run(data, stop=1, scripts=s, follow=(86, source.spawn))
                j = 1 - source.owner
                ix, when, hit = targets(t, m, f, j)
                z = events.measure(e.last, t, m, threads=e.threads)
                last = m - 1
                rows = np.arange(count)
                prev = np.where(
                    last == 0, e.last.p.action_id[0, j], t.p.action_id[rows, np.maximum(0, last - 1), j]
                )
                clean = ((z.miss == 0) & (z.death_at == 0) & (z.halo == 0)).all(1)
                grabbed = np.isin(prev, [212, 214])
                swinging = ((prev >= 44) & (prev <= 69)) | grabbed
                termination = hit & clean & (f.owner[rows, last] == source.owner)
                grade = (
                    2 * swinging
                    + 3 * grabbed
                    + np.minimum(4, turn) * 3.0
                    - 0.085 * m
                    - 0.3 * z.idle.sum(1)
                    - z.clumsy.sum(1)
                    - 1.2 * z.whiff.sum(1)
                )
                if turn:
                    for i in duels.diverse(termination, grade, [prev, m // 3], 4):
                        meta = dict(
                            spawn=int(f.spawn_id[i, last[i]]),
                            bounces=list(source.flips),
                            hit=int(t.frame[i, last[i]]),
                            victim=j,
                            interrupted=int(prev[i]),
                            damage=round(float(z.dmg[i, j]), 2),
                            active=bool(swinging[i]),
                            range=round(
                                float(
                                    np.hypot(
                                        t.p.pos_x[i, -1, j] - t.p.pos_x[i, -1, 1 - j],
                                        t.p.pos_y[i, -1, j] - t.p.pos_y[i, -1, 1 - j],
                                    )
                                ),
                                2,
                            ),
                        )
                        finished.append(
                            Route(
                                duels.join(source.pads, duels.clamp(data[i, : m[i]].copy())),
                                float(grade[i]),
                                "egg",
                                meta,
                            )
                        )
                if turn < turns:
                    size = budget.fit(200, 5 * length)
                    if size:
                        next_turn += reflect(e, rng, source, data, ix, when, hit, limit=size)
                budget.note(
                    "flight",
                    round=turn,
                    close=len(ix),
                    hits=int(termination.sum()),
                    returns=len(next_turn),
                )
            if not next_turn:
                break
            live = sorted(next_turn, key=lambda s: -s.value)[:width]
    finally:
        e.rollback(root)
    if log is not None:
        log.extend(budget.log)
    return sorted(finished, key=lambda opt: -opt.value)


def challenge(e, options, work, *, count=14, depth=3):
    """Press a real challenge during the last return. Allow a chase into
    a grab only when moving toward the other player and facing them.
    Identify the same egg again after changing the approach.
    """
    trials = []
    origins = []
    for route in options[:count]:
        info = route.proof
        if len(info["bounces"]) < depth or info["range"] > 35:
            continue
        victim = info["victim"]
        length = len(route.rows)
        # An earlier press may affect every later shield. Replay the full
        # sequence before crediting even one of the bounces.
        for age in range(2, 21):
            for dash in (0, 1, -1):
                if age + 3 >= length:
                    continue
                trials.append(route.rows.copy())
                origins.append((victim, length - age, dash, info["spawn"], len(info["bounces"])))
    if not origins:
        return []
    horizon = max(map(len, trials))
    n = work.fit(len(trials), horizon)
    if n < 2:
        return []
    data = blank(n, horizon)
    length = np.asarray([len(a) for a in trials[:n]])
    j, start, dir_, item, turns = np.asarray(origins[:n]).T
    i = np.arange(n)
    for b in i:
        data[b, : length[b]] = trials[b]
    mask = np.arange(horizon)[None, :] >= start[:, None]
    q = data[i, :, j].copy()
    q[mask] = blank(1)[0, 0]
    q.buttons[i, start] = 16
    q.main_x[i, start - 1] = np.where(dir_ == 0, q.main_x[i, start - 1], 80 * dir_)
    data[i, :, j] = q
    t, m, f = e.run(data, follow=(86, -1))
    radius = np.arange(horizon)[None, :] <= length[:, None] + 1
    # Require a fresh return, no change to the identity of the item,
    # and the grab still live on the very frame before the interruption.
    impact = (
        (t.h.kind[i, :, j] == 2)
        & (f.exists > 0)
        & (f.spawn_id == item[:, None])
        & (f.owner != j[:, None])
        & radius
        & (np.arange(horizon)[None, :] > start[:, None])
    )
    at = impact.argmax(1)
    u = np.maximum(0, at - 1)
    prev = t.p[i, u, j]
    dx = t.p.pos_x[i, u, 1 - j] - prev.pos_x
    dy = t.p.pos_y[i, u, 1 - j] - prev.pos_y
    flips = (
        (f.owner[:, 1:] != f.owner[:, :-1])
        & (f.exists[:, 1:] > 0)
        & (f.exists[:, :-1] > 0)
        & (f.spawn_id[:, 1:] == item[:, None])
        & (f.spawn_id[:, :-1] == item[:, None])
        & (np.arange(1, horizon)[None, :] <= at[:, None])
    )
    ok = (
        impact.any(1)
        & np.isin(prev.action_id, [212, 214])
        & (np.where(prev.facing, 1, -1) * dx > 0)
        & (abs(dy) < 13)
        & (abs(dx) < 20)
        & (flips.sum(1) >= turns)
        & duels.clean(e, t, (at + 1).astype(np.int32))
    )
    results = []
    score = 3 * turns + 5 - 0.36 * abs(abs(dx) - 7) - 0.15 * abs(dy) - 0.1 * abs(at - start - 6)
    for b in duels.diverse(ok, score, [at, start, turns, dx // 3], 6):
        proof = dict(
            spawn=int(item[b]),
            bounces=t.frame[b, 1:][flips[b]].astype(int).tolist(),
            hit=int(t.frame[b, at[b]]),
            victim=int(j[b]),
            interrupted=int(prev.action_id[b]),
            damage=round(float(t.p.percent[b, at[b], j[b]] - prev.percent[b]), 2),
            active=True,
            range=round(float(np.hypot(dx[b], dy[b])), 2),
        )
        results.append(Route(data[b, : at[b] + 1].copy(), float(score[b]), "egg", proof))
    return results


def exchange(e, rng, work, *, n=1672, width=7, tries=4):
    """Keep short interceptions as independent fallbacks when the ball
    dies out or the defense can no longer reverse the trajectory.
    """
    found = []
    for _ in range(tries):
        if not work.fit(1, 90000):
            break
        options = volley(e, rng, n=n, width=width, turns=5, cap=min(work.cap - work.used, 2450000))
        answers = challenge(e, options, work, count=25)
        found.extend(answers)
        found.extend(options[:10])
        work.note(
            "returns",
            options=len(options),
            contested=len(answers),
            most=max((len(o.proof["bounces"]) for o in options), default=0),
        )
        if any(
            len(o.proof["bounces"]) >= 4
            and o.proof["interrupted"] in (212, 214)
            and o.proof["range"] <= 21
            for o in found
        ):
            break
    refine(e, rng, found, work)
    return sorted(found, key=lambda r: -(r.value + len(r.proof["bounces"])))


def first_return(e, rng, opt, work, *, size=1536):
    """Replace idle time and empty swings on the way to the first catch.
    Keep the throw, all changes of owner and the final interruption intact.
    Compare with both the incoming proposal and an unmoving receiver.
    """
    victim = opt.proof["victim"]
    info = opt.proof
    length = len(opt.rows)
    j = 1 - e.match.chars.index(14)
    n = work.fit(size, length)
    if n < 16:
        return opt
    contact = info["bounces"][0] - int(e.now.frame) - 1
    # Only touch the first approach, through the frame before shield.
    if contact < 17 or contact >= length:
        return opt
    pressed = np.flatnonzero((opt.rows.buttons[: contact + 1, j] & 96) != 0)
    if not len(pressed) or contact - pressed[-1] > 3:
        return opt
    until = int(pressed[-1])
    i = np.arange(n)
    pads = np.repeat(opt.rows[None], n, axis=0).view(np.recarray)
    trial = pads[:, :until, j]
    trial[:] = blank(1)[0, 0]
    # Short hop across the arc then reverse drift on the way down,
    # or angle a waveland to meet the egg. Also try dash reversals.
    direction = 1 if e.last.p.pos_x[0, j] < e.last.p.pos_x[0, 1 - j] else -1
    start = rng.integers(0, min(18, until - 8), n)
    jump = i[rng.random(n) < 0.78]
    slide = jump[rng.random(len(jump)) < 0.55]
    first = rng.choice([0, 0, -80, 80, 80, 80, -50, 40], n) * direction
    second = rng.choice([-80, -80, -80, 0, 0, 80, 80, -50, 40], n) * direction
    change = rng.integers(start + 5, until, n)
    third = rng.choice([-80, 80, 0, 40, -30, 0, 80, 0], n) * direction
    close = rng.integers(change, until + 1, n)
    tick = np.arange(until)[None]
    trial.main_x = np.where(
        tick < change[:, None],
        first[:, None],
        np.where(tick < close[:, None], second[:, None], third[:, None]),
    )
    trial.buttons[jump, start[jump]] = 1024
    ff = jump[(start[jump] + 24 < until) & (rng.random(len(jump)) < 0.62)]
    trial.main_y[ff, rng.integers(start[ff] + 22, until, len(ff))] = -80
    slide = slide[start[slide] + 10 < until]
    wd = start[slide] + rng.integers(4, 10, len(slide))
    angle = rng.integers(-78, 79, len(slide))
    trial.buttons[slide, wd] = 32
    trial.r[slide, wd] = 140
    trial.main_x[slide, wd] = angle
    trial.main_y[slide, wd] = -np.sqrt(6400 - angle * angle).astype(int)
    pads[0] = opt.rows
    trial[1] = blank(1)[0, 0]
    pads = duels.clamp(pads)
    t, m, f = e.run(pads, follow=(86, -1))
    z = events.measure(e.last, t, m, threads=e.threads)
    lasts = (f.spawn_id == info["spawn"]) & (f.exists > 0)
    flips = lasts[:, 1:] & lasts[:, :-1] & (f.owner[:, 1:] != f.owner[:, :-1])
    caught = flips[:, contact - 1]
    prev = t.p[:, -2, victim]
    dx = (t.p.pos_x[:, -2, 1 - victim] - prev.pos_x) * np.where(prev.facing, 1, -1)
    dy = t.p.pos_y[:, -2, 1 - victim] - prev.pos_y
    ok = (
        caught
        & (m == length)
        & (t.h.kind[:, :-1] == 0).all((1, 2))
        & lasts[:, -1]
        & (t.h.kind[:, -1, victim] == 2)
        & (f.owner[:, -1] == 1 - victim)
        & (prev.action_id == info["interrupted"])
        & (dx > 0)
        & (dx < 20)
        & (abs(dy) < 13)
        & (flips == flips[:1]).all(1)
        & ((z.miss == 0) & (z.halo == 0) & (z.death_at == 0)).all(1)
    )
    if not ok[0]:
        return opt
    damage = z.dmg[:, victim].copy()
    z = events.measure(e.last, t, np.full(n, until, np.int32), threads=e.threads)
    a = t.p.action_id[:, :until, j]
    idle = (a == 14).sum(1)
    # Only compare approaches with no earlier body hit. The ordinary
    # detector defers a miss until the next attack, often after the catch.
    changed = np.diff(a, axis=1, prepend=int(e.last.p.action_id[0, j])) != 0
    swings = (changed & ((44 <= a) & (a <= 69) | np.isin(a, [212, 214]))).sum(1)
    distance = abs(np.diff(t.p.pos_x[:, :until, j], axis=1)).sum(1)
    cost = idle + 6 * swings + z.clumsy[:, j]
    better = ok & (cost < cost[0]) & (swings <= swings[0]) & (z.clumsy[:, j] <= z.clumsy[0, j])
    if not better.any():
        return opt
    value = 0.05 * np.minimum(distance, 40) - 0.24 * cost
    ix = int(np.argmax(np.where(better, value, -np.inf)))
    entry = dict(
        port=j,
        until=int(e.now.frame) + until,
        idle_before=int(idle[0]),
        idle=int(idle[ix]),
        swings_before=int(swings[0]),
        swings=int(swings[ix]),
        caught_without_move=bool(caught[1]),
    )
    proof = dict(
        info,
        approach=entry,
        interrupted=int(prev.action_id[ix]),
        range=round(float(np.hypot(dx[ix], dy[ix])), 2),
        damage=round(float(damage[ix]), 2),
    )
    work.note("catch", tested=n, improved=int(better.sum()), **entry)
    return Route(pads[ix].copy(), opt.value + min(4.0, float(value[ix] - value[0])), opt.reason, proof)


def late_grab(e, rng, opt, work, *, size=2048):
    """Does one frame of grab timing decide an exchange?
    Begin at the penultimate return. Edit both approaches. Keep only pairs
    where Z one frame sooner captures the other player one frame before
    the same returning egg would have interrupted the grab.
    """
    root = e.checkpoint()
    try:
        return _late_grab(e, rng, opt, work, size)
    finally:
        e.rollback(root)


def _late_grab(e, rng, opt, work, size):
    info = opt.proof
    if len(info["bounces"]) < 2:
        return
    j = info["victim"]
    start = info["bounces"][-2] - int(e.now.frame)
    until = info["bounces"][-1] - int(e.now.frame) - start
    if start < 1 or until < 2 or start + until >= len(opt.rows):
        return
    e.advance(opt.rows[:start])
    # Reset both players after their last reflection and close the distance.
    t0 = int(e.now.frame)
    horizon = min(65, max(35, until + 16, len(opt.rows) - start + 3))
    if until + 9 >= horizon:
        return
    if not work.fit(1, horizon):
        return
    # The blast can reach a fighter before the original interruption.
    # Measure its onset, then align a share of the grabs with that moment.
    original = opt.rows[start : start + horizon]
    _, _, flight = e.run(original[None], follow=(86, info["spawn"]))
    burst = np.flatnonzero(
        (flight.exists[0] > 0) & (flight.state[0] == 2) & (np.arange(len(original)) >= until)
    )
    n = work.fit(size, 2 * horizon)
    if n < 32:
        return
    i = np.arange(n)
    a = blank(n, horizon)
    a[:, :until, 1 - j] = opt.rows[start : start + until, 1 - j]
    q = a[:, :, j]
    direct = 1 if e.last.p.pos_x[0, j] < e.last.p.pos_x[0, 1 - j] else -1
    tick = np.arange(horizon)[None]
    press = rng.integers(max(2, until - 7), horizon - 3, n)
    if len(burst):
        first = int(roster.attributes(e.match.chars[j])[11])
        aim = int(burst[0]) - first + 1
        offsets = rng.choice([0, 0, 0, 0, -2, -1, 1], n // 2)
        press[: len(offsets)] = np.clip(aim + offsets, 2, horizon - 4)
    b = rng.choice([0, 1, 2, 3, 4], n)
    step = np.maximum(press - rng.choice([1, 3, 5, 7, 9, 12, 15, 20], n), 1)
    q.main_x[:] = np.where((tick >= step[:, None]) & (tick < press[:, None]), 80 * direct, 0)
    hop = i[b < 3]
    q.buttons[hop, 0] = 1024
    wd = rng.integers(6, 10, len(hop))
    angle = rng.integers(-78, 79, len(hop)) * direct
    q.main_x[hop, wd] = angle
    q.main_y[hop, wd] = -np.sqrt(6400 - angle * angle).astype(int)
    q.r[hop, wd] = 140
    q.buttons[hop, wd] = 32
    q.buttons[i, press] = 16
    # Vary the other fighter's escape after the final shield.
    q2 = a[:, until:, 1 - j]
    escape = rng.choice([0, 0, 1, 2, 3, 4, 5], n)
    change = rng.integers(1, 13, n)
    x = rng.choice([0, -80, 80, 40, -40, -60, 60], n)
    q2.main_x[:] = np.where(tick[:, : horizon - until] < change[:, None], 0, x[:, None])
    # Compete for the space directly over the grab. Try different heights
    # and times for the airborne reply, including double-jump cancels.
    climb = i[escape <= 4]
    jump = rng.integers(0, 5, len(climb))
    q2.buttons[climb, jump] = 1024
    second = np.minimum(jump + rng.integers(6, 14, len(climb)), horizon - until - 2)
    q2.buttons[climb, second] = 1024
    aerial = np.minimum(second + rng.integers(1, 6, len(climb)), horizon - until - 1)
    q2.buttons[climb, aerial] = 256
    q2.main_y[climb, aerial] = rng.choice([-80, 0, 80, 80], len(climb))
    q2.main_x[climb, second] = rng.choice([-80, 0, 80], len(climb))
    q2.main_x[climb, jump + 2] = rng.choice([-80, 0, 80], len(climb))
    same = i[escape == 5]
    end = min(len(opt.rows) - start, horizon)
    a[same, until:end, 1 - j] = opt.rows[start + until : start + end, 1 - j]
    a = duels.clamp(a)
    t, m, f = e.run(a, stop=1, follow=(86, info["spawn"]))
    u = m - 1
    p = t.p
    impact = (
        (t.h.kind[i, u, j] == 2)
        & (f.exists[i, u] > 0)
        & (f.spawn_id[i, u] == info["spawn"])
        & (f.owner[i, u] == 1 - j)
    )
    at = np.maximum(0, u - 1)
    p0 = p[i, at, j]
    dx = (p.pos_x[i, at, 1 - j] - p0.pos_x) * np.where(p0.facing, 1, -1)
    dy = p.pos_y[i, at, 1 - j] - p0.pos_y
    ok = (
        impact
        & (u > until)
        & (f.owner[:, until - 1] == 1 - j)
        & (f.owner[:, until - 2] == j)
        & (f.state[:, until - 1] == 1)
        & (f.exists[:, until - 2 : until] > 0).all(1)
        & np.isin(p0.action_id, [212, 214])
        & (dx > 0)
        & (dx < 20)
        & (abs(dy) < 13)
        & duels.clean(e, t, m)
    )
    during = np.arange(horizon)[None, :] < u[:, None]
    expected = np.where(tick < until - 1, j, 1 - j)
    ok &= ((~during) | ((f.owner == expected) & (f.exists > 0))).all(1)
    ok &= (press < u) & (a.buttons[i, press - 1, j] == 0)
    candidates = np.flatnonzero(ok)
    if not len(candidates):
        return
    other = a[candidates].copy().view(np.recarray)
    b = np.arange(len(candidates))
    now = press[candidates]
    other.buttons[b, now, j] = 0
    other.buttons[b, now - 1, j] = 16
    alt, count, g = e.run(other, stop=1, follow=(86, info["spawn"]))
    captured = (
        np.isin(alt.p.action_id[:, -1, 1 - j], [223, 226])
        & np.isin(alt.p.action_id[:, -1, j], [213, 215])
        & (count == m[candidates] - 1)
        & (count > until)
        & (count > now)
        & (g.owner[:, until - 1] == 1 - j)
        & (g.exists[:, until - 1] > 0)
        & ((tick >= count[:, None]) | ((g.owner == expected) & (g.exists > 0))).all(1)
    )
    candidates = candidates[captured]
    # A grab broken by an item can floor the other fighter on the next
    # frame. Test both releases before preferring a timing boundary.
    ncheck = work.fit(len(candidates), 2 * (horizon + 16))
    if not ncheck:
        return
    candidates = candidates[:ncheck]
    depths = m[candidates]
    pair = blank(2 * ncheck, int(depths.max()) + 16)
    for row, (idx, length) in enumerate(zip(candidates, depths)):
        pair[2 * row : 2 * row + 2, :length] = a[idx, :length]
        pair.buttons[2 * row + 1, press[idx], j] = 0
        pair.buttons[2 * row + 1, press[idx] - 1, j] = 16
    after, steps = e.run(pair)
    clean = duels.clean(e, after, np.minimum(steps, np.repeat(depths + 16, 2))).reshape(-1, 2)
    paired = clean.all(1)
    candidates = candidates[paired if paired.any() else clean[:, 0]]
    if not len(candidates):
        return
    z = events.measure(e.last, t, m, threads=e.threads)
    score = (
        -0.24 * abs(dx - 7)
        - 0.32 * abs(dy)
        - 0.36 * z.idle.sum(1)
        - 0.15 * z.clumsy.sum(1)
        - z.whiff.sum(1)
        - 0.04 * u
    )
    best = int(candidates[np.argmax(score[candidates])])
    hit = int(t.frame[best, u[best]])
    proof = dict(
        info,
        hit=hit,
        active=True,
        interrupted=int(p0.action_id[best]),
        damage=round(float(z.dmg[best, j]), 2),
        range=round(float(np.hypot(dx[best], dy[best])), 2),
        grab_timing=dict(port=j, press=t0 + 1 + int(press[best]), earlier_catch=hit - 1),
        both_clean=bool(paired.any()),
    )
    work.note(
        "grab timing",
        tested=n,
        saved=len(candidates),
        both_clean=proof["both_clean"],
        **proof["grab_timing"],
    )
    return Route(
        duels.join(opt.rows[:start], a[best, : m[best]]),
        max(opt.value + 1.0, 6 + 3 * len(info["bounces"]) + float(score[best])),
        "egg",
        proof,
    )


def refine(e, rng, found, work, *, fast=False):
    """Reserve the expensive approach search for an actual rally."""
    if not work.fit(1, 10000):
        return found
    contested = [r for r in found if len(r.proof["bounces"]) >= 2 and r.proof["range"] <= 35]
    if not contested:
        return found
    target = max(
        contested,
        key=lambda r: (
            len(r.proof["bounces"]),
            r.proof["interrupted"] in (212, 214),
            r.proof["active"],
            r.value,
        ),
    )
    adjusted = target
    if target.proof["interrupted"] in (212, 214):
        # Leave half of any small remaining budget for the grab itself.
        size = min(192 if fast else 1792, work.fit(3584, len(target.rows)) // 2)
        adjusted = first_return(e, rng, target, work, size=size)
    paired = late_grab(e, rng, adjusted, work, size=448 if fast else 2304)
    if paired is not None:
        found.insert(0, paired)
    if adjusted is not target:
        found[next(i for i, r in enumerate(found) if r is target)] = adjusted
    return found
