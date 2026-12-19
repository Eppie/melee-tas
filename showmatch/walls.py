"""Probe a stage face, pair tech timings and search the ensuing counterattack."""

import numpy as np

from arena import blank
import duels
from contests import Route


def fall(e, rng, n, length):
    """Vary inward and downward SDI separately from the launch angle.
    Cross multiple surface heights. Start the actual tech lockout from
    a measured launch tick, and attempt the jump through the crossing.
    """
    pads = blank(n, length)
    frames = np.arange(length)[None]
    rows = np.arange(n)
    for j, p in enumerate(e.last.p[0]):
        side = 1 if p.pos_x > 0 else -1
        lag = int(p.hitlag)
        if lag < 2 or lag + 2 >= length:
            continue
        q = pads[:, :, j]
        count = rng.integers(0, (lag + 2) // 2, n)
        count[: n // 2] = (lag - 1) // 2
        pulse = (frames % 2 == 0) & (frames < 2 * count[:, None])
        # Choose a mean SDI direction, with enough variation to cover
        # adjacent positions rather than a handful of exact diagonals.
        ratio = rng.uniform(-0.28, 1.15, n)
        target = (abs(p.pos_x) - duels.edge(e) - 5) / np.maximum(1, 5.6 * count)
        ratio[n // 2 :] = np.clip(target[n // 2 :] + rng.normal(0, 0.35, n - n // 2), -1.0, 1.0)
        x = np.clip(ratio[:, None] + rng.normal(0, 0.27, (n, lag)), -1, 1)
        y = -np.sqrt(1 - x * x) * rng.choice([-1, 1, 1, 1, 1], (n, 1))
        q.main_x[:, : lag - 2] = np.rint(-side * 79.6 * x[:, : lag - 2]) * pulse[:, : lag - 2]
        q.main_y[:, : lag - 2] = np.rint(79.6 * y[:, : lag - 2]) * pulse[:, : lag - 2]
        # At a vertical launch the horizontal component controls the turn.
        # Sample the rest of the gate as well for glancing hits.
        x = rng.uniform(-0.45, 1.0, n)
        x[: n // 2] = rng.random(n // 2)
        q.main_x[:, lag - 2] = np.rint(-side * 79.6 * x)
        q.main_y[:, lag - 2] = np.rint(np.sqrt(1 - x * x) * 79.6) * rng.choice([-1, 0, 1], n)
        a = rng.choice([0, 0, 0, -np.pi / 3, np.pi / 3, -np.pi / 2, np.pi / 2, np.pi], n)
        q.c_x[:, lag - 2] = np.rint(-side * 79.6 * np.cos(a))
        q.c_y[:, lag - 2] = np.rint(79.6 * np.sin(a))
        q.main_x[:, lag - 1 :] = -side * 80
        speed = max(0.5, -float(p.speed_y_attack))
        cross = lag + int(max(0, p.pos_y) / speed)
        press = np.clip(cross + rng.integers(-17, 2, n), 0, length - 2)
        q.buttons[rows, press] = 32
        q.r[rows, press] = 140
        jump = np.clip(cross + rng.integers(-5, 2, n), lag - 1, length - 1)
        q.buttons[:] |= np.where((frames >= jump[:, None]) & (frames <= cross + 6), 1024, 0).astype(
            np.uint16
        )
    return duels.clamp(pads)


def twins(e, rng, budget, n=3072, length=38, width=10):
    n = budget.fit(n, length)
    if n < 2:
        return []
    d = fall(e, rng, n, length)
    t, m = e.run(d, stop=1)
    wall = t.p.action_id == 203
    step = wall.argmax(1)
    ok = wall.any(1)
    valid = ok & (step < m[:, None] - 1)
    banks = []
    for j in (0, 1):
        table = {}
        for i in np.flatnonzero(valid[:, j]):
            table.setdefault(int(step[i, j]), []).append(i)
        banks.append(table)
    budget.note("wall", jump=valid.sum(0).astype(int).tolist())
    if not banks[0] or not banks[1]:
        return []
    # Crossing times match exactly when possible. Also try nearby techs.
    pairs = []
    for a, ia in banks[0].items():
        for b, ib in banks[1].items():
            if abs(a - b) <= 6:
                for i in rng.permutation(ia)[:8]:
                    for j in rng.permutation(ib)[:8]:
                        dy = t.p.pos_y[i, a, 0] - t.p.pos_y[j, b, 1]
                        score = 3 * (a == b) - 0.67 * abs(a - b) - 0.16 * abs(dy) + rng.uniform(0, 0.6)
                        pairs.append((score, int(i), int(j), max(a, b)))
    if not pairs:
        return []
    pairs = sorted(pairs, reverse=True)[: budget.fit(256, length)]
    if not pairs:
        return []
    count = len(pairs)
    ks = np.array([k for _, _, _, k in pairs])
    pads = blank(count, int(ks.max()) + 1)
    for row, (_, i, j, k) in enumerate(pairs):
        pads[row, :, 0] = d[i, : pads.shape[1], 0]
        pads[row, :, 1] = d[j, : pads.shape[1], 1]
    t, m = e.run(pads, stop=1)
    wall = t.p.action_id == 203
    k = wall.argmax(1)
    actual = k.max(1)
    good = wall.any(1).all(1) & (actual < m) & (actual == ks)
    lengths = np.minimum(actual + 1, m).astype(np.int32)
    good &= duels.clean(e, t, lengths)
    p = t.p[np.arange(count), actual]
    keys = [k[:, 0], k[:, 1], p.pos_y[:, 0], p.pos_y[:, 1]]
    value = np.array([v for v, *_ in pairs])
    results = []
    for i in duels.diverse(good, value, keys, width):
        info = dict(jumps=(k[i] + int(e.now.frame) + 1).tolist())
        results.append(Route(pads[i, : lengths[i]].copy(), float(value[i]), "wall", info))
    budget.note("paired", pairs=count, good=int(good.sum()), kept=len(results))
    return results


def retaliation(e, rng, budget, n=1024, length=38, width=6):
    """Synchronize attack startup with the last frame of wall tech protection.
    The timing probe uses actual hurtbox state. Fixed startup estimates are
    merely proposals. Keep only pairs that hit and launch in opposite directions.
    """
    if not budget.fit(1, length):
        return []
    probe, _ = e.run(blank(1, length))
    can = probe.p.hurtbox_state[0] == 0
    if not can.any(0).all():
        return []
    first = can.argmax(0)
    n = budget.fit(n, length)
    if not n:
        return []
    data = blank(n, length)
    rows = np.arange(n)
    frames = np.arange(length)[None]
    target = np.minimum(length - 6, np.maximum(first.max(), 5) + rng.integers(0, 7, n))
    for j, p in enumerate(e.last.p[0]):
        q = data[:, :, j]
        side = 1 if p.pos_x > 0 else -1
        delays = np.array([3, 19, 10, 5, 18] if p.char_id == 14 else [7, 14, 10, 6, 16])
        move = rng.choice([0, 0, 0, 1, 2, 2, 2, 3, 3, 4], n)
        pulse = np.maximum(0, target - delays[move] + 1 + rng.integers(-2, 2, n))
        face = 1 if p.facing else -1
        q.main_x[:] = np.where(
            frames < pulse[:, None],
            rng.choice([-80, -80, -60, 0, 40, 80], (n, 1)) * side,
            rng.choice([0, 0, 80, -80], (n, 1)),
        )
        for gap in [0, 2, 4]:
            k = pulse + gap
            for attack in range(5):
                ix = rows[move == attack]
                index = ix, k[ix]
                if attack == 0:
                    q.buttons[index] = 256
                    q.main_x[index] = 0
                elif attack < 3:
                    q.c_x[index] = face * (80 if attack == 1 else -80)
                else:
                    q.c_y[index] = 80 if attack == 3 else -80
        q.l[:, 2::4] = 72
    t, m = e.run(data, stop=1)
    trade = (t.h.kind[:, -1] == 1).all(1) & duels.clean(e, t, m)
    p = t.p[:, -1]
    force = np.hypot(p.speed_x_attack, p.speed_y_attack)
    first_open = (t.p.hurtbox_state == 0).argmax(1)
    fight = m == (first_open.max(1) + 1)
    score = (
        5 * force.min(1)
        - abs(force[:, 0] - force[:, 1])
        - 0.5 * m
        + 6 * (p.speed_x_attack.prod(1) < 0)
        + 5 * fight
    )
    opts = []
    keys = [
        p.speed_x_attack[:, 0] * 5,
        p.speed_x_attack[:, 1] * 5,
        m,
        p.speed_y_attack[:, 0] * 5,
        p.speed_y_attack[:, 1] * 5,
    ]
    for i in duels.diverse(trade, score, keys, width):
        info = dict(
            trade=int(t.frame[i, -1]),
            moves=t.h.action[i, -1].astype(int).tolist(),
            vulnerable=(first_open[i] + 1 + int(e.now.frame)).tolist(),
        )
        opts.append(Route(data[i, : m[i]].copy(), float(score[i]), "wall", info))
    budget.note("follow", trades=int(trade.sum()))
    return opts


def rebound(e, rng, budget, n=3072, width=6):
    root = e.checkpoint()
    found = []
    try:
        solutions = twins(e, rng, budget, n, width=width)
        for pair in solutions:
            e.rollback(root)
            e.advance(pair.rows)
            for follow in retaliation(e, rng, budget, n=max(320, n // 3)):
                proof = dict(pair.proof, **follow.proof)
                found.append(
                    Route(duels.join(pair.rows, follow.rows), pair.value + follow.value, "wall", proof)
                )
        return sorted(found, key=lambda x: -x.value)
    finally:
        e.rollback(root)


def ascent(e, rng, n, length):
    """Independent pursuit / air escape banks for the ledge above a wall.
    The upward fighter can jump, delay a second jump, or run off first.
    The defender can fall on either side, fastfall or turn in tumble.
    """
    d = blank(n, length)
    frames = np.arange(length)[None, :]
    y = e.match.chars.index(14)
    g = 1 - y
    p = e.last.p[0]
    # Only propose a collision on the current side. The stage remains live.
    edge = duels.edge(e)
    side = 1 if p.pos_x.sum() > 0 else -1
    for j in [y, g]:
        q = d[:, :, j]
        t0 = int(p[j].hitlag + p[j].hitstun)
        lag = int(p[j].hitlag)
        distance = edge + 9.0 - side * p[j].pos_x
        drift = 80 if distance > 5 else 0 if distance > -7 else -80
        choices = [80, 80, 80, 55, 0, 0, -80, -33, drift, drift, drift]
        early = rng.choice(choices, n) * side
        late = rng.choice(choices, n) * side
        turn = rng.integers(1, length, n)
        q.main_x[:] = np.where(frames < turn[:, None], early[:, None], late[:, None])
        if length > lag >= 2 and p[j].hitstun:
            k = np.arange(lag - 1)
            tap = rng.integers(0, 4, n)
            q.main_x[:, : lag - 1] = np.where((k % 2 == 0) & (k < tap[:, None] * 2), early[:, None], 0)
            q.main_x[:, lag - 2] = rng.integers(-80, 81, n)
            q.c_y[:, lag - 2] = rng.choice([-80, 0, 0, 80], n)
        if j == y:
            takeoff = rng.integers(0, 26, n) + np.clip(t0 - 2, 0, length)
            if p[j].on_ground:
                q.buttons[:] = np.where(
                    (frames >= takeoff[:, None])
                    & (frames < (takeoff + 12)[:, None])
                    & (frames % 2 == 0),
                    1024,
                    0,
                )
                takeoff += rng.integers(6, 27, n)
            if p[j].jumps_left:
                index = (np.arange(n), np.minimum(length - 1, takeoff))
                q.buttons[index] = 2048
                q.main_x[index] = side * rng.choice([-80, 0, 0, 80, 80, 80, 80], n)
        else:
            # Input pulses help terminate tumble. The engine decides
            # whether a fast fall or a drift change is currently legal.
            drift_at = rng.integers(0, 12, n) + t0
            shift = (frames >= drift_at[:, None]) & (frames < (drift_at + 10)[:, None])
            q.main_x[:] = np.where(shift & (frames % 3 == 0), side * 80, q.main_x)
            ff = rng.integers(0, 25, n) + t0
            q.main_y[:] = np.where((frames == ff[:, None]) & (abs(q.main_x) < 50), -56, 0)
    return duels.clamp(d)


def spikes(e, rng, budget, n=1024, length=91, width=9):
    """Join compatible single-port paths at expected hit times. Reject
    pairs that cannot reproduce a real two-way downward launch.
    """
    n = budget.fit(n, length)
    if n < 32:
        return []
    data = ascent(e, rng, n, length)
    y = e.match.chars.index(14)
    g = 1 - y
    edge = duels.edge(e)
    t, m = e.run(data, stop=1)
    p = t.p
    side = 1 if e.last.p.pos_x[0].sum() >= 0 else -1
    x = side * p.pos_x
    above = (x > (edge + 1)) & (x < (edge + 40)) & (p.pos_y > -2) & (p.pos_y < 102)
    free = ((p.action_id >= 25) & (p.action_id <= 34)) | (
        (p.action_id >= 75) & (p.action_id <= 91) & (p.hitstun <= 1)
    )
    valid = above.copy()
    for j, lead in [(y, 18), (g, 15)]:
        valid[:, :lead, j] = False
        valid[:, lead:, j] &= free[:, :-lead, j]
        valid[:, :, j] &= np.arange(length) < m[:, None]
    # Pair candidates in a time slice by horizontal reach and height.
    joined = []
    possible = valid.any(0).all(1)
    for k in np.flatnonzero(possible):
        iy = np.flatnonzero(valid[:, k, y])
        ig = np.flatnonzero(valid[:, k, g])
        if not len(iy) or not len(ig):
            continue
        iy = rng.permutation(iy)[:120]
        ig = rng.permutation(ig)[:120]
        dx = x[ig, k, g][None] - x[iy, k, y][:, None]
        face = side * np.where(p.facing[iy, k, y], 1.0, -1.0)[:, None]
        dy = p.pos_y[ig, k, g][None] - p.pos_y[iy, k, y][:, None]
        cost = abs(dy - 1) + abs(dx * face - 5)
        a, b = np.where(cost < 15)
        if not len(a):
            continue
        sel = np.argsort(cost[a, b] + rng.uniform(0, 7, len(a)))[: max(36, n // 7)]
        joined.extend((int(i), int(j), int(k)) for i, j in zip(iy[a[sel]], ig[b[sel]]))
    if not joined:
        budget.note("intersect", pairs=0)
        return []
    size = budget.fit(min(n * 3, len(joined) * 3), length)
    if size < 1:
        return []
    combo = np.asarray(joined)[rng.integers(0, len(joined), size)]
    i, j, k = combo.T
    d = blank(size, length)
    d[:, :, y] = data[i, :, y]
    d[:, :, g] = data[j, :, g]
    rows = np.arange(size)
    frames = np.arange(length)[None]
    for port, lead in [(y, 18), (g, 15)]:
        hit = np.clip(k - lead + rng.choice([-2, -1, 0, 0, 0, 1], size), 0, length - 1)
        pad = d[:, :, port]
        active = frames >= hit[:, None]
        pad.buttons[active] = 0
        pad.main_y[active] = 0
        pad.c_y[active] = 0
        drift = rng.choice([-80, -60, -33, 0, 0, 45, 80], size)
        steer = active & (rng.random((size, 1)) < 0.49)
        pad.main_x[:] = np.where(steer, drift[:, None], pad.main_x)
        if port == y:
            face = np.where(t.p.facing[i, np.maximum(0, hit - 1), port], 1, -1)
            pad.c_x[rows, hit] = 80 * face
        else:
            pad.c_y[rows, hit] = -80
        pad.l[active & (frames % 4 == 3)] = 72
    trace, count = e.run(d, stop=1)
    last = trace.p[:, -1]
    trade = (trace.h.kind[:, -1] == 1).all(1)
    descending = trade & (last.speed_y_attack < -0.8).all(1)
    outside = last.pos_x * side - edge
    clean = duels.clean(e, trace, count)
    keep = descending & clean & (outside > 0).all(1) & (outside < 45).all(1)
    base = np.clip(last.pos_y, 0, 100)
    time = last.hitlag - base / np.minimum(-0.5, last.speed_y_attack)
    score = (
        -0.18 * abs(outside.mean(1) - 16)
        - 0.16 * abs(time[:, 0] - time[:, 1])
        - 0.12 * abs(outside[:, 0] - outside[:, 1])
        - 0.02 * count
    )
    keys = [last.pos_x[:, y], last.pos_x[:, g], last.pos_y[:, y] // 3, count]
    results = []
    for r in duels.diverse(keep, score, keys, width):
        info = dict(spikes=int(trace.frame[r, -1]), incoming=trace.h.action[r, -1].astype(int).tolist())
        results.append(Route(duels.clamp(d[r, : count[r]].copy()), float(score[r]), "wall", info))
    budget.note(
        "intersect",
        pairs=len(joined),
        trades=int(trade.sum()),
        down=int(descending.sum()),
        viable=int(keep.sum()),
        kept=len(results),
    )
    return results


def follow(e, rng, launch, budget, *, n=3200, cross=256, archive=None):
    """Try every promising return before accepting the original stock loss."""
    from finishes import synchronize
    import paths

    launch.restore(e)
    opt = rebound(e, rng, budget, n=n, width=6)
    seen = set()
    for route in opt:
        key = (tuple(route.proof["moves"]), tuple(route.proof["jumps"]))
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > 18:
            break
        size = budget.fit(cross, 154)
        if size < 64:
            break
        attack = paths.follow(e, launch, route.rows)
        if attack.beat.kind != "trade":
            continue
        end = synchronize(e, rng, attack, n=size, archive=archive)
        if end:
            proof = dict(
                spikes=launch.frame, **route.proof, loss=end.frame, incoming=list(launch.beat.moves)
            )
            budget.note("finish", branches=len(seen))
            return end, attack, proof
    return None


def improve(e, rng, ends, budget, *, fast=True, archive=None):
    """Challenge a simultaneous KO. Seek a launch onto the wall
    either in the actual lead-in or in a new challenge at that edge.
    """
    import paths

    checked = set()
    sideways = []
    high = []
    for end in ends[:28]:
        node = end.parent
        for _ in range(6):
            if node is None or node.beat.kind in ("KO", "double", "respawn"):
                break
            if node in checked:
                break
            checked.add(node)
            p = node.end.p
            a = p["speed_y_attack"]
            x = p["pos_x"]
            near = abs(x.mean())
            if min(p["stocks"]) >= 2 and min(node.beat.percent) > 56:
                if (
                    node.beat.kind == "trade"
                    and max(a) < -0.8
                    and abs(near - duels.edge(e)) < 26
                    and max(p["pos_y"]) < 120
                ):
                    sideways.append(node)
                if (
                    near > 36
                    and max(p["pos_y"]) > 14
                    and p["speed_y_attack"][e.match.chars.index(25)] > 1.0
                ):
                    high.append(node)
            node = node.parent
    for launch in sideways[:4]:
        found = follow(
            e,
            rng,
            launch,
            budget,
            n=3840 if fast else 8192,
            cross=224 if fast else 512,
            archive=archive,
        )
        if found:
            return found
    for parent in sorted(high, key=lambda x: -abs(sum(x.beat.x)))[: (2 if fast else 6)]:
        parent.restore(e)
        for challenge in spikes(e, rng, budget, n=512 if fast else 1536):
            if budget.fit(512, 38) < 512:
                break
            launch = paths.follow(e, parent, challenge.rows)
            if launch.beat.kind != "trade":
                continue
            found = follow(
                e,
                rng,
                launch,
                budget,
                n=3072 if fast else 6144,
                cross=224 if fast else 512,
                archive=archive,
            )
            if found:
                return found
    return None
