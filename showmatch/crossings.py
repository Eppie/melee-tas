"""Contest a side platform while both players have respawn invincibility."""

from dataclasses import dataclass

import numpy as np

import duels
import geometry
import platforms
import roster
from arena import blank


@dataclass(frozen=True)
class Contest:
    # Inside player, direction from centre, signed distances from centre, height.
    port: int
    sign: int
    inner: float
    outer: float
    y: float
    stage: geometry.Layout

    def landing(self, trace):
        """Both players need to be on the same live line at contact."""
        p = trace.p
        x = self.sign * p.pos_x
        if self.stage == geometry.FOUNTAIN:
            height = geometry.fountain_height(trace.left if self.sign < 0 else trace.right)
        else:
            height = np.full(trace.shape, self.y)
        valid = height > 1.2
        if self.stage == geometry.STADIUM:
            base = geometry.stadium_base(trace)
            if self.inner == geometry.STADIUM.platform_ends[0]:
                valid &= base
            else:
                valid &= ~base & (trace.stadium_phase == 0)
        return (
            (p.on_ground > 0)
            & (x >= self.inner - 0.1)
            & (x <= self.outer + 0.1)
            & valid[..., None]
            & (np.abs(p.pos_y - height[..., None]) < 0.4)
        )


def targets(sample):
    """Try pushing each fighter toward a lip near the other fighter's spawn."""
    stage = geometry.layout(sample)
    for left, right, y in geometry.platforms(sample):
        if y <= 1.2 or left * right <= 0 or right - left < 15:
            continue
        sign = 1 if left > 0 else -1
        inner, outer = sorted((abs(left), abs(right)))
        x = [sign * p.pos_x for p in sample.p]
        j = int(x[0] > x[1])
        if inner - x[j] <= 62 and x[1 - j] < outer + 16:
            yield Contest(j, sign, inner, outer, y, stage)


def countdown(e):
    snap = e.checkpoint()
    try:
        data = blank(310)
        data.main_y[:, :2] = -80
        trace = e.advance(data)
        awake = (trace.p.action_id > 13).all(1)
        vulnerable = awake & (trace.p.hurtbox_state == 0).all(1)
        if not awake.any() or not vulnerable.any():
            return None
        first = int(awake.argmax())
        return data[:first], int(vulnerable.argmax()) - first
    finally:
        e.rollback(snap)


def drop_bank(e, rng, target, n=1536, span=52):
    """Pair independent fast-fall and brake timings for converging players."""
    y, side = target.port, target.sign
    d = blank(n, span)
    d.main_y[:, 0, :2] = -80
    frame = np.arange(span)[None]
    for j in [0, 1]:
        pad = d[:, :, j]
        brake = rng.integers(15 if j == y else 18, 41, n)
        begin = rng.integers(1, 5 if j == y else 3, n)
        pad.main_x[:] = np.where(
            frame >= begin[:, None],
            np.where(
                frame < brake[:, None], side * 80, rng.choice([-80, -48, 0, 0, 55], n)[:, None] * side
            ),
            0,
        )
        ff = rng.integers(8, 38, n)
        idx = np.flatnonzero(rng.random(n) < 0.4)
        pad.main_x[idx, ff[idx]] = side * 55
        pad.main_y[idx, ff[idx]] = -57
        if j == y:
            # Direct drift from the centre can undershoot the inner lip.
            jump = rng.integers(4, 26, n)
            dj = rng.random(n) < 0.6
            pad.buttons[dj, jump[dj]] = 1024
            pad.main_x[dj, jump[dj]] = 80 * side
            pad.main_y[dj, jump[dj]] = 0
            roll = (~dj) | (rng.random(n) < 0.4)
            dodge = np.where(dj, jump + rng.integers(2, 14, n), rng.integers(6, 24, n))
            slope = rng.integers(0, 66, n)
            pad.buttons[roll, dodge[roll]] = 32
            pad.r[roll, dodge[roll]] = 140
            pad.main_x[roll, dodge[roll]] = side * np.sqrt(6400 - slope[roll] ** 2).astype(int)
            pad.main_y[roll, dodge[roll]] = -slope[roll]
    t, _ = e.run(d)
    land = target.landing(t)
    k = land.argmax(1)
    x = t.p.pos_x[np.arange(n)[:, None], k, np.arange(2)] * side
    # Both ports are still airborne at the fork, so independent trajectories
    # can share a proposed landing time. Verify every assembled pair later.
    active = land.any(1)
    inner = target.inner
    ykeys = np.flatnonzero(active[:, y] & (x[:, y] > inner + 1) & (x[:, y] < inner + 19))
    gkeys = np.flatnonzero(active[:, 1 - y] & (x[:, 1 - y] > inner + 4))
    if not ykeys.size or not gkeys.size:
        return None
    yy = rng.choice(ykeys, n)
    gg = rng.choice(gkeys, n)
    pads = blank(n, span)
    arrivals = np.zeros((n, 2), int)
    for j, ix in [(y, yy), (1 - y, gg)]:
        arrivals[:, j] = k[ix, j]
        pads[:, :, j] = d[ix, :, j]
        pads[:, :, j][frame > arrivals[:, j, None]] = blank(1)[0, 0]
    return pads, arrivals, side


def ground_tries(d, rng, port, char, face, at):
    """Sample pointing attacks by expected impact, including crouched tilts."""
    n = len(d)
    rows = np.arange(n)
    measured = roster.measurements(char)["attacks"]
    starts = np.array([measured[k]["first"] for k in ("fsmash", "ftilt", "dtilt", "dsmash", "jab")])
    move = rng.choice([0, 1, 1, 2, 3, 4], n)
    when = at - starts[move] + 1 + rng.integers(-2, 2, n)
    when = np.clip(when, 1, d.shape[1] - 1)
    p = d[:, :, port]
    push = np.flatnonzero(move == 0)
    p.c_x[push, when[push]] = 80 * face
    slash = np.flatnonzero(move == 1)
    p.main_x[slash, when[slash]] = 40 * face
    low = np.flatnonzero(move == 2)
    p.main_y[low, when[low]] = -41
    smash = np.flatnonzero(move == 3)
    p.c_y[smash, when[smash]] = -80
    jab = rows[(move != 3) & (move != 0)]
    p.buttons[jab, when[jab]] = 256
    return when


def moving(trace):
    """Do not wait at the lip or hold the landing pose for a setup."""
    a = trace.p.action_id
    resting = (a == 14) | (a == 246) | (a == 42) | (a == 253)
    return (resting.sum(1) <= 14).all(1)


def clash(e, rng, target, n, span=74, width=8):
    base = drop_bank(e, rng, target, n=n)
    if base is None:
        return []
    pads, arrivals, side = base
    data = blank(n, span)
    data[:, : pads.shape[1]] = pads
    y = target.port
    when = arrivals.max(1) + rng.integers(10, 26, n)
    for j in range(2):
        f = side if j == y else -side
        k = ground_tries(data, rng, j, e.now.p[j].char_id, f, when)
        # Move into reach before the pulse and let a brisk reversal
        # borrow the run rather than waiting next to the other player.
        ix = np.arange(n)
        turn = k - rng.integers(1, 5, n)
        roll = rng.random(n)
        q = ix[(turn > arrivals[:, j] + 2) & (roll < 0.18)]
        p = data[:, :, j]
        # The earlier arrival can use the runway to make a short dash back
        # and approach. Sample braking before the attack as well as pivots.
        early = (k - arrivals[:, j] > 13) & (roll > 0.21)
        if early.any():
            time = np.arange(span)[None, :]
            start = arrivals[:, j] + 5
            hold = np.clip(((roll - 0.20) * 9).astype(int), 1, 7)
            away = np.where(roll < 0.51, -80, np.where(roll < 0.75, -38, -23))
            walk = (time >= start[:, None]) & (time < turn[:, None]) & early[:, None]
            step = np.where(time < (start + hold)[:, None], away[:, None], -away[:, None])
            p.main_x[walk] = f * step[walk]
        p.main_x[q, turn[q]] = 80 * f
        pivot = q[(k[q] - turn[q]) > 1]
        p.main_x[pivot, k[pivot] - 1] = -80 * f
    t, m = e.run(data, stop=1)
    p = t.p[:, -1]
    x = side * p.pos_x
    ok = (
        moving(t)
        & (p.action_id == 237).all(1)
        & target.landing(t[:, -1]).all(1)
        & (x[:, 1 - y] > x[:, y])
    )
    grade = (
        -np.abs(x[:, y] - (target.inner + 5)) - 0.22 * abs(x[:, 1 - y] - (target.inner + 13)) - 0.06 * m
    )
    return [
        data[i, : m[i]].copy() for i in duels.diverse(ok, grade, [x[:, y] * 2, x[:, 1 - y], m], width)
    ]


def back_to_lip(e, rng, lip, n, ready, width, final):
    """Sample another timed contest, using observed recoil on both ports.
    At the last clash the push must release over the edge at vulnerability.
    """
    if ready < 9:
        return []
    y, side = lip.port, lip.sign
    g = 1 - y
    length = min(96, ready + 6)
    idle, _ = e.run(blank(1, length))
    free = np.isin(idle.p.action_id[0], [14, 15, 16, 17, 245, 246])
    if not free.any(0).all():
        return []
    begin = free.argmax(0)
    lower = int(begin.max() + 5)
    if lower > length - 3:
        return []
    target = ready - 9 if final else max(lower + 3, ready - 39)
    contact = np.clip(target + rng.integers(-7, 6, n), lower, length - 2)
    pads = blank(n, length)
    frames = np.arange(length)[None]
    for j in range(2):
        face = side if j == y else -side
        when = ground_tries(pads, rng, j, e.now.p[j].char_id, face, contact)
        pad = pads[:, :, j]
        direction = rng.choice([-1, -1, -1, 0, 1] if j == y else [1, 1, 1, 1, 0, -1], n) * face
        dash = rng.choice([0, 23, 39, 48, 64, 80, 80, 80], n) * direction
        delay = rng.integers(0, 5, n)
        turn = when - rng.integers(0, 6, n)
        walk = (frames >= (begin[j] + delay)[:, None]) & (frames < turn[:, None])
        pad.main_x[:] = np.where(walk, dash[:, None], pad.main_x)
        piv = np.flatnonzero((turn >= begin[j]) & (turn < when) & (rng.random(n) < 0.6))
        pad.main_x[piv, turn[piv]] = -80 * direction[piv]
    t, m = e.run(pads, stop=1)
    p = t.p[:, -1]
    x = side * p.pos_x
    apart = x[:, g] - x[:, y]
    ok = moving(t) & (p.action_id == 237).all(1) & lip.landing(t[:, -1]).all(1) & (apart > 2)
    end = m + p.hitlag[:, y]
    if final:
        ok &= (x[:, y] < lip.inner + 0.32) & (end + 5 >= ready - 1) & (apart < 16)
    else:
        ok &= (m < ready - 21) & (m > ready - 58)
    grade = (
        -np.abs(x[:, y] - (lip.inner if final else lip.inner + 4))
        - 0.35 * abs(apart - 7)
        - 0.1 * abs(m - target)
    )
    grade -= 0.5 * (t.p.action_id == 14).sum((1, 2))
    keys = [x[:, y] * 4, apart * 2, m, p.hitlag[:, g]]
    return [pads[i, : m[i]].copy() for i in duels.diverse(ok, grade, keys, width)]


def contested_platform(e, rng, *, n=1024, width=4, layers=3, cycles=384, max_steps=3500000):
    """Meet on a reachable platform and turn recoil into a real aerial.

    Search two or three clashes, spending the protection time on movement.
    The last one only counts if the attacker slips, connects, lands for
    one frame, slips again and then either fighter converts the escape.
    """
    start = e.checkpoint()
    work = duels.Budget(e, max_steps)
    results = []
    try:
        window = countdown(e)
        if not window:
            return []
        idle, available = window
        if len(idle):
            e.advance(idle)
        arrive = e.checkpoint()
        choices = list(targets(e.now))
        # The two platforms need quite different approaches. Start on
        # one side, but keep the other in reserve for a failed landing.
        rng.shuffle(choices)
        for lip in choices:
            e.rollback(arrive)
            tries = work.fit(2 * n, 52 + 74)
            if tries < 48:
                break
            first = clash(e, rng, lip, tries, width=width)
            for prefix in first:
                e.rollback(arrive)
                e.advance(prefix)
                ready = available - len(prefix)
                count = work.fit(n + 1, min(96, ready + 6)) - 1
                if count < 48 or ready < 9:
                    break
                middle = back_to_lip(e, rng, lip, count, ready, layers, False)
                # Sometimes another clash crowds out a better release.
                middle.insert(int(rng.integers(0, len(middle) + 1)), blank(0))
                for stage in middle:
                    base_rows = duels.join(prefix, stage)
                    remaining = available - len(base_rows)
                    if remaining < 9:
                        continue
                    tries = work.fit(n * 2 + 1, min(96, remaining + 6)) - 1
                    if tries < 48:
                        break
                    e.rollback(arrive)
                    e.advance(base_rows)
                    near = back_to_lip(e, rng, lip, tries, remaining, 3, True)
                    for last in near:
                        path = duels.join(base_rows, last)
                        e.rollback(arrive)
                        e.advance(path)
                        options = platforms.convert_lip(
                            e, rng, port=lip.port, size=cycles, width=3, limit=2, work=work
                        )
                        for route in options:
                            route.rows = duels.join(idle, path, route.rows)
                            route.proof.update(
                                clashes=[
                                    int(arrive.last.frame[0]) + k
                                    for k in sorted({len(prefix), len(base_rows), len(path)})
                                ]
                            )
                            results.append(route)
                        if any(len(r.proof["cycles"]) >= 3 for r in results):
                            return sorted(results, key=lambda r: -r.value)
                if results:
                    break
            if results:
                break
    finally:
        e.rollback(start)
    return sorted(results, key=lambda r: -r.value)
