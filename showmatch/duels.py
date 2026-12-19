"""Search complete evasions, with a fixed-opponent witness for each payoff.

No tape loading, Slippi frame targets or hand-authored controller sequences.
The only way to start a search here is with a live, forkable match.
"""

from dataclasses import dataclass, field
import time
import numpy as np

import events
from arena import blank, portable, SCRIPT
import proposals as pr


def join(*rows):
    return np.concatenate(rows).view(np.recarray)


def clamp(pads):
    for trigger in ("l", "r"):
        np.minimum(pads[trigger], 140, out=pads[trigger])
    return portable(pads)


def scripts(rng, n):
    s = np.zeros((n, 2), SCRIPT).view(np.recarray)
    s.seed = rng.integers(1, 2**32, s.shape, dtype=np.uint32)
    s.style = rng.choice([pr.STAND, pr.HOP, pr.FULL, pr.JUMP_AGAIN, pr.DIVE], s.shape)
    s.attack = rng.integers(0, 5, s.shape)
    return s


def clean(e, t, counts):
    z = events.measure(e.last, t, counts, threads=e.threads)
    return ((z.miss == 0) & (z.halo == 0) & (z.death_at == 0)).all(1)


def diverse(valid, score, fields, n):
    """Rank once, then allow only one entry per coarse position/resource key."""
    ix = np.flatnonzero(valid)
    ix = ix[np.argsort(-score[ix], kind="stable")]
    used = set()
    for i in ix:
        key = tuple(int(x[i]) for x in fields)
        if key in used:
            continue
        yield i
        used.add(key)
        if len(used) >= n:
            break


@dataclass
class Budget:
    engine: object
    cap: int
    started: float = field(default_factory=time.perf_counter)
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.base = self.engine.steps
        self.lines = self.engine.attempts

    @property
    def used(self):
        return self.engine.steps - self.base

    def fit(self, n, length):
        return max(0, min(int(n), (self.cap - self.used) // length))

    def note(self, name, **info):
        self.log.append(
            dict(phase=name, frames=self.used, lines=self.engine.attempts - self.lines, **info)
        )

    def report(self):
        return dict(
            cap=self.cap,
            frames=self.used,
            lines=self.engine.attempts - self.lines,
            seconds=round(time.perf_counter() - self.started, 5),
            stages=self.log,
        )


def edge(e):
    from geometry import layout

    return layout(e.now).edge


def launches(e, rng, budget, n=2048, width=6, horizon=54):
    """Seek launches with a viable wall nearby. Both ports can be the pursuer."""
    n = budget.fit(n, horizon)
    if not n:
        return []
    s = scripts(rng, n)
    s.objective = pr.BREAKWATER
    s.delay = rng.choice([0, 0, 0, 1, 2, 3, 4, 6, 8], s.shape)
    s[n * 3 // 4 :] = pr.propose(rng, n - n * 3 // 4)
    data = blank(n, horizon)
    t, m = e.run(data, stop=1, scripts=s)
    valid = clean(e, t, m)
    ports = []
    for j in range(2):
        p, v = t.p[:, -1, j], t.p[:, -1, 1 - j]
        gap = np.abs(np.abs(p.pos_x) - edge(e))
        possible = (
            valid
            & (t.h.kind[:, -1, j] == 1)
            & (t.h.kind[:, -1, 1 - j] == 0)
            & (gap < 22)
            & (p.hitstun > 5)
            & (p.speed_y_attack < -0.2)
        )
        clearance = np.abs(np.abs(p.pos_x) - edge(e) - 3)
        score = (
            -clearance
            - np.abs(p.pos_y - 12) * 0.40
            - 0.2 * m
            - 1.5 * p.speed_y_attack
            + 5 * (v.jumps_left > 0)
            + 4 * (p.jumps_left == 0)
            + 2 * (v.pos_y > 1)
        )
        keys = [p.pos_x * 2, p.pos_y, v.pos_x, v.pos_y, v.jumps_left]
        for i in diverse(possible, score, keys, width):
            ports.append((float(score[i]), j, clamp(data[i, : m[i]].copy())))
    ports.sort(key=lambda row: -row[0])
    budget.note("launch", kept=min(width, len(ports)))
    return [(j, pads) for _, j, pads in ports[:width]]


def returns(e, rng, budget, j, n=2048, width=4, horizon=60):
    """Fork at impact. Test surface techs and landings against a live chase.
    Stop just before the first walkable frame, while the landing is locked.
    """
    n = budget.fit(n, horizon)
    if not n:
        return []
    s = scripts(rng, n)
    s.objective[:, j] = pr.SURF
    s.objective[:, 1 - j] = pr.RETURN
    s.delay[:, 1 - j] = rng.integers(1, 26, n)
    data = blank(n, horizon)
    t, _ = e.run(data, scripts=s)
    p, v = t.p[:, :, j], t.p[:, :, 1 - j]
    facing = np.where(p.facing, 1, -1)
    land = (p.action_id == 43) & (p.action_frame == 27) & (p.speed_ground_x_self * facing < -0.3)
    k = land.argmax(axis=1)
    idx = np.arange(n), k
    cut = np.arange(horizon)[None] <= k[:, None]
    wall = (((p.action_id == 203) | (p.action_id == 204)) & cut).any(1)
    ledge = ((v.action_id == 252) & cut).any(1)
    extra = ((t.h.kind.any(2)) & cut).any(1)
    gap = abs(v.pos_x[idx] - p.pos_x[idx])
    ok = land.any(1) & ~extra & (gap < 42) & (v.pos_y[idx] > -32)
    ok &= clean(e, t, (k + 1).astype(np.int32))
    scores = (
        8 * wall
        + 7 * ledge
        + 2 * (v.jumps_left[idx] > 0)
        - 0.1 * k
        - 0.45 * abs(gap - 13)
        - 0.15 * abs(v.pos_y[idx])
    )
    keys = [
        p.pos_x[idx] * 5,
        v.pos_x[idx] * 2,
        v.pos_y[idx],
        v.action_id[idx],
        v.action_frame[idx],
        p.speed_ground_x_self[idx] * 10,
    ]
    options = [
        (float(scores[i]), clamp(data[i, : k[i] + 1].copy())) for i in diverse(ok, scores, keys, width)
    ]
    budget.note(
        "return",
        wall=int((p.action_id == 203).any(1).sum()),
        slide=int(land.any(1).sum()),
        viable=int(ok.sum()),
        kept=len(options),
    )
    return options


def coast_range(e, j, budget):
    """Measure which inputs keep a backwards slide alive on this surface.

    Sweep the full forward half-axis. Pick a walk that buys separation, as
    measured against a released stick. Never assume the minimum walk value.
    """
    n, length = 81, 14
    if budget.fit(n, length) < n:
        return None
    face = 1 if e.last.p.facing[0, j] else -1
    pads = blank(n, length)
    pads.main_x[:, :, j] = (np.arange(n) * face)[:, None]
    t, _ = e.run(pads)
    p = t.p[:, :, j]
    walks = (p.action_id[:, 0] >= 15) & (p.action_id[:, 0] <= 17)
    diff = (p.pos_x[0, -1] - p.pos_x[:, -1]) * face
    good = np.flatnonzero(walks & (diff > 0.01))
    if not good.size:
        return None
    best = good[np.argmax(diff[good])]
    budget.note(
        "coast", candidates=len(good), tested=n, tilt=int(best * face), gain=round(float(diff[best]), 5)
    )
    return int(best * face)


def arrivals(e, rng, budget, n=3072, width=9):
    """From a chase or a scramble, seek intersecting waveland and attack
    windows. The simulation chooses the actual surface, if there is one.
    """
    horizon = min(115, 58 + int(max(e.last.p.hitstun[0])))
    n = budget.fit(n, horizon)
    if n < 8:
        return []
    data = blank(n, horizon)
    s = scripts(rng, n)
    s.style = rng.choice([pr.HOP, pr.FULL, pr.DROP, pr.JUMP_AGAIN], s.shape)
    s.delay = rng.integers(0, 17, s.shape)
    s.objective = pr.HARRY
    ports = rng.choice([0, 1], n, p=[0.25, 0.75] if e.match.chars[1] == 25 else [0.5, 0.5])
    s.objective[np.arange(n), ports] = pr.BACKSTEP
    s.delay[np.arange(n), ports] //= 2
    t, m = e.run(data, stop=1, scripts=s)
    rows = np.arange(n)
    idx = rows[:, None], np.arange(horizon)[None, :], ports[:, None]
    p = t.p[idx]
    v = t.p[rows[:, None], idx[1], 1 - ports[:, None]]
    landing = (
        (p.action_id == 43)
        & (p.action_frame == 27)
        & (p.speed_ground_x_self * np.where(p.facing, 1, -1) < -0.17)
    )
    k = landing.argmax(1)
    ix = rows, k
    gap = np.abs(p.pos_x[ix] - v.pos_x[ix])
    offset = np.abs(p.pos_y[ix] - v.pos_y[ix])
    full = (v.action_id[ix] >= 14) & (v.action_id[ix] <= 42)
    valid = landing.any(1) & full & (gap < 41) & (offset < 29) & (k + 1 < m)
    valid &= clean(e, t, (k + 1).astype(np.int32))
    scores = (
        -0.17 * k
        - 0.27 * abs(gap - 16)
        - 0.22 * offset
        + 3 * ((v.action_id[ix] >= 25) & (v.action_id[ix] <= 28))
        + 5 * abs(p.speed_ground_x_self[ix])
    )
    keys = [ports, p.pos_x[ix], v.pos_x[ix], v.pos_y[ix], v.action_id[ix]]
    options = [
        (float(scores[i]), int(ports[i]), clamp(data[i, : k[i] + 1].copy()))
        for i in diverse(valid, scores, keys, width)
    ]
    budget.note(
        "arrival", landings=int(landing.any(1).sum()), compatible=int(valid.sum()), kept=len(options)
    )
    return options


def bridges(e, rng, budget, n=1024, width=4):
    """Carry a live chase across intervening contacts. Seek contested
    landings, limiting both the longest gap and the number of parents.
    """
    start = e.checkpoint()
    beam = [(0.0, blank(0))]
    found = []
    try:
        for depth in range(3):
            fresh = []
            for value, prefix in beam:
                e.rollback(start)
                if len(prefix):
                    e.advance(prefix)
                size = budget.fit(n, 75)
                if size < 96:
                    break
                d, t, m, _ = pr.play(e, rng, size, 75, 0.15)
                p = t.p[:, -1]
                speed = np.abs(p.speed_x_attack)
                hp = p.percent - e.last.p.percent
                reach = np.abs(p.pos_x).max(1)
                gap = np.abs(np.diff(p.pos_x, axis=1)[:, 0])
                ok = (
                    clean(e, t, m)
                    & (t.h.kind[:, -1] > 0).any(1)
                    & (p.speed_y_attack.max(1) > -0.45)
                    & (gap < 42)
                    & (reach < edge(e) + 12)
                )
                score = (
                    0.4 * np.minimum(hp.sum(1), 23)
                    - 0.13 * m
                    + 3 * (p.speed_y_attack.max(1) > 1)
                    - 0.8 * speed.max(1)
                    - 0.07 * gap
                    + 0.02 * reach
                )
                for i in diverse(
                    ok,
                    score,
                    [
                        t.h.action[:, -1, 0],
                        t.h.action[:, -1, 1],
                        p.pos_x[:, 0] // 12,
                        p.pos_y[:, 1] // 10,
                    ],
                    width,
                ):
                    fresh.append((value + float(score[i]), join(prefix, clamp(d[i, : m[i]].copy()))))
            beam = sorted(fresh, key=lambda z: -z[0])[:width]
            budget.note("contact", depth=depth + 1, kept=len(beam))
            for value, prefix in beam:
                e.rollback(start)
                e.advance(prefix)
                opts = arrivals(e, rng, budget, n=n, width=3)
                for score, j, pads in opts:
                    found.append((value + score, j, join(prefix, pads)))
            if len(found) >= width or not beam:
                break
        return found
    finally:
        e.rollback(start)


def challenge(e, rng, n, j, tilt, length):
    """Pair a reversing strike with a challenge from the lip.
    Both players commit their move before the outcome is simulated.
    """
    p = e.last.p[0, 1 - j]
    data = blank(n, length)
    s = scripts(rng, n)
    s.style[:, j] = -2
    s.objective[:, 1 - j] = pr.COAST
    s.attack[:, 1 - j] = rng.choice([0, 0, 0, 1, 2, 3, 4], n)
    # Near the lip, attacks must still clear the stage. Vary activation
    # from the jump through its apex and vary the subsequent drift.
    s.delay[:, 1 - j] = rng.integers(0, 23 if p.pos_y < -3 else 15, n)
    s.delay[:, 1 - j] += max(0, min(12, int(p.action_frame))) if p.action_id in (27, 28) else 0
    gap = abs(p.pos_x - e.last.p.pos_x[0, j])
    travel = max(float(gap) / 1.6, -float(p.pos_y) * 1.3, 3)
    if p.action_id == 252:
        travel += max(0, 7 - int(p.action_frame))
    # Timing estimates guide sampling only. Every collision is simulated.
    waits = np.clip(int(travel) + rng.integers(-12, 14, n), 2, length - 27)
    waits[::3] = rng.integers(1, length - 26, len(waits[::3]))
    face = 1 if tilt > 0 else -1
    b = data[:, :, j]
    frames = np.arange(length)[None]
    drifting = frames < waits[:, None]
    jump = rng.random(n) < 0.85
    b.main_x[drifting] = tilt
    reverse = rng.choice([-80, -80, -80, -48, 0, 0, 42, 80], n) * face
    steer = rng.choice([-80, -42, 0, 0, 45, 80, 80, 80], n) * face
    b.main_x[:] = np.where(
        drifting,
        tilt,
        np.where(
            jump[:, None],
            np.where(
                frames < waits[:, None] + rng.integers(6, 16, n)[:, None],
                reverse[:, None],
                steer[:, None],
            ),
            0,
        ),
    )
    rows = np.arange(n)
    b.buttons[rows[jump], waits[jump]] = 1024
    full = jump & (rng.random(n) < 0.25)
    b.buttons[full] = np.where(
        (frames >= waits[full, None]) & (frames < waits[full, None] + 6), 1024, 0
    )
    moves = rng.integers(0, 5, n)
    lag = {14: 6, 25: 6, 2: 5, 18: 4, 1: 3}.get(e.match.chars[j], 5)
    pulse = waits + np.where(jump, lag + 1 + rng.integers(0, 9, n), 0)
    side = (moves == 1) | (moves == 2)
    vert = moves >= 3
    hit = moves == 0
    b.c_x[rows[side], pulse[side]] = np.where(moves[side] == 1, face * 80, -face * 80)
    b.c_y[rows[vert], pulse[vert]] = np.where(moves[vert] == 3, 80, -80)
    b.buttons[rows[hit], pulse[hit]] = 256
    b.main_x[rows[hit], pulse[hit]] = 0
    # Optional landing cancels. A later refinement can remove unused inputs.
    b.l[(frames > pulse[:, None]) & (frames % 4 == 2) & jump[:, None]] = 76
    return data, s, waits


@dataclass
class Exchange:
    pads: np.recarray
    foil: np.recarray
    info: dict
    score: float


def contrast(e, j, data, waits, t, m, budget, width=10):
    """Hold the other controller fixed. Accept a hit only while the missed
    attack is still in progress. A second attack after a reset doesn't count.
    """
    p, v = t.p[:, :, j], t.p[:, :, 1 - j]
    k = m - 1
    a = t.h.action[:, -1, 1 - j]
    hit = (t.h.kind[:, -1, 1 - j] == 1) & (t.h.kind[:, -1, j] == 0)
    idx = np.arange(len(data)), np.maximum(k - 1, 0)
    attack = v.action_id[idx]
    connected = (
        hit
        & (attack >= 65)
        & (attack <= 69)
        & (k > waits)
        & (v.action_frame[idx] >= 3)
        & clean(e, t, m)
    )
    ix = np.flatnonzero(connected)
    ix = ix[: budget.fit(len(ix), data.shape[1])]
    if not len(ix):
        return [], 0
    foil = data[ix].copy().view(np.recarray)
    hold = np.arange(foil.shape[1])[None] < waits[ix, None]
    foil.main_x[:, :, j][hold] = 0
    counter, count = e.run(foil, stop=1)
    # Require the attacking move itself to be in its unbroken active
    # sequence before the punish, including on the frame of the other hit.
    ok = (
        (counter.h.kind[:, -1, j] == 1)
        & (counter.h.kind[:, -1, 1 - j] == 0)
        & (counter.h.action[:, -1, j] == attack[ix])
        & (count < m[ix])
    )
    start = count - 1
    for r in np.flatnonzero(ok):
        if (v.action_id[ix[r], start[r] : k[ix[r]]] != attack[ix[r]]).any():
            ok[r] = False
    damage = v.percent[ix, -1] - e.last.p.percent[0, 1 - j]
    challenge_damage = counter.p.percent[:, -1, j] - e.last.p.percent[0, j]
    # Favor a dangerous challenge followed by a committed, moving punish.
    movement = abs(p.pos_x[ix, -1] - p.pos_x[ix, waits[ix]])
    value = damage + 0.65 * challenge_damage + 0.30 * movement - 0.13 * m[ix]
    choices = []
    for r in diverse(ok, value, [a[ix], attack[ix], waits[ix], count, m[ix]], width):
        i = ix[r]
        facts = dict(
            evader=j,
            start=int(e.now.frame) + 1,
            tilt=int(data.main_x[i, 0, j]),
            held=int(waits[i]),
            threat=int(attack[i]),
            threatened_hit=int(e.now.frame + count[r]),
            reply=int(a[i]),
            hit=int(e.now.frame + m[i]),
            damage=round(float(damage[r]), 2),
            risk=round(float(challenge_damage[r]), 2),
        )
        choices.append(
            Exchange(
                clamp(data[i, : m[i]].copy()), clamp(foil[r, : m[i]].copy()), facts, float(value[r])
            )
        )
    return choices, int(connected.sum())


def counterplay(e, rng, budget, j, batches=3, n=3072, length=58):
    tilt = coast_range(e, j, budget)
    if tilt is None:
        return []
    found = []
    for _ in range(batches):
        size = budget.fit(n, length)
        if size < 16:
            break
        data, s, waits = challenge(e, rng, size, j, tilt, length)
        t, m = e.run(data, stop=1, scripts=s)
        new, tested = contrast(e, j, data, waits, t, m, budget)
        found.extend(new)
        budget.note("counterplay", samples=size, punish=tested, kept=len(new))
    return sorted(found, key=lambda opt: -opt.score)


def bracket(e, budget, options):
    """Exercise both neighbors of every held value. Use a *losing* neighbor
    as the witness when available. Neither player's later inputs may change.
    """
    if not options:
        return
    length = max(len(o.pads) for o in options)
    tested = options[: budget.fit(2 * len(options), length) // 2]
    if not tested:
        return
    data = blank(len(tested) * 2, length)
    for i, opt in enumerate(tested):
        j = opt.info["evader"]
        z = data[2 * i : 2 * i + 2]
        z[:, : len(opt.pads)] = opt.pads
        z.main_x[:, : opt.info["held"], j] += [[-1], [1]]
    t, m = e.run(data, stop=1)
    count = 0
    for i, opt in enumerate(tested):
        info = opt.info
        j = info["evader"]
        fails = []
        for k in (2 * i, 2 * i + 1):
            if (
                m[k] < len(opt.pads)
                and t.h.kind[k, -1, j] == 1
                and t.h.action[k, -1, j] == info["threat"]
                and not t.h.kind[k, -1, 1 - j]
            ):
                fails.append((int(data.main_x[k, 0, j]), int(t.frame[k, -1])))
                # Prefer the alternative where changing the *registered*
                # magnitude matters, even if the other value hits earlier.
                if len(fails) == 1 or abs(fails[-1][0]) > abs(info["tilt"]):
                    opt.foil = data[k, : len(opt.pads)].copy()
        info["neighbors_lost"] = fails
        info["foil_tilt"] = int(opt.foil.main_x[0, j])
        if len(fails) == 2:
            count += 1
            opt.score += 9
    budget.note("neighbors", tested=len(tested), isolated=count)


def slide_options(e, rng, budget, *, prefix_limit=8, batches=5, n=3072):
    """Fork a family of positions. Pay for the wide search only when the
    opponent can still contest this landing. Leave the root untouched.
    """
    root = e.checkpoint()
    routes = []
    found = []
    try:
        p = e.last.p[0]
        j = int(np.argmin(p.speed_ground_x_self * np.where(p.facing, 1, -1)))
        if (
            p[j].action_id in (15, 16, 17, 43)
            and (p[j].speed_ground_x_self * (1 if p[j].facing else -1)) < -0.12
        ):
            routes.append((100.0, j, blank(0)))
        else:
            if np.any((p.hitlag > 0) & (p.hitstun > 0)):
                j = int(np.argmax(p.hitstun))
                leads = [(j, blank(0))]
            else:
                leads = launches(e, rng, budget, n=min(4096, n * 2), width=prefix_limit)
            for j, lead in leads:
                e.rollback(root)
                if len(lead):
                    e.advance(lead)
                for score, recover in returns(e, rng, budget, j, n=min(8192, n * 2)):
                    routes.append((score, j, join(lead, recover)))
        if not routes:
            e.rollback(root)
            routes = arrivals(e, rng, budget, n=n, width=prefix_limit)
            if not routes or (routes and len(routes[0][2]) > 50):
                routes.extend(bridges(e, rng, budget, n=min(n, 1024)))
        routes.sort(key=lambda z: -z[0])
        seen = set()
        for score, j, prefix in routes:
            if budget.fit(128, 58) < 128:
                break
            e.rollback(root)
            if len(prefix):
                e.advance(prefix)
            key = (
                j,
                *e.last.p.pos_x[0].round(1),
                *e.last.p.pos_y[0].round(1),
                *e.last.p.action_id[0],
                *e.last.p.action_frame[0],
            )
            if key in seen:
                continue
            seen.add(key)
            options = counterplay(e, rng, budget, j, batches=batches, n=n)
            bracket(e, budget, options)
            for opt in options:
                opt.info["lead"] = len(prefix)
                opt.pads = join(prefix, opt.pads)
                opt.foil = join(prefix, opt.foil)
                opt.score += 0.45 * score - 0.07 * len(prefix)
                found.append(opt)
            if len(seen) >= prefix_limit:
                break
    finally:
        e.rollback(root)
    found.sort(key=lambda opt: -opt.score)
    budget.note("slide", routes=len(routes), positions=len(seen), conversions=len(found))
    return found


def exhibit(e, rng, option, n=3072, length=40):
    """Let the impact resolve in both versions without introducing a second
    input difference. Pick a clean joint suffix, stopping before a reset.
    This is for paired clips only. It never feeds back into selection.
    """
    root = e.checkpoint()
    try:
        scripts_ = pr.propose(rng, n)
        suffix = blank(n, length)
        e.advance(option.pads)
        a, _ = e.run(suffix, scripts=scripts_)
        clamp(suffix)
        # L-cancel opportunities can exist only in the alternative.
        e.rollback(root)
        e.advance(option.foil)
        b, _ = e.run(suffix)
        second = (
            (b.p.action_id >= 65)
            & (b.p.action_id <= 69)
            & (b.p.hitlag == 0)
            & (np.arange(length)[None, :, None] % 4 == 1)
        )
        suffix.l[:, :, :2][second] = 76
        results = []
        for rows in (option.pads, option.foil):
            e.rollback(root)
            e.advance(rows)
            t, m = e.run(suffix)
            z = events.measure(e.last, t, m, threads=e.threads)
            valid = (z.miss == 0).all(1) & (z.halo == 0).all(1)
            valid &= (z.death_at == 0).all(1)
            payoff = ((z["flags"] & (events.SLIDE | events.WALL | events.METEOR)) > 0).sum(1)
            value = 5 * payoff + 2 * ((z["flags"] & events.TECH) > 0).sum(1)
            results.append((valid, value - z.whiff.sum(1) - 0.1 * z.idle.sum(1)))
        ok = results[0][0] & results[1][0]
        if not ok.any():
            return blank(0)
        scores = results[0][1] + results[1][1]
        return suffix[np.argmax(np.where(ok, scores, -np.inf))].copy()
    finally:
        e.rollback(root)
