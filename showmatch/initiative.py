"""Find threats that need more than one contact to resolve.

Every launch includes the actual response to a grab. A movement escape
also carries the attack it avoided with the opponent's inputs unchanged.
These are proposals. Only a later conversion can enter the main search.
"""

from dataclasses import dataclass, field
import numpy as np
from arena import blank
import duels
import events as ev
import proposals as pr


@dataclass
class Start:
    rows: np.recarray
    actor: int
    evidence: dict
    priority: float = 0.0
    score: float = 0.0
    links: list = field(default_factory=list)

    @property
    def family(self):
        return self.evidence["origin"]


def clean(z):
    return (
        (z.miss.sum(1) == 0)
        & (z.halo.sum(1) == 0)
        & (z.death_at.sum(1) == 0)
        & (z.clumsy.sum(1) < 8)
        & (z.idle.sum(1) <= 6)
        & (z.lull[:, 0] < 21)
        & (((z["flags"] & (ev.SHIELD | ev.BREAK)) == 0).all(1))
    )


def catches(e, rng, n, steps=64):
    """Test independent run-ins, pivots, jump cancels and overshoots from either port."""
    s = pr.propose(rng, n)
    for j in range(2):
        a = s[j::2, j]
        k = len(a)
        a.objective = pr.GENERIC
        a.style = rng.choice(
            [pr.JC, pr.JC, pr.PIVOT, pr.RUN_IN, pr.TURN, pr.STAND, pr.CROSS, pr.MOON], k
        )
        a.attack = 7
        a.delay = rng.choice([0, 0, 0, 0, 0, 1, 2, 3, 4, 7], k)
        v = s[j::2, 1 - j]
        v.style = rng.choice(
            [
                pr.HOP,
                pr.FULL,
                pr.PIVOT,
                pr.STAND,
                pr.PARRY,
                pr.PARRY,
                pr.TURN,
                pr.CROSS,
                pr.JC,
                pr.RUN_IN,
            ],
            k,
        )
        v.delay = rng.choice([0, 0, 0, 1, 1, 2, 4], k)
    d = blank(n, steps)
    t, m = e.run(d, stop=1, scripts=s)
    z = ev.measure(e.last, t, m, threads=e.threads)
    return d, t, m, z


def grips(batch, limit):
    d, t, m, z = batch[:4]
    flags = z["flags"]
    capture = (flags & ev.GRAB) != 0
    k = capture.argmax(1)
    i = np.arange(len(d))
    # Exclude command grabs. Their release conditions are different.
    normal = np.isin(t.p.action_id[i, -1, 1 - k], [212, 213, 214, 215, 216, 217])
    clean_grab = (capture.sum(1) == 1) & normal & clean(z) & (m <= 60)
    if not clean_grab.any():
        return []
    contest = (flags[i, k] & (ev.ATTACK | ev.TECH | ev.WAVE | ev.SLIDE | ev.PS)) != 0
    precision = (flags[i, 1 - k] & (ev.PIVOT | ev.EC | ev.MOON | ev.NIL | ev.WAVE | ev.LEDGEDASH)) != 0
    crossed = (t.p.pos_x[i, 0, 0] - t.p.pos_x[i, 0, 1]) * (
        t.p.pos_x[i, -1, 0] - t.p.pos_x[i, -1, 1]
    ) < 0
    score = (
        2.0 * contest
        + 1.9 * precision
        + crossed
        + np.minimum(1.6, z.stride.sum(1) * 0.08)
        - 0.08 * m
        - 0.7 * z.idle.sum(1)
        - 1.4 * z.whiff.sum(1)
    )
    keys = [k, m // 7, t.p.pos_x[:, -1, 0] // 11, crossed]
    return [
        Start(
            duels.clamp(d[a, : m[a]].copy()),
            1 - int(k[a]),
            dict(
                origin="capture",
                catch=int(t.frame[a, -1]),
                holder=1 - int(k[a]),
                crossed=bool(crossed[a]),
                challenged=bool(contest[a]),
                footwork=bool(precision[a]),
            ),
            float(score[a]),
        )
        for a in duels.diverse(clean_grab, score, keys, limit)
    ]


def releases(e, rng, grip, work, width, *, n=96):
    """Stop at the launch itself, even for throws with prior hits or item damage."""
    horizon = 65
    n = work.fit(n, horizon)
    if n < 12:
        return []
    j = grip.actor
    k = 1 - j
    rows = blank(n, horizon)
    scripts = pr.propose(rng, n)
    scripts.objective[:] = pr.GENERIC
    t, _ = e.run(rows, scripts=scripts)
    a = t.p.action_id
    throw = (a[:, :, j] >= 219) & (a[:, :, j] <= 222)
    # Kirby and held partners can enter other states. Require evidence
    # of an actual release, and wait until both are free of the capture.
    held = (a[:, :, k] >= 239) & (a[:, :, k] <= 243)
    released = throw & (t.p.hitstun[:, :, k] > 0) & ~held & (t.p.percent[:, :, k] > e.now.p[k].percent)
    released[:, 0] = False
    released[:, 1:] &= held[:, :-1]
    y = np.arange(n)
    when = released.argmax(1)
    length = (when + 1).astype(np.int32)
    z = ev.measure(e.last, t, length, threads=e.threads)
    valid = released.any(1) & clean(z) & (z.dmg[:, j] == 0)
    if not valid.any():
        return []
    p = t.p[y, when, k]
    vx = p.speed_x_attack
    vy = p.speed_y_attack
    kind = a[y, when, j]
    # A DI that changes the side, puts a platform in reach or sets
    # up a low tech is an invitation to try the next exchange.
    speed = np.hypot(vx, vy)
    escape = np.sign(p.pos_x - t.p.pos_x[y, when, j]) * vx
    score = (
        np.minimum(2.0, speed)
        + 0.5 * np.minimum(1.5, escape)
        + 0.7 * (vy < 0)
        + 0.2 * (p.hitstun >= 20)
        - 0.057 * length
    )
    options = []
    for x in duels.diverse(valid, score, [kind, vx // 0.68, vy // 0.75], width * 3):
        options.append(
            Start(
                duels.join(grip.rows, duels.clamp(rows[x, : length[x]].copy())),
                j,
                dict(
                    **grip.evidence,
                    contact=int(t.frame[x, when[x]]),
                    release=int(t.frame[x, when[x]]),
                    throw=int(kind[x]),
                    velocity=[round(float(v), 2) for v in (vx[x], vy[x])],
                ),
                grip.priority + float(score[x]),
                score=0.0,
            )
        )
    return spread(options, width, lambda v: v.evidence["throw"])


def spread(options, width, key):
    """Pick different outcomes before using extra slots on small variations."""
    best = []
    rest = []
    seen = set()
    for v in sorted(options, key=lambda v: -v.priority):
        stamp = key(v)
        (rest if stamp in seen else best).append(v)
        seen.add(stamp)
    return (best + rest)[:width]


def grab(e, rng, work, *, width=4, batch=None, fast=False, choice=True):
    saved = e.checkpoint()
    try:
        choices = grips(batch, width) if batch is not None else []
        extra = None
        if len(choices) < width or not fast:
            n = work.fit(384 if fast else 896, 64)
            if n >= 64:
                extra = catches(e, rng, n)
                choices += grips(extra, width + 1)
        options = spread(choices, 2 if fast else 4, lambda x: x.actor)
        if choice:
            import shield_read

            initial = work.used
            tests = [g for t in (batch, extra) if t is not None for g in grips(t, 16)]
            challenged = shield_read.find(e, tests, work, limit=16 if fast else 28)
            existing = bool(challenged)
            if not existing and batch is not None:
                near = shield_read.intersections(e, batch, work, fast=fast)
                challenged = shield_read.find(e, near, work, limit=20 if fast else 36)
            work.note("choice", existing=existing, found=bool(challenged), cost=work.used - initial)
            if challenged:
                options.insert(0, challenged)
        out = []
        for option in options:
            e.rollback(saved)
            t = e.advance(option.rows)
            if len(t) != len(option.rows) or t.done[-1]:
                continue
            # Give the comparison an independent stream so adding an
            # option does not displace the ordinary launch samples.
            trial = (
                np.random.Generator(rng.bit_generator.jumped())
                if "shield_choice" in option.evidence
                else rng
            )
            out.extend(releases(e, trial, option, work, max(3, width), n=56 if fast else 112))
        launches = spread(out, width, lambda v: (v.actor, v.evidence["throw"]))
        # Parallel throw directions are different opportunities. Give
        # a demonstrated two-sided choice room to differ in elevation
        # and the direction the attacker must travel. Score only actual
        # follow-ups, like every ordinary launch.
        credible = [x for x in out if "shield_choice" in x.evidence]
        if credible and width >= 2:
            ordinary = [x for x in launches if "shield_choice" not in x.evidence]
            slots = min(len(credible), width - int(bool(ordinary)))

            def order(x):
                vx, vy = x.evidence["velocity"]
                return abs(vx) + 0.55 * abs(vy) - 0.18 * x.priority

            tested = sorted(credible, key=order)
            launches = (tested[:slots] + ordinary + tested[slots:])[:width]
        return launches
    finally:
        e.rollback(saved)


def difference(before, after, first, port):
    """Record only the altered samples. Store signed axes and raw triggers."""
    changed = np.flatnonzero(before[:, port] != after[:, port])
    return [[int(first + q), [int(v) for v in before[q, port].tolist()]] for q in changed]


def restore(tape, first, port, samples):
    other = tape.copy().view(np.recarray)
    for frame, raw in samples:
        row = frame - first
        if not 0 <= row < len(other):
            raise ValueError("Change is outside the replayed window")
        other[row, port] = tuple(raw)
    return other


def deny(e, rng, batch, work, *, width=5, fast=False):
    """Start with attacks which connect. Duck, change spacing, parry or
    alter a landing just before impact while the other controller stays fixed.
    A successful dodge here is worthless until the moving player counters.
    """
    d, t, m, z = batch[:4]
    last = t.h.kind[:, -1]
    grab = (z["flags"] & ev.GRAB) != 0
    received = (last > 0) | grab
    k = received.argmax(1)
    n = np.arange(len(d))
    ok = (received.sum(1) == 1) & clean(z) & (m >= 4) & (m <= 65) & ((z.dmg[n, k] >= 4.0) | grab[n, k])
    ok &= t.p.action_id[n, -1, 1 - k] > 13
    if not ok.any():
        return []
    # Keep a mixture of short and long reach attacks. The branch will
    # have to actually beat the attack, even for a one-unit change.
    score = (
        0.14 * np.minimum(19, z.dmg[n, k])
        + 1.5 * grab[n, k]
        + 0.8 * (z.attack_at[n, k] > 0)
        - 0.025 * m
        - 0.25 * z.idle.sum(1)
        + rng.random(len(n)) * 1.6
    )
    width0 = int(min(65, d.shape[1]))
    repeats = 12 if fast else 20
    cap = work.fit(36 if fast else 68, width0 * repeats)
    if not cap:
        return []
    chosen = list(duels.diverse(ok, score, [k, z.move[n, k], m // 6, t.p.pos_x[n, -1, k] // 6], cap))
    if not chosen:
        return []
    src = np.repeat(chosen, repeats)
    out = d[src, :width0].copy().view(np.recarray)
    at = m[src] - 1
    port = k[src]
    r = np.arange(len(src))
    condition = r % repeats
    # Full forward, dash back, minimum walk, crouch and jump. A change
    # early in hitlag can preserve the final launch DI but alter spacing.
    late = np.minimum(at, rng.integers(1, 10, len(r)))
    first = at - late
    face = np.sign(t.p.pos_x[src, -1, 1 - port] - t.p.pos_x[src, -1, port])
    face = np.where(face == 0, 1, face).astype(int)
    mask = (np.arange(width0)[None, :] >= first[:, None]) & (np.arange(width0)[None, :] <= at[:, None])
    move = r[condition < 7]
    x = np.array([0, 80, -80, 23, -23, 0, -80])[condition[move]] * face[move]
    y = np.array([-80, 0, 0, 0, 0, 0, 0])[condition[move]]
    rows, ticks = np.nonzero(mask[move])
    position = move[rows], ticks, port[move[rows]]
    out[position] = blank(1)[0, 0]
    out.main_x[position] = x[rows]
    out.main_y[position] = y[rows]
    hop = r[(condition == 5) | (condition == 6)]
    out.buttons[hop, first[hop], port[hop]] = 1024
    guards = r[(condition == 7) | (condition == 8)]
    timed = guards, at[guards] - (condition[guards] == 8), port[guards]
    out[timed] = blank(1)[0, 0]
    out.buttons[timed] = 32
    out.r[timed] = 140
    axes = r[(condition >= 9)]
    onset = np.maximum(0, at[axes] - rng.integers(1, 19, len(axes)))
    for j, axis in enumerate(("main_x", "main_y")):
        a = axes[condition[axes] % 2 == j]
        where = a, onset[condition[axes] % 2 == j], port[a]
        x = out[axis][where].astype(int)
        delta = rng.choice([-1, 1, -1, 1, -3, 3, -8, 8, -40, 40], len(x))
        out[axis][where] = np.clip(x + delta, -80, 80)
    duels.clamp(out)
    changed, ct = e.run(out, stop=1)
    used = m[src].astype(np.int32)
    stats = ev.measure(e.last, changed, used, threads=e.threads)
    last_at = r, at, port
    # No substitute hit or trade. Do not count an early preemption as
    # though the defender had avoided the attack.
    safe = (ct >= used) & clean(stats) & (stats.dmg.sum(1) == 0)
    safe &= ~((stats["flags"] & (ev.GRAB | ev.CLANK)) != 0).any(1)
    safe &= changed.h.kind[r, at].sum(1) == 0
    block = (stats["flags"][r, port] & ev.PS) != 0
    safe &= (ct > used) | block | (used == width0)
    safe &= np.abs(changed.p.pos_x[r, at, 0] - changed.p.pos_x[r, at, 1]) < 39
    state = changed.p.action_id[last_at]
    crouch = (state >= 39) & (state <= 41)
    safe &= ~np.isin(state, [178, 179, 180, 181, 182]) | block
    dx = changed.p.pos_x[last_at] - changed.p.pos_x[r, at, 1 - port]
    passed = (dx * face) > 0
    shift = np.abs(changed.p.pos_x[last_at] - t.p.pos_x[src, -1, port])
    rank = score[src] + 2.1 * crouch + 1.1 * block + 2.25 * passed + 1.3 * (shift < 3) - 0.05 * abs(dx)
    # A proof stays executable after local edits by using frame numbers.
    options = []
    for a in duels.diverse(safe, rank, [port, state, z.move[src, port], passed, at // 6], width * 3):
        i = src[a]
        j = int(port[a])
        rows = out[a, : used[a]].copy()
        original = duels.clamp(d[i, : m[i]].copy())
        control = difference(original, rows, int(e.now.frame) + 1, j)
        if not control:
            continue
        kind = "guard" if block[a] else "avoid"
        mark = int(t.frame[i, -1])
        options.append(
            Start(
                rows,
                j,
                dict(
                    origin=kind,
                    contact=mark,
                    defender=j,
                    avoided=int(z.move[i, j]),
                    grab=bool(grab[i, j]),
                    damage=round(float(z.dmg[i, j]), 2),
                    action=int(state[a]),
                    crossed=bool(passed[a]),
                    control=control,
                ),
                float(rank[a]),
            )
        )
    return spread(options, width, lambda v: (v.family, v.actor, v.evidence["action"]))


def after_block(e, rng, starts, work, *, fast, shift=True):
    """Try shield DI into a counter-grab. Also keep the free exit for an aerial."""
    block = next((p for p in starts if p.family == "guard"), None)
    if block is None or work.fit(1, 20480) < 1:
        return []
    root = e.checkpoint()
    try:
        e.advance(block.rows)
        j = block.actor
        n = work.fit(224 if fast else 512, 45)
        s = pr.propose(rng, n)
        s.objective[:, j] = pr.GENERIC
        s.attack[:, j] = 7
        s.style[:, j] = rng.choice([pr.STAND, pr.JC, pr.RUN_IN, pr.PIVOT], n)
        d = blank(n, 45)
        t, m = e.run(d, stop=1, scripts=s)
        z = ev.measure(e.last, t, m, threads=e.threads)
        best = None
        if shift:
            import shield_shift

            initial = work.used
            best = shield_shift.samples(e, j, d, m, work, fast)
            work.note("shift", cost=work.used - initial, found=bool(best))
        if best is None:
            candidates = grips((d, t, m, z), 12)
            best = next((v for v in candidates if v.actor == j and len(v.rows) <= 32), None)
        if best is None:
            return []
        # Preserve the older diagnostic for incidental movement. Only a
        # confirmed miss on the same grab qualifies for the stronger claim.
        lag = min(len(best.rows), int(e.now.p[j].hitlag))
        if "shield_shift" not in best.evidence and lag and work.fit(2, len(best.rows)) == 2:
            two = np.stack([best.rows, best.rows]).view(np.recarray)
            two.main_x[1, :lag, j] = 0
            two.c_x[1, :lag, j] = 0
            delta = difference(two[1], two[0], int(e.now.frame) + 1, j)
            if delta:
                test, counts = e.run(two, stop=1)
                distance = float(test.p.pos_x[0, lag - 1, j] - test.p.pos_x[1, lag - 1, j])
                if abs(distance) > 0.25:
                    v = ev.measure(e.last, test, counts)
                    best.evidence["shield_shift"] = dict(
                        distance=round(distance, 2),
                        control=delta,
                        catch_without=bool(v["flags"][1, 1 - j] & ev.GRAB),
                    )
        e.advance(best.rows)
        options = releases(e, rng, best, work, 3, n=48 if fast else 96)
        for v in options:
            v.rows = duels.join(block.rows, v.rows)
            v.evidence["shield"] = block.evidence
        return options
    finally:
        e.rollback(root)
