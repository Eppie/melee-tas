"""Find one-frame aerial landings and consecutive slips on live platforms."""

from dataclasses import dataclass
import ctypes as ct
import numpy as np
import events
import geometry
import roster
from arena import portable, blank, lib, INT, PTR

lib.drift_search.argtypes = [ct.c_float, ct.c_float, INT, ct.c_uint32, INT, INT, PTR]
DURATION = {65: 9, 66: 9, 67: 10, 68: 10, 69: 10}


@dataclass(frozen=True)
class Lip:
    x: float
    sign: int  # outward from this platform
    y: float = 42.7501


def flights(rng, p, lip, motion, size):
    x = (p.pos_x - lip.x) * lip.sign
    v = p.speed_air_x_self * lip.sign
    proposals = np.empty((size, motion), np.int8)
    n = lib.drift_search(
        float(x),
        float(v),
        motion,
        int(rng.integers(1, 2**32)),
        size,
        max(10000, size * 1400),
        proposals.ctypes.data,
    )
    return proposals[:n] * lip.sign


def aerial(d, move, facing):
    if move == 65:
        d.buttons[:, 0] = 256
    if move == 66:
        d.c_x[:, 0] = 80 if facing else -80
    if move == 67:
        d.c_x[:, 0] = -80 if facing else 80
    if move == 68:
        d.c_y[:, 0] = 80
    if move == 69:
        d.c_y[:, 0] = -80


def swings(e, rng, lip, move, n=384, length=23):
    marth = e.now.p[1]
    drift = flights(rng, marth, lip, DURATION[move], n)
    if not len(drift):
        return None
    pads = blank(len(drift), length)
    p = pads[:, :, 1]
    p.main_x[:, : drift.shape[1]] = drift
    aerial(p, move, marth.facing)
    p.l[:, 7] = 78
    return pads


def slip_options(e, rng, lip, move, size, first=None, shield=True):
    """Return alternative end velocities, with the entire first attack and landing verified."""
    d = swings(e, rng, lip, move, size)
    if d is None:
        return []
    n, length = d.shape[:2]
    v = d[:, :, 0]
    t = np.arange(length)[None, :]
    if shield:
        # Counter the push of the hit by varying shield SDI. The first contact must
        # be a perfect shield. Shield health is the progress signal from there.
        v.buttons[:] = 32
        v.r[:] = 255
        shift = rng.integers(0, 5, n)[:, None]
        first_sdi = rng.integers(4, 9, n)[:, None]
        pulses = t - first_sdi
        v.main_x[(pulses >= 0) & (pulses % 2 == 0) & (pulses < 2 * shift)] = lip.sign * 80
        if first is not None:
            v[:, :4] = 0
            v[:, : len(first)] = first
            v.main_x[:, 4] = 0
    else:
        # Try many launch directions and SDI timings. Choose ASDI independently.
        ang = rng.uniform(0, 2 * np.pi, n)
        when = rng.integers(4, 11, n)[:, None]
        x = np.rint(np.cos(ang) * 79.6).astype(np.int8)
        y = np.rint(np.sin(ang) * 79.6).astype(np.int8)
        pulse = (t >= when) & ((t - when) % 2 == 0) & (t - when < rng.integers(1, 8, n)[:, None])
        v.main_x[:] = np.where(
            t > when + 3, x[:, None], np.where(pulse, rng.choice([-80, 0, 80], n)[:, None], 0)
        )
        v.main_y[:] = np.where(t > when + 3, y[:, None], 0)
        v.c_y[:] = rng.choice([0, 0, 80, -80], n)[:, None]
        if first is not None:
            v[:, : len(first)] = first
    res, _ = e.run(portable(d), motion=True)
    f, m = res.p[:, :, 0], res.p[:, :, 1]
    landed = (m.action_id[:, :-1] == move + 5) & (m.action_id[:, 1:] == 29)
    # Reject multiple landing frames and a return to the platform without contact.
    landed[:, 1:] &= m.action_id[:, :-2] == move
    land = landed.argmax(1)
    contact = (f.hitlag > 0) & (m.hitlag > 0) & (t < land[:, None])
    contact &= (
        ((f.action_id == 181) | (f.action_id == 205)) if shield else (f.percent > e.now.p[0].percent)
    )
    hit = contact.argmax(1)
    i = np.flatnonzero(
        (land > 0)
        & (hit > 0)
        & (m.action_id[:, 0] == move)
        & np.all((m.action_id == move) | (t >= land[:, None]), axis=1)
    )
    end = land[i] + 1
    if not len(i):
        return []
    p = m[i, end]
    q = f[i, end]
    exit_speed = p.speed_air_x_self * lip.sign
    gap = (p.pos_x - q.pos_x) * lip.sign
    distance = (p.pos_x - lip.x) * lip.sign
    ok = (exit_speed >= 0) & (exit_speed < 0.15) & (distance < 0.14) & (q.stocks == e.now.p[0].stocks)
    if shield:
        ok &= (q.shield_hp < e.now.p[0].shield_hp - 0.75) | (q.action_id == 205)
        if first is not None:
            ok = (exit_speed >= 0) & (exit_speed < 0.13) & (q.shield_hp > 59.2) & (q.on_ground == 1)
        ok &= (gap > 1.5) & (gap < 24) & (q.percent == e.now.p[0].percent)
    else:
        ok &= (q.hitstun > 0) & (abs(q.pos_y - lip.y) < 34) & (abs(gap) < 35)
    score = -(abs(exit_speed - 0.026) * 100 + abs(distance) * 45 + abs(gap - 13) * 0.5 + end * 0.2)
    if not shield:
        score += q.hitstun * 0.15 - abs(q.pos_y - lip.y - 6) * 0.25
    selected = []
    seen = set()
    for k in np.argsort(-score):
        if not ok[k]:
            continue
        key = (
            round(float(exit_speed[k]) * 120),
            round(float(gap[k]) * 0.8),
            round(float(q.pos_y[k]) * 0.5),
        )
        if key in seen:
            continue
        seen.add(key)
        j = i[k]
        selected.append(
            (
                float(score[k]),
                d[j, : end[k] + 1].copy(),
                int(hit[j] + 1),
                int(move),
                int(q.action_id[k]) == 205,
            )
        )
        if len(selected) >= 6:
            break
    return selected


def shield_chain(e, rng, lip, first, tries=70, size=320):
    """Depth first with sibling checkpoints. The final hit must break shield."""
    entries = []
    vary = bool(rng.integers(0, 2))

    def visit(prev):
        nonlocal tries
        if tries <= 0 or len(entries) >= 12:
            return False
        root = e.checkpoint()
        tries -= 1
        moves = [66, 68] if not entries else [68 if prev == 66 else 66, prev]
        if entries and vary and len(entries) in (2, 5):
            moves.insert(0, 65 if len(entries) == 2 else 69)
        for move in moves:
            branches = slip_options(e, rng, lip, move, size, first if not entries else None)
            for score, seq, contact, _, broken in branches[:3]:
                e.rollback(root)
                entries.append((int(e.now.frame) + contact, move, seq))
                e.advance(seq)
                if broken or visit(move):
                    return True
                entries.pop()
                e.rollback(root)
        return False

    return entries if visit(None) else []


def pursue(e, rng, lip, sequence, *, budget=48, limit=5, size=192):
    """Prefer distinct hitboxes, revisit end drift and the defender's DI on a dead end."""
    result = []
    best = -1
    route = []

    def visit(moves):
        nonlocal budget, result, best
        quality = 2 * len(set(moves)) + len(moves) + min(1.5, int(e.now.p[0].hitstun) / 20)
        if quality > best:
            best = quality
            result = list(route)
        if len(moves) >= limit and len(set(moves)) >= min(limit, 4):
            return True
        if len(moves) >= limit + 1 or budget <= 0:
            return False
        root = e.checkpoint()
        budget -= 1
        branches = []
        for m in [67, 69, 65, 66, 68]:
            if m == moves[-1]:
                continue
            options = slip_options(e, rng, lip, m, size, None, False)
            for score, line, at, move, _ in options[:4]:
                if at > int(e.now.p[0].hitstun):
                    continue
                branches.append((score + 15 * (m not in moves), line, at, move))
        for _, line, at, m in sorted(branches, key=lambda t: -t[0]):
            if budget <= 0:
                break
            e.rollback(root)
            route.append((int(e.now.frame) + at, m, line))
            e.advance(line)
            if visit(moves + [m]):
                return True
            route.pop()
        e.rollback(root)
        return False

    parent = e.checkpoint()
    visit(list(sequence))
    e.rollback(parent)
    return result


# Yoshi needs different inward and outward acceleration from Marth. Search
# the velocity change with the engine instead of using the Marth inverse.
def stadium_lip(p):
    """Nearest end of a side platform. Only a proposal for non-flat terrain."""
    if p.pos_y < 20 or p.pos_y > 32:
        return None
    direction = 1 if p.pos_x > 0 else -1
    outer = abs(p.pos_x) > 40
    x = direction * (55 if outer else 25)
    return Lip(x, direction if outer else -direction, 25.0001)


def nearest(sample, port):
    """Use the moving platform's current height and the correct lip direction."""
    p = sample.p[port]
    choices = []
    for left, right, y in geometry.platforms(sample):
        if not -5.1 <= p.pos_y - y <= 7.1:
            continue
        for x, sign in ((left, -1), (right, 1)):
            if abs(x - p.pos_x) <= 16.0:
                choices.append(Lip(x, sign, y + 0.0001))
    return min(choices, key=lambda lip: abs(lip.x - p.pos_x), default=None)


def entry_ports(sample):
    candidates = []
    for j, p in enumerate(sample.p):
        lip = nearest(sample, j)
        if lip is None:
            continue
        other = sample.p[1 - j]
        x = abs(lip.x - p.pos_x)
        if x > 11 or abs(lip.x - other.pos_x) > 29 or abs(lip.y - other.pos_y) > 24:
            continue
        cost = x + abs(lip.y - p.pos_y) + 0.21 * abs(other.pos_x - lip.x) - 3 * (p.action_id == 29)
        candidates.append((cost, j))
    return [j for cost, j in sorted(candidates)]


def cycle_options(e, rng, lip, port, *, size=768, length=18, limit=8):
    """Test one slip, strike, hitlag, one-frame landing and new slip.
    Use motion-time controller rows on either port and ordinary real-time
    inputs for the defender. Measure the actual landing and the hit.
    """
    import duels

    y = port
    g = 1 - y
    p = e.last.p[0, y]
    if p.on_ground or p.action_id != 29 or abs(p.pos_x - lip.x) > 1.7:
        return []
    yoshi = p.char_id == 14
    if not yoshi:
        length = max(length, 25)
    data = blank(size, length)
    # A sweep of the inward segment also includes independently perturbed
    # turns, so an intermediate stick value can win on a changed approach.
    ypad = data[:, :, y]
    frames = np.arange(length)[None]
    inward = rng.integers(1, 7, size)
    pull = rng.integers(23, 81, size)
    ix = np.arange(min(size, 6 * 58))
    pull[ix] = 23 + ix % 58
    inward[ix] = 1 + ix // 58
    drift = np.where(frames < inward[:, None], -pull[:, None], 80) * lip.sign
    mask = rng.random(size) < 0.22
    drift[mask] = rng.choice([-80, -64, -42, -30, 0, 32, 59, 80], (mask.sum(), length)) * lip.sign
    ypad.main_x[:] = drift
    # Vary hitbox axis too. Neutral aerial requires a neutral A press.
    if yoshi:
        up = rng.random(size) < 0.8
        ypad.c_y[up, 0] = 80
        ypad.buttons[~up, 0] = 256
        ypad.main_x[~up, 0] = 0
    else:
        # Weight actual startup and reach for the fighter on this port.
        # Late hitboxes are still allowed if they can meet the landing.
        profile = np.asarray(roster.attributes(int(p.char_id))[1:11]).reshape(5, 2)
        weights = (profile[:, 1] + 6) / np.maximum(3, profile[:, 0]) ** 1.25
        choice = rng.choice(np.arange(65, 70), size, p=weights / weights.sum())
        if p.char_id == 18:
            # A more precise proposal where the Marth drift model applies.
            for move, motion in DURATION.items():
                take = np.flatnonzero(choice == move)
                if not len(take):
                    continue
                candidates = flights(rng, p, lip, motion, len(take))
                if len(candidates):
                    ypad.main_x[take[: len(candidates)], :motion] = candidates
        ypad.buttons[choice == 65, 0] = 256
        ypad.main_x[choice == 65, 0] = 0
        face = 1 if p.facing else -1
        ypad.c_x[choice == 66, 0] = 80 * face
        ypad.c_x[choice == 67, 0] = -80 * face
        ypad.c_y[choice == 68, 0] = 80
        ypad.c_y[choice == 69, 0] = -80
        ypad.l[:, 10] = 76
    ypad.l[:, 4] = 76
    ypad.l[:, 7] = 76
    defender = data[:, :, g]
    # Choose independent SDI pulses with an escape preference. Avoid
    # walking into a hit before the swing. The hitlag test below decides.
    first = rng.integers(3, 8, size)
    amount = rng.integers(0, 4, size)
    pulse = (
        (frames >= first[:, None])
        & ((frames - first[:, None]) % 2 == 0)
        & (frames < (first + amount * 2)[:, None])
    )
    angles = rng.uniform(-np.pi, np.pi, size)
    x = np.rint(79.6 * np.cos(angles)).astype(int)
    dy = np.rint(79.6 * np.sin(angles)).astype(int)
    defender.main_x[:] = np.where(pulse, x[:, None], 0)
    defender.main_y[:] = np.where(pulse, dy[:, None], 0)
    late = frames > (first + 3)[:, None]
    defender.c_x[:] = np.where(late, rng.choice([-80, 0, 0, 80], size)[:, None], 0)
    defender.c_y[:] = np.where(late & (defender.c_x == 0), rng.choice([-80, 0, 80], size)[:, None], 0)
    parry = rng.random(size) < 0.15
    defender.buttons[parry, 4] = 32
    defender.r[parry, 4] = 140
    t, _ = e.run(portable(data), motion=2 - y)

    def landings(t):
        a = t.p.action_id[:, :, y]
        cycle = (a[:, :-2] >= 65) & (a[:, :-2] <= 69) & (a[:, 1:-1] == a[:, :-2] + 5) & (a[:, 2:] == 29)
        rows = np.arange(len(t))
        end = cycle.argmax(1) + 2
        h = (
            (t.h.kind[:, :, g] == 1)
            & (frames < end[:, None])
            & (t.h.action[:, :, g] >= 65)
            & (t.h.action[:, :, g] <= 69)
        )
        success = cycle.any(1) & h.any(1) & ~((t.h.kind[:, :, y] != 0) & (frames < end[:, None])).any(1)
        success &= duels.clean(e, t, (end + 1).astype(np.int32))
        edge = lip.x
        if lip.y < 0 and geometry.layout(e.now) == geometry.YOSHIS:
            edge = t.cloud_x[rows, end] + lip.sign * geometry.RANDALL_HALF_WIDTH
        success &= abs(t.p.pos_x[rows, end, y] - edge) < 1.7
        return rows, end, h, success

    rows, end, h, success = landings(t)
    # With the attack timed, branch on the actual hitlag. Half-presses
    # before the collision and arbitrary directions after release waste
    # almost all of a blind input sweep. Also try to reach the platform
    # or pass its edge during hitlag. Keep independent escapes in play.
    if length == 18 and size >= 160 and success.any():
        sample = np.flatnonzero(success)
        n = min(size // 3, len(sample) * 32)
        use = np.resize(rng.permutation(sample), n)
        hit = h[use].argmax(1)
        lag = t.p.hitlag[use, hit, g]
        frame = np.arange(length)[None, :]
        delta = frame - hit[:, None]
        victim = data[use].copy().view(np.recarray)
        body = victim[:, :, g]
        post = (delta > 0) & (delta <= lag[:, None])
        offset = rng.integers(0, 3, n)
        count = rng.integers(1, 5, n)
        rel = delta - 1 - offset[:, None]
        pulse = (rel >= 0) & (rel % 2 == 0) & (rel // 2 < count[:, None]) & post
        dx = rng.choice([-73, -56, -31, -24, 0, 0, 24, 31, 56, 73], n)
        dy = -np.rint(np.sqrt(79.6**2 - dx**2)).astype(int)
        body.main_x[post] = 0
        body.main_y[post] = 0
        body.main_x[pulse] = np.broadcast_to(dx[:, None], pulse.shape)[pulse]
        body.main_y[pulse] = np.broadcast_to(dy[:, None], pulse.shape)[pulse]
        body.c_x[post] = 0
        body.c_y[post] = -80
        # Handle launch DI separately from SDI.
        angle = rng.uniform(-np.pi, np.pi, n)
        release = hit + lag
        inside = release < length
        which = np.flatnonzero(inside)
        body.main_x[which, release[which]] = np.rint(79.6 * np.cos(angle[which]))
        body.main_y[which, release[which]] = np.rint(79.6 * np.sin(angle[which]))
        portable(body)
        # The worker already expanded the attacker's motion clock into
        # raw rows. Don't stretch the attacker's inputs a second time.
        more, _ = e.run(victim)
        data = np.concatenate([data, victim]).view(np.recarray)
        t = np.concatenate([t, more]).view(np.recarray)
        rows, end, h, success = landings(t)
    v = t.p[rows, end, g]
    exit = t.p[rows, end, y]
    # Preserve a range of escape positions, even if the next attack
    # would need an entirely different aerial.
    horizontal = abs(v.pos_x - exit.pos_x)
    height = v.pos_y - exit.pos_y
    grade = (
        0.14 * (v.percent - e.last.p.percent[0, g])
        - 0.24 * abs(height - 7)
        - 0.18 * abs(horizontal - 9)
        - 3 * abs(exit.speed_air_x_self)
        + 0.15 * np.minimum(horizontal, 13)
    )
    keys = [
        exit.speed_air_x_self * 100,
        horizontal * 2,
        height * 2,
        v.speed_x_attack * 10,
        v.speed_y_attack * 10,
    ]
    return [
        (
            float(grade[i]),
            data[i, : end[i] + 1].copy(),
            dict(
                hit=int(t.frame[i, h[i].argmax()]),
                landing=int(t.frame[i, end[i] - 1]),
                move=int(t.h.action[i, h[i].argmax(), g]),
                port=y,
                slip=int(t.frame[i, end[i]]),
                lip=float(lip.x),
            ),
        )
        for i in duels.diverse(success, grade, keys, limit)
    ]


def string(e, rng, *, port=None, width=4, links=6, size=768, work=None):
    """Branch on both position and exit velocity, dropping a failed link
    while preserving all completed prefixes. The caller can chase the exit.
    """
    import duels
    from contests import Route

    snap = e.checkpoint()
    port = e.match.chars.index(14) if port is None else port
    lip = nearest(e.now, port)
    if lip is None:
        return []
    routes = [Route(blank(0), 0.0, "platform", {"cycles": []})]
    complete = []
    try:
        for _ in range(links):
            next_step = []
            for route in routes:
                e.rollback(snap)
                if len(route.rows):
                    e.advance(route.rows)
                n = work.fit(size, 25) if work else size
                if n < 32:
                    break
                for grade, pads, meta in cycle_options(e, rng, lip, port, size=n):
                    next_step.append(
                        Route(
                            duels.join(route.rows, pads),
                            route.value + grade,
                            "platform",
                            dict(cycles=route.proof["cycles"] + [meta]),
                        )
                    )
            if not next_step:
                break
            next_step.sort(key=lambda r: -r.value)
            routes = next_step[:width]
            complete.extend(routes)
    finally:
        e.rollback(snap)
    return sorted(complete, key=lambda r: (-len(r.proof["cycles"]), -r.value))


def pursuit(e, rng, sequences, *, port=None, n=768, limit=4, work=None):
    """Resolve a body string against a real exit. Preserve a defender
    reversal if it beats a chase, even when a longer string was available.
    """
    import duels
    import proposals
    from contests import Route

    snap = e.checkpoint()
    y = e.match.chars.index(14) if port is None else port
    results = []
    try:
        for option in sequences[:limit]:
            e.rollback(snap)
            e.advance(option.rows)
            count = work.fit(n, 56) if work else n
            if count < 32:
                break
            data, t, m, _ = proposals.play(e, rng, count, 56, 0.22, chase=e.match.chars[y] != 14)
            p = t.p[:, -1]
            j = 1 - y
            clean = duels.clean(e, t, m)
            damage = t.h.kind[:, -1] == 1
            actual = damage.any(1)
            ok = clean & actual & (m < 51)
            moved = abs(e.last.p.pos_x[0, y] - p.pos_x[:, y])
            z = events.measure(e.last, t, m, threads=e.threads)
            score = (
                4 * (t.h.action[:, -1, j] != option.proof["cycles"][-1]["move"])
                + np.minimum(moved, 24) * 0.22
                + np.minimum(z.dmg.sum(1), 16) * 0.25
                - m * 0.24
                - z.whiff.sum(1) * 1.7
                + 2 * (z.last_stun[:, j] >= m - 1)
            )
            for i in duels.diverse(ok, score, [t.h.action[:, -1, j], t.h.action[:, -1, y]], 2):
                meta = dict(
                    option.proof,
                    exit_hit=int(t.frame[i, -1]),
                    chased=round(float(moved[i]), 2),
                    response=t.h.action[i, -1].tolist(),
                )
                results.append(
                    Route(
                        duels.join(option.rows, duels.clamp(data[i, : m[i]].copy())),
                        option.value + float(score[i]),
                        "platform",
                        meta,
                    )
                )
        # Challenge the fastest chase without disturbing the preceding
        # cancellations. Give the defender the same chance on either port.
        if results:
            import reversal

            best = max(results, key=lambda r: r.value)
            e.rollback(snap)
            begin = best.proof["cycles"][-1]["slip"] - int(e.now.frame)
            if best.proof["response"][1 - y] and not best.proof["response"][y]:
                e.advance(best.rows[:begin])
                budget = work if work is not None else duels.Budget(e, 13500)
                reply = reversal.respond(e, best.rows[begin:], 1 - y, budget)
                if reply:
                    mark = reply.evidence
                    moves = [0, 0]
                    moves[y] = mark["move"]
                    meta = dict(
                        best.proof,
                        exit_hit=mark["reply"],
                        chased=mark["pursuit"],
                        response=moves,
                        reversal=mark,
                    )
                    results.append(
                        Route(
                            duels.join(best.rows[:begin], reply.rows),
                            best.value + reply.gain,
                            "platform",
                            meta,
                        )
                    )
    finally:
        e.rollback(snap)
    return sorted(results, key=lambda r: -r.value)


def slip_starts(e, rng, *, port=None, size=512, limit=5, length=36):
    """Look for a controllable slip on either platform. Finger the edge
    with a light walk, alter a landing, or take a clash into the corner.
    """
    import proposals
    import duels

    y = e.match.chars.index(14) if port is None else port
    g = 1 - y
    p = e.last.p[0, y]
    lip = nearest(e.now, y)
    if lip and p.action_id == 29 and abs(p.pos_x - lip.x) < 0.5:
        return [blank(0)]
    if lip is None or abs(p.pos_x - lip.x) > 16:
        return []
    n = size
    d = blank(n, length)
    s = proposals.propose(rng, n)
    s.style[:, y] = -2
    s.delay[:, g] = rng.integers(0, 12, n)
    s.style[:, g] = rng.choice(
        [proposals.STAND, proposals.RUN_IN, proposals.PIVOT, proposals.JC, proposals.PARRY], n
    )
    target = d[:, :, y]
    dx = lip.sign
    go = rng.choice([0, 23, 28, 32, 46, 60, 80, 80], n) * dx
    brake = rng.integers(0, 19, n)
    frames = np.arange(length)[None]
    target.main_x[:] = np.where(
        frames < brake[:, None], go[:, None], rng.choice([0, 23, 30, 40, 45, 80, 80], n)[:, None] * dx
    )
    trigger = frames % 5 == 2
    if 65 <= p.action_id <= 69:
        target.l[:] = np.where(trigger, 74, 0)
    if p.hitstun:
        target.r[np.arange(n), rng.integers(0, 9, n)] = 140
    # Also test jointly timed clanks, techs and chases.
    k = n // 3
    s[:k] = proposals.propose(rng, k)
    proposals.converge(rng, e.now, s[:k], length)
    t, m = e.run(d, scripts=s)
    jumper, opponent = t.p[:, :, y], t.p[:, :, g]
    prior = np.concatenate([np.full((n, 1), bool(p.on_ground)), jumper.on_ground[:, :-1]], axis=1)
    edge, height = lip.x, lip.y
    if geometry.layout(e.now) == geometry.FOUNTAIN and abs(lip.x) > 18:
        height = geometry.fountain_height(t.left if lip.x < 0 else t.right)
    if lip.y < 0 and geometry.layout(e.now) == geometry.YOSHIS:
        edge = t.cloud_x + lip.sign * geometry.RANDALL_HALF_WIDTH
        height = t.cloud_y
    eligible = (
        (jumper.action_id == 29)
        & (prior > 0)
        & (abs(jumper.pos_x - edge) < 0.56)
        & (abs(jumper.pos_y - height) < 0.3)
        & (abs(jumper.speed_air_x_self) < 0.24)
        & (abs(opponent.pos_x - jumper.pos_x) < 18)
        & (abs(opponent.pos_y - jumper.pos_y) < 20)
    )
    select = eligible.argmax(1)
    index = np.arange(n), select
    legal = eligible.any(1) & duels.clean(e, t, (select + 1).astype(np.int32))
    grade = -abs(jumper.speed_air_x_self[index]) * 12 - 0.1 * select + 3 * (opponent.hitstun[index] > 4)
    keys = [
        jumper.speed_air_x_self[index] * 150,
        jumper.pos_x[index] * 50,
        opponent.pos_x[index] * 2,
        opponent.action_id[index],
    ]
    return [duels.clamp(d[i, : select[i] + 1].copy()) for i in duels.diverse(legal, grade, keys, limit)]


def convert_lip(e, rng, *, port=None, size=512, width=2, links=5, limit=3, work=None):
    import duels

    snap = e.checkpoint()
    options = []
    try:
        n = work.fit(size, 36) if work else size
        if n < 32:
            return []
        for entry in slip_starts(e, rng, port=port, size=n, limit=limit):
            e.rollback(snap)
            if len(entry):
                e.advance(entry)
            cycle_work = None
            if work:
                remaining = work.cap - work.used
                cycle_work = duels.Budget(e, remaining - min(remaining // 3, size * 56))
            cycles = string(e, rng, port=port, width=width, links=links, size=size, work=cycle_work)
            if not cycles:
                continue
            for opt in pursuit(e, rng, cycles, port=port, n=size, limit=width, work=work):
                opt.rows = duels.join(entry, opt.rows)
                options.append(opt)
            if options and len(options[-1].proof["cycles"]) >= 3:
                break
    finally:
        e.rollback(snap)
    return sorted(options, key=lambda r: -r.value)


def glimpses(trace, count, stats, *, limit=4):
    """Notice a slip during a routine rollout, before the first collision.
    Throw away both controllers beyond the slip. Require the two players to
    have reached the actual platform lip, with no inferred position reset.
    """
    candidates = []
    for j in (0, 1):
        selected = np.flatnonzero(
            ((stats["flags"][:, j] & events.SLIP) != 0)
            & (stats.miss.sum(1) == 0)
            & (stats.clumsy.sum(1) < 5)
        )
        if not len(selected):
            continue
        p = trace.p[selected, :, j]
        v = trace.p[selected, :, 1 - j]
        ready = (
            (p.action_id[:, 1:] == 29)
            & (p.on_ground[:, :-1] > 0)
            & ((p.pos_y[:, 1:] > 3) | (trace.stage_id[selected, 1:] == geometry.Stage.YOSHIS_STORY))
            & (abs(p.speed_air_x_self[:, 1:]) < 0.43)
            & (abs(p.pos_x[:, 1:] - v.pos_x[:, 1:]) < 19)
            & (abs(p.pos_y[:, 1:] - v.pos_y[:, 1:]) < 17)
            & (np.arange(1, p.shape[1])[None, :] < np.minimum(46, count[selected, None] - 1))
        )
        for r, start in np.argwhere(ready):
            n = int(selected[r])
            at = int(start + 1)
            position = trace[n, at]
            lip = nearest(position, j)
            player = position.p[j]
            if not lip or abs(player.pos_x - lip.x) > 0.64 or abs(player.pos_y - lip.y) > 0.32:
                continue
            score = (
                0.05 * at
                + 8.0 * abs(player.speed_air_x_self)
                + 0.1 * abs(player.pos_x - position.p[1 - j].pos_x)
                - 2.5 * (position.p[1 - j].hitstun > 2)
            )
            candidates.append((score, n, at, j, lip.x))
    used = set()
    results = []
    for score, n, at, j, x in sorted(candidates):
        p = trace.p[n, at, j]
        key = (j, x, int(30 * p.speed_air_x_self), int(trace.p.pos_x[n, at, 1 - j] // 3))
        if key in used:
            continue
        used.add(key)
        results.append((j, n, at + 1))
        if len(results) >= limit:
            break
    return results


def branch(e, rng, work, batch, *, fast):
    """Look for immediate cycles and preserve promising in-flight slips."""
    import duels

    pads, trace, count, stats = batch
    start = e.checkpoint()
    try:
        size, width = (384, 2) if fast else (896, 5)
        opts = []
        heads = [(port, None, 0) for port in entry_ports(e.now)]
        heads += glimpses(trace, count, stats, limit=3 if fast else 6)
        for port, n, steps in heads:
            if work.fit(32, 56) < 32:
                break
            e.rollback(start)
            if steps:
                approach = duels.clamp(pads[n, :steps].copy())
                lead = e.advance(approach)
                if len(lead) != steps or e.now.tobytes() != trace[n, steps - 1].tobytes():
                    continue
            fresh = convert_lip(e, rng, port=port, size=size, width=width, links=6, work=work)
            for route in fresh:
                if steps:
                    route.rows = duels.join(approach, route.rows)
                route.proof.update(
                    entered=int(start.last.frame[0] + steps), fighter=int(e.now.p[port].char_id)
                )
                opts.append(route)
            if any(len(r.proof["cycles"]) >= 3 for r in fresh):
                break
        return sorted(opts, key=lambda r: (-len(r.proof["cycles"]), -r.value))
    finally:
        e.rollback(start)
