"""Find a throw that requires the attacker to follow the defender's DI.

Search both flight paths separately. Test the two pursuits against the two
defenses. Between columns ONLY one sample on the victim's main stick
changes. Both pursuits must start identically through visible separation.
"""

import numpy as np
from arena import blank
import duels
import events as ev
import initiative
import proposals
import reads

STICKS = np.rint(
    np.c_[np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8)] * 80
).astype(np.int8)


def angles(e, release, j):
    """Given a checkpoint two rows before the release, find two distinct flights."""
    k = 1 - j
    rows = np.repeat(release[None], len(STICKS), axis=0).view(np.recarray)
    rows.main_x[:, 0, k], rows.main_y[:, 0, k] = STICKS.T
    duels.clamp(rows)
    t, m = e.run(rows)
    y = t.p[:, 1, k]
    valid = (
        (m == 2)
        & (y.hitstun > 0)
        & (t.done[:, 1] == 0)
        & np.isin(t.p.action_id[:, 1, j], range(219, 223))
    )
    if valid.sum() < 2:
        return
    vel = np.c_[y.speed_x_attack, y.speed_y_attack]
    dist = np.linalg.norm(vel[:, None] - vel, axis=2)
    dist[~(valid[:, None] & valid)] = 0
    a, b = np.unravel_index(dist.argmax(), dist.shape)
    if dist[a, b] < 0.34:
        return
    # Prefer the longer displacement on screen over a defender steering
    # back toward the thrower. The matching test still needs both paths.
    separation = t.p.pos_x[:, 1, k] - t.p.pos_x[:, 1, j]
    facing = np.sign(separation)
    if (facing[a] * vel[a, 0]) < (facing[b] * vel[b, 0]):
        a, b = b, a
    return rows[[a, b]], vel[[a, b]]


def responses(e, rng, j, n, steps):
    """Different aerial pursuits, tech chases and landings after release."""
    rows, t, m, _ = proposals.play(e, rng, n, steps, chase=True, contest=False)
    z = ev.measure(e.last, t, m, threads=e.threads)
    k = 1 - j
    h = t.h[:, -1, k]
    ok = initiative.clean(z) & (h.kind == 1) & (h.source == j) & (z.dmg[:, j] == 0) & (z.dmg[:, k] >= 2)
    ok &= (m >= 9) & (z.whiff.sum(1) <= 1) & ~np.isin(h.action, range(219, 223))
    if not ok.any():
        return
    pos = t.p[:, -1]
    rush = np.clip((48 - m) * 0.11, -2, 2)
    motion = z.stride[:, j]
    tech = (z["flags"][:, k] & (ev.TECH | ev.WALL | ev.SLIDE | ev.METEOR)) != 0
    skill = (z["flags"][:, j] & (ev.PIVOT | ev.EC | ev.WAVE | ev.NIL | ev.TEETER | ev.LEDGEDASH)) != 0
    score = (
        2.5 * tech
        + 2.0 * skill
        + 0.12 * np.minimum(motion, 25)
        + rush
        + 0.19 * np.minimum(z.dmg[:, k], 15)
        - 0.3 * z.idle.sum(1)
        - 0.22 * z.whiff.sum(1)
    )
    q = list(duels.diverse(ok, score, [h.action, m // 4, pos.pos_x[:, k] // 5, tech, skill], 20))
    return rows[q], t[q], m[q], score[q]


def cross(e, release, replies, j, work, *, count):
    """Cross only the pursuit, preserving a single defender after the launch."""
    (d, t, m, s), (other, u, earlier, alt) = replies
    k = 1 - j
    a, b = np.indices((len(m), len(earlier))).reshape(2, -1)
    lead = m[a] - earlier[b]
    # Limit how long a missed attack is tested with neutral inputs.
    ok = (lead >= 0) & (lead <= 10)
    left = t.p[a, -1, k]
    right = u.p[b, -1, k]
    apart = np.hypot(left.pos_x - right.pos_x, left.pos_y - right.pos_y)
    ok &= apart >= 5
    score = s[a] + 0.38 * alt[b] + 0.10 * np.minimum(apart, 36) - 0.09 * lead
    fresh = t.h.action[a, -1, k] != u.h.action[b, -1, k]
    q = list(duels.diverse(ok, score + fresh, [a, u.h.action[b, -1, k], lead // 3], count))
    if not q:
        return
    a, b = a[q], b[q]
    size = int(m[a].max())
    n = min(len(q), (work.cap - work.used - size - 2) // (4 * (size + 2)))
    if n < 1:
        return
    a, b = a[:n], b[:n]
    # The first difference in position is measured from the actual flight,
    # never from a proposed input. The crossed simulation checks it again.
    moved = (
        np.hypot(
            t.p.pos_x[a, :size, k] - u.p.pos_x[b, :size, k],
            t.p.pos_y[a, :size, k] - u.p.pos_y[b, :size, k],
        )
        > 0.25
    )
    split = moved.argmax(1)
    lhs = blank(n, size + 2)
    lhs[:, :2] = release[0]
    lhs[:, 2:] = d[a, :size]
    rhs = lhs.copy()
    rhs[:, :2] = release[1]
    at = np.arange(size)
    use = (at > split[:, None]) & (at < earlier[b, None])
    rhs[:, 2:, j][use] = other[b, :size, j][use]
    rhs[:, 2:, j][at >= earlier[b, None]] = blank(1)[0, 0]
    duels.clamp(lhs)
    duels.clamp(rhs)
    ok, timeseries, _, z, shift = reads.matrix(e, lhs, rhs, j, m[a], split, launch=True)
    # A body hit during the throw isn't a second decision. Require a
    # fresh action and a real change of position from the thrower.
    ok &= (z.stride[:, 0, j] >= 7) | (np.ptp(timeseries.p.pos_y[:, 0, :, j], axis=1) >= 10)
    ok &= ~np.isin(timeseries.h.action[:, 3, -1, k], range(219, 223))
    if not ok.any():
        return
    merit = score[q[:n]] + np.minimum(shift, 25) * 0.12
    p = int(np.argmax(np.where(ok, merit, -np.inf)))
    length = int(m[a[p]]) + 2
    selected = lhs[p, :length]
    control = rhs[p, :length]
    first = int(e.now.frame) + 1
    last = timeseries[p, 0, -1]
    second = timeseries[p, 3, -1]
    tech = bool(z["flags"][p, 0, k] & ev.TECH)
    proof = dict(
        origin="read",
        player=j,
        starter=int(last.h["action"][k]),
        contact=int(last.frame),
        reveal=first + 2 + int(split[p]),
        separation=round(float(shift[p]), 3),
        damage=round(float(z.dmg[p, 0, k]), 2),
        travel=round(float(z.stride[p, 0, j]), 2),
        tech=tech,
        alternative=dict(
            contact=int(second.frame),
            move=int(second.h["action"][k]),
            attack=initiative.difference(control, selected, first, j),
            defense=initiative.difference(control, selected, first, k),
        ),
    )
    return selected, proof


def try_pair(e, rng, option, work, *, fast):
    """Start at the common prefix. Return a launch and its earned first attack."""
    import foresight

    j = option.actor
    if len(option.rows) < 4:
        return
    prefix = option.rows[:-2]
    steps = 66
    n = work.fit(324 if fast else 768, steps * 3)
    if n < 100 or work.cap - work.used < len(prefix) + 8000 + n * steps * 2:
        return
    saved = e.checkpoint()
    try:
        e.advance(prefix)
        start = e.checkpoint()
        pair = angles(e, option.rows[-2:], j)
        if pair is None:
            return
        releases, velocity = pair
        results = []
        for release in releases:
            e.rollback(start)
            e.advance(release)
            answer = responses(e, rng, j, n, steps)
            if not answer:
                return
            results.append(answer)
        for a, b in ((0, 1), (1, 0)):
            e.rollback(start)
            result = cross(
                e, releases[[a, b]], [results[a], results[b]], j, work, count=48 if fast else 128
            )
            if not result:
                continue
            rows, proof = result
            evidence = dict(
                option.evidence, velocity=np.round(velocity[a].astype(float), 2).tolist(), pursuit=proof
            )
            base = initiative.Start(duels.join(prefix, rows[:2]), j, evidence, option.priority)
            e.advance(rows[:2])
            reply = rows[None, 2:].copy().view(np.recarray)
            t, m = e.run(reply, stop=1)
            z = ev.measure(e.last, t, m)
            choices = foresight.extend(e, base, (reply, t, m, z), 1)
            if choices and not choices[0].links[-1]["tick"]:
                return choices[0]
    finally:
        e.rollback(saved)


def develop(e, rng, starts, work, *, fast, width):
    """Use a fraction of the existing proposal budget to test alternate escapes."""
    launches = [x for x in starts if x.family == "capture"]
    if not launches:
        return starts

    # Keep launches with different flight angles, favoring reachable height.
    # No fighter IDs or fixed throw directions are needed.
    def opportunity(x):
        vx, vy = x.evidence["velocity"]
        earned = "shield" in x.evidence or "shield_choice" in x.evidence
        return 2.0 * earned + 0.4 * x.priority - 0.7 * abs(vx) - 0.34 * abs(vy)

    routes = []
    cap = work.used + int((work.cap - work.used) * (0.34 if fast else 0.46))
    # A defensible grab might have no DI split. Give the best ordinary
    # launch a chance in that case, within the original frame allowance.
    tries = (
        (1 + any("shield_choice" in x.evidence for x in launches)) if fast else (3 if width <= 6 else 5)
    )
    for entry in sorted(launches, key=opportunity, reverse=True)[:tries]:
        if work.used >= cap:
            break
        sub = duels.Budget(e, cap - work.used)
        trial = (
            np.random.Generator(rng.bit_generator.jumped())
            if "shield_choice" in entry.evidence
            else rng
        )
        advanced = try_pair(e, trial, entry, sub, fast=fast)
        if advanced:
            routes.append(advanced)
            if len(routes) >= (2 if width >= 6 else 1):
                break
    pool = (routes + starts)[:width]
    if not any("shield_choice" in x.evidence for x in pool):
        alternate = next((x for x in starts if "shield_choice" in x.evidence), None)
        if alternate is not None and len(pool) > len(routes):
            pool[-1] = alternate
    return pool


def verify(e, rows, proof):
    """Check the release timing and both chases on a final input stream."""
    sub = proof["pursuit"]
    j = proof["holder"]
    k = 1 - j
    start = int(e.now.frame) + 1
    at = proof["release"] - 1 - start
    hit = sub["contact"] - start
    if (
        not (0 <= at < hit - 2 and hit < len(rows))
        or j != sub["player"]
        or proof["replies"][0]["frame"] != sub["contact"]
        or proof["replies"][0]["move"] != sub["starter"]
    ):
        return False
    saved = e.checkpoint()
    try:
        e.advance(rows[:at])
        tape = rows[at : hit + 1]
        if not reads.verify(e, tape, sub, launch=True):
            return False
        other = initiative.restore(tape, proof["release"] - 1, k, sub["alternative"]["defense"])
        t, m = e.run(np.stack([tape[:2], other[:2]]))
        launch = t.p[:, 1, k]
        velocity = np.c_[launch.speed_x_attack, launch.speed_y_attack]
        return bool(
            np.all(m == 2)
            and (launch.hitstun > 0).all()
            and (t.p.action_id[:, 1, j] == proof["throw"]).all()
            and np.linalg.norm(velocity[0] - velocity[1]) >= 0.34
            and np.allclose(velocity[0], proof["velocity"], atol=0.01)
        )
    finally:
        e.rollback(saved)
