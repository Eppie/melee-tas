"""Move during shield freeze to make an otherwise short counter-grab connect."""

import numpy as np

import duels
import events as ev
import initiative


def samples(e, j, d, counts, work, fast):
    """Keep real out-of-shield attempts, varying only stick X during the freeze."""
    lag = int(e.now.p[j].hitlag)
    if not 2 <= lag <= 14 or e.now.p[j].action_id != 181:
        return
    steps = min(32, d.shape[1])
    tap = (d.buttons[:, lag:steps, j] & 16) != 0
    used = (np.arange(lag, steps) < counts[:, None]) & tap
    valid = np.flatnonzero(used.any(1))
    if not len(valid):
        return
    limit = work.fit(144 if fast else 376, steps * 2)
    if limit < 10:
        return
    # The opponent can cross during the attack. Try both directions.
    # A single stick pulse is a more useful comparison than several.
    count = min(limit, len(valid) * 10)
    x = np.arange(count)
    source = valid[(x * 13 + x // 10) % len(valid)]
    data = duels.clamp(d[source, :steps].copy().view(np.recarray))
    direction = (1 - 2 * (x % 2)) * 80
    phase = x % 10 // 2
    zero = data.copy()
    zero.main_x[:, :lag, j] = 0
    values = zero.main_x[:, :lag, j].copy()
    values[x, np.choose(phase, [0, min(1, lag - 1), max(0, lag - 2), 0, 0])] = direction
    mult = x[phase == 3]
    values[mult, ::2] = direction[mult, None]
    selected = x[phase == 4]
    values[selected] = data.main_x[selected, :lag, j]
    data.main_x[:, :lag, j] = values
    group = duels.join(data, zero)
    t, m = e.run(group, stop=1)
    z = ev.measure(e.last, t, m, threads=e.threads)
    attempted = (z["flags"][:count, 1 - j] & ev.GRAB) != 0
    actual = (t.p.action_id[:count, -1, j] >= 212) & (t.p.action_id[:count, -1, j] <= 217)
    # Compare the same move on the same animation frame. Neither player
    # can take an unrelated hit before the catch in the alternate line.
    at = np.maximum(0, m[:count] - 2)
    left = t.p[x, at, j]
    right = t.p[x + count, at, j]
    eligible = (
        attempted
        & actual
        & initiative.clean(z[:count])
        & (m[:count] > lag + 1)
        & (counts[source] >= m[:count])
        & (m[count:] >= m[:count])
        & np.isin(left.action_id, [212, 214])
        & (left.action_id == right.action_id)
        & (left.action_frame == right.action_frame)
        & (t.p.action_id[x + count, at + 1, j] == left.action_id)
        & ~np.isin(t.p.action_id[x + count, at + 1, 1 - j], [223, 226, 275])
    )
    delta = t.p.pos_x[:count, lag - 1, j] - t.p.pos_x[count:, lag - 1, j]
    eligible &= abs(delta) > 0.25
    score = (
        -(np.count_nonzero(values, axis=1) * 4 + m[:count] * 0.38) + np.minimum(abs(delta), 12) * 0.18
    )
    for q in duels.diverse(
        eligible, score, [left.action_id, at, delta, t.p.pos_x[x, at, 1 - j] // 4], 5
    ):
        best = initiative.grips((data[q : q + 1], t[q : q + 1], m[q : q + 1], z[q : q + 1]), 1)
        if not best:
            continue
        grip = best[0]
        origin = int(e.now.frame) + 1
        control = initiative.difference(zero[q, : m[q]], grip.rows, origin, j)
        if not control:
            continue
        grip.evidence["shield_shift"] = dict(
            distance=round(float(delta[q]), 3),
            control=control,
            catch_without=False,
            action=int(left.action_id[q]),
            lag=lag,
        )
        return grip


def confirm(e, rows, j, catch, tag):
    """Compare from just after impact. Retain the actual grab and all later controls."""
    first = int(e.now.frame) + 1
    lag = int(e.now.p[j].hitlag)
    i = catch - first
    if not (
        1 < lag <= 14 and lag == tag["lag"] and e.now.p[j].action_id == 181 and lag < i < len(rows)
    ):
        return
    neutral = rows.copy().view(np.recarray)
    neutral.main_x[:lag, j] = 0
    if not tag["control"] or tag["control"] != initiative.difference(neutral, rows, first, j):
        return
    t, m = e.run(np.stack((rows, neutral)))
    if m.min() != len(rows):
        return
    shifted, plain = t[0], t[1]
    delta = shifted.p.pos_x[lag - 1, j] - plain.p.pos_x[lag - 1, j]
    if abs(delta) < 0.25 or abs(delta - tag["distance"]) > 0.002:
        return
    move = tag["action"]
    if not (
        move in (212, 214)
        and (t.p.action_id[:, i - 1, j] == move).all()
        and shifted.p.action_frame[i - 1, j] == plain.p.action_frame[i - 1, j]
        and shifted.p.action_id[i, 1 - j] in (223, 226, 275)
        and plain.p.action_id[i, j] == move
    ):
        return
    # Require the original grab to end or be interrupted before the
    # alternate tape ends. A later active frame catching is still a grab.
    left = np.flatnonzero(plain.p.action_id[i:, j] != move)
    if not len(left):
        return
    end = i + int(left[0])
    if (
        np.isin(plain.p.action_id[: end + 1, 1 - j], [223, 226, 275]).any()
        or np.isin(plain.p.action_id[end, j], [213, 215, 216, 217])
        or plain.h.kind[: i + 1].any()
    ):
        return
    return first + end


def check(e, rows, proof):
    """Replay the guard, then hold everything but shield DI fixed through the miss."""
    start = int(e.now.frame)
    after = proof["shield"]["contact"] - start
    if not 0 < after < proof["catch"] - start < len(rows):
        return
    saved = e.checkpoint()
    try:
        e.advance(rows[:after])
        return confirm(e, rows[after:], proof["holder"], proof["catch"], proof["shield_shift"])
    finally:
        e.rollback(saved)


# At the start of the guard the same input controls the location of
# the bubble. After impact the horizontal stick can move the player.
TILTS = np.array(
    [[45, 0], [-45, 0], [0, 45], [0, -45], [32, 32], [32, -32], [-32, 32], [-32, -32]], dtype=np.int8
)


def aimed(played, neutral, trace, k):
    """One movement input on the first shield frame changes a hit to a block."""
    if len(played) < 3 or len(trace[0]) != len(played):
        return
    # An early release or a change of trigger pressure isn't an angled guard.
    changed = np.argwhere(np.asarray(played) != np.asarray(neutral))
    if changed.tolist() != [[len(played) - 2, k]]:
        return
    before = neutral[-2:, k]
    if not (
        (before["buttons"] == 32).all()
        and (before["r"] == 140).all()
        and not any(before[f].any() for f in ("main_x", "main_y", "c_x", "c_y", "l"))
    ):
        return
    if any(played[-2, k][f] != before[0][f] for f in ("buttons", "r", "l", "c_x", "c_y")):
        return
    p = trace.p
    h = trace.h[:, -1]
    if not (
        (p.action_id[:, -2, k] == 182).all()
        and (p.action_id[:, -3, k] != 182).all()
        and p.action_id[0, -1, k] == 181
        and p.shield_hp[0, -2, k] - p.shield_hp[0, -1, k] < 0.4
        and h.kind[1, k] == 1
        and h.source[1, k] == 1 - k
        and not h.kind[1, 1 - k]
        and not h.kind[0].any()
        and p.percent[1, -1, k] - p.percent[1, -2, k] >= 2
        and np.array_equal(p.pos_x[0], p.pos_x[1])
        and np.array_equal(p.pos_y[0], p.pos_y[1])
    ):
        return
    return dict(
        frame=int(trace.frame[0, -2]), stick=[int(played[-2, k][f]) for f in ("main_x", "main_y")]
    )


def angle(e, batch, work, *, fast):
    """Look for a hit through a centered full shield, then move only the bubble."""
    from arena import blank

    pads, t, m, z = batch[:4]
    n = min(pads.shape[1], 54)
    limit = work.fit(80 if fast else 224, n)
    if not limit:
        return
    h = t.h[:, -1]
    k = h.kind.argmax(1)
    i = np.arange(len(m))
    start = t.p[i, np.maximum(0, m - 3), k]
    eligible = (
        initiative.clean(z)
        & (m >= 4)
        & (m <= n)
        & (h.kind.sum(1) == 1)
        & (h.source[i, k] == 1 - k)
        & (z.dmg[i, k] >= 2)
        & (start.on_ground != 0)
        & (start.hitlag == 0)
        & (start.hitstun == 0)
        & np.isin(start.action_id, [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 39, 40, 41])
    )
    select = np.flatnonzero(eligible)
    if not len(select):
        return
    if len(select) > limit:
        rank = 0.12 * np.minimum(13, z.dmg[i, k]) - 0.02 * m
        select = np.array(
            list(
                duels.diverse(
                    eligible,
                    rank,
                    [k, h.action[i, k], start.action_id, m // 3, start.pos_x // 3],
                    limit,
                )
            )
        )
    data = duels.clamp(pads[select, :n].copy().view(np.recarray))
    r = np.arange(len(data))
    port = k[select]
    at = m[select] - 1
    for tick in (at - 1, at):
        loc = r, tick, port
        data[loc] = blank(1)[0, 0]
        data.buttons[loc] = 32
        data.r[loc] = 140
    trial, c = e.run(data, stop=1)
    # Limit the second round to cases where full shield really did lose.
    poke = (
        (c == at + 1)
        & (trial.p.action_id[r, at - 1, port] == 182)
        & (trial.h.kind[r, at, port] == 1)
        & (trial.h.source[r, at, port] == 1 - port)
        & (trial.h.kind[r, at, 1 - port] == 0)
    )
    for idx in np.flatnonzero(poke)[:5]:
        k = int(port[idx])
        steps = int(at[idx]) + 1
        if work.fit(len(TILTS) + 1, steps) <= len(TILTS):
            return
        pair = np.repeat(data[idx : idx + 1, :steps], 1 + len(TILTS), axis=0).view(np.recarray)
        pair[1:, -2, k]["main_x"], pair[1:, -2, k]["main_y"] = TILTS.T
        both, length = e.run(pair, stop=1)
        summary = ev.measure(e.last, both, length)
        valid = (length == steps) & initiative.clean(summary)
        if not valid[0]:
            continue
        for q in np.flatnonzero(valid & ((summary["flags"][:, k] & ev.PS) != 0)):
            proof = aimed(pair[q], pair[0], both[[q, 0]], k)
            if not proof:
                continue
            contact = int(e.now.frame) + steps
            return initiative.Start(
                pair[q].copy(),
                k,
                dict(
                    origin="guard",
                    defender=k,
                    action=181,
                    contact=contact,
                    grab=False,
                    avoided=int(summary.move[0, k]),
                    damage=round(float(summary.dmg[0, k]), 2),
                    tilt=proof,
                    control=initiative.difference(pair[0], pair[q], int(e.now.frame) + 1, k),
                    crossed=False,
                ),
            )
