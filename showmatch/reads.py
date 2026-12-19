"""Build an exchange where a change on defense requires a different pursuit.

Try two hits found from the same prefix. Lock the two attacking controllers
together until the defense has produced visibly different positions. Then
play all four combinations. The two original pairings must land and the two
crosses must miss through the later contact. This says nothing about other
responses or about the frames after that contact.
"""

import numpy as np
from arena import blank
import duels
import events as ev
import geometry
import initiative
import proposals as pr


def pairs(e, batch, j, limit):
    """Choose candidate lines with separation during the chase, before contact."""
    _, t, m, z = batch[:4]
    p = t.p
    k = 1 - j
    h = t.h[:, -1, k]
    q = p[:, -1, j]
    v = p[:, -1, k]
    origin = e.now.p[k]
    edge = geometry.layout(e.now).edge
    ok = (
        (h.kind == 1)
        & (h.source == j)
        & (z.dmg[:, k] >= 2)
        & (z.dmg[:, j] == 0)
        & (z.miss.sum(1) == 0)
        & (z.death_at.sum(1) == 0)
        & (z.halo.sum(1) == 0)
        & (z.clumsy.sum(1) <= 6)
        & (z.whiff.sum(1) <= 1)
        & (m >= 10)
        & (m <= 64)
    )
    if ok.sum() < 2:
        return None
    reach = z.stride[:, j]
    up = np.abs(q.pos_y - e.now.p[j].pos_y)
    sign = np.sign(origin.pos_x - e.now.p[j].pos_x)
    away = sign * (v.pos_x - origin.pos_x)
    outside = (np.abs(q.pos_x) > edge) | (q.pos_y < -5)
    twist = (z["flags"][:, k] & (ev.SLIDE | ev.METEOR | ev.WALL | ev.TECH | ev.LEDGE)) != 0
    rush = np.maximum(0, (48.0 - m) / 25)
    score = (
        0.095 * np.minimum(45, reach)
        + 1.35 * outside
        + 1.6 * rush
        + 0.15 * np.minimum(z.dmg[:, k], 14)
        + twist * 2.5
        + 0.045 * np.minimum(30, up)
        - 0.095 * np.maximum(0, m - 48)
        - 0.5 * z.idle.sum(1)
    )
    ids = np.array(
        list(duels.diverse(ok, score, [h.action, v.pos_x // 4, v.pos_y // 4, m // 5], 52)), dtype=int
    )
    a, b = np.indices((len(ids), len(ids))).reshape(2, -1)
    a, b = ids[a], ids[b]
    length = m[a] - m[b]
    # Display the pursuit with the greater reach and the later hit.
    # No target running out of a safe position into a stationary attack.
    valid = (length >= 0) & (length <= 9) & (a != b)
    valid &= ((reach[a] >= 10) | (up[a] >= 12)) & ((away[a] > 6) | twist[a] | outside[a] | (up[a] > 13))
    dist = np.hypot(v.pos_x[a] - v.pos_x[b], v.pos_y[a] - v.pos_y[b])
    valid &= dist > 3.8
    merit = score[a] + 0.17 * np.minimum(21, dist) - 0.11 * length
    merit += 1.3 * (h.action[a] != h.action[b]) + 0.3 * score[b]
    ix = list(
        duels.diverse(
            valid, merit, [a, h.action[b], v.pos_x[b] // 9, v.pos_y[b] // 8, length // 4], limit
        )
    )
    if not ix:
        return None
    a, b = a[ix], b[ix]
    steps = np.arange(p.shape[1])
    visible = np.hypot(p.pos_x[a, :, k] - p.pos_x[b, :, k], p.pos_y[a, :, k] - p.pos_y[b, :, k]) > 0.25
    visible &= steps < m[b, None] - 3
    pick = visible.any(1)
    if not pick.any():
        return None
    return a[pick], b[pick], visible[pick].argmax(1), merit[ix][pick]


def observations(e, pads, length, *, launch=False):
    """Measure contacts after the two inputs bracketing a throw release.

    When launch is set, each defense has a different root velocity. The
    earlier throw must not count as a successful follow-up. Each column
    starts from its own measured release, shared across all candidates.
    """
    if not launch:
        t, m = e.run(pads, stop=1)
        count = np.minimum(np.repeat(length, 4), m).astype(np.int32)
        return t, m, ev.measure(e.last, t, count, threads=e.threads)
    t, m = e.run(pads, stop=3)
    if np.any(m <= 2):
        raise ValueError("Throw did not reach a live release")
    m -= 2
    count = np.minimum(np.repeat(length, 4), m).astype(np.int32)
    columns = []
    for side in range(2):
        subset = slice(side, None, 2)
        if not np.all(pads[subset, :2] == pads[side, :2]):
            raise ValueError("Expected a common throw per defense")
        columns.append(
            ev.measure(
                t[side, 1:2],
                np.ascontiguousarray(t[subset, 2:]).view(np.recarray),
                count[subset].copy(),
                threads=e.threads,
            )
        )
    z = np.stack(columns, axis=1).reshape(-1, 2).view(np.recarray)
    return t[:, 2:], m, z


def matrix(e, left, right, j, length, reveal, *, launch=False):
    """Both missed reads must stay clear through the scheduled attack."""
    k = 1 - j
    n = len(left)
    pads = np.repeat(left[:, None], 4, axis=1)
    pads[:, 1, :, k] = right[:, :, k]
    pads[:, 2, :, j] = right[:, :, j]
    pads[:, 3] = right
    pads = pads.reshape(-1, *left.shape[1:])
    t, m, z = observations(e, pads, length, launch=launch)
    clean = initiative.clean(z).reshape(n, 4)
    # A hit in either direction prevents a crossed line from being called
    # an escape, as does a lost stock, accidental grab or shield contact.
    free = ((z["flags"] & (ev.GRAB | ev.PS | ev.CLANK | ev.HIT)) == 0).all(1)
    miss = free.reshape(n, 4) & (m.reshape(n, 4) >= length[:, None])
    hit = t.h[:, -1, k]
    dealt = (hit.kind == 1) & (hit.source == j) & (z.dmg[:, k] >= 2) & (z.dmg[:, j] == 0)
    landed = dealt.reshape(n, 4)
    valid = clean.all(1) & landed[:, 0] & landed[:, 3] & miss[:, 1] & miss[:, 2]
    t = t.reshape(n, 4, -1)
    m = m.reshape(n, 4)
    valid &= (m[:, 0] == length) & (m[:, 3] <= length) & (m[:, 3] > reveal + 2)
    q, r = t.p[:, 0, :, k], t.p[:, 3, :, k]
    shift = np.hypot(q.pos_x - r.pos_x, q.pos_y - r.pos_y)
    at = np.arange(n)
    valid &= shift[at, reveal] > 0.25
    # Both controllers and both fighters remain real. Requiring a visible
    # split of the pursuers too excludes changes to an unused input sample.
    lead = t.p[:, 0, :, j]
    other = t.p[:, 3, :, j]
    last = np.maximum(0, m[:, 3] - 2)
    change = np.hypot(lead.pos_x - other.pos_x, lead.pos_y - other.pos_y)[at, last]
    valid &= (change >= 3.0) | (lead.action_id[at, last] != other.action_id[at, last])
    return valid, t, m, z.reshape(n, 4, 2), change


def examine(e, batch, j, work, count):
    match = pairs(e, batch, j, count)
    if match is None:
        return []
    a, b, split, merit = match
    d, t, m, z = batch[:4]
    size = int(m[a].max())
    n = work.fit(len(a), 4 * size)
    if not n:
        return []
    a, b, split, merit = a[:n], b[:n], split[:n], merit[:n]
    k = 1 - j
    left = duels.clamp(d[a, :size].copy())
    # The earlier attack releases its controls after its scheduled hit.
    # The test explicitly includes the remaining few frames on a miss.
    right = blank(n, size)
    steps = np.arange(size)
    active = steps < m[b, None]
    right[active] = d[b, :size][active]
    shared = steps <= split[:, None]
    right[:, :, j][shared] = left[:, :, j][shared]
    duels.clamp(right)
    ok, trials, times, stats, shifts = matrix(e, left, right, j, m[a], split)
    result = []
    first = int(e.now.frame) + 1
    for q in np.flatnonzero(ok):
        h = int(m[a[q]])
        selected, control = left[q, :h], right[q, :h]
        x = trials[q, 0, :h]
        mark = x.h[-1, k]
        second = trials[q, 3, times[q, 3] - 1]
        proof = dict(
            origin="read",
            player=j,
            starter=int(mark.action),
            contact=int(x.frame[-1]),
            damage=round(float(stats.dmg[q, 0, k]), 2),
            travel=round(float(stats.stride[q, 0, j]), 2),
            reveal=first + int(split[q]),
            separation=round(float(shifts[q]), 3),
            alternative=dict(
                contact=int(second.frame),
                move=int(second.h["action"][k]),
                attack=initiative.difference(control, selected, first, j),
                defense=initiative.difference(control, selected, first, k),
            ),
        )
        result.append(
            initiative.Start(selected.copy(), j, proof, float(merit[q] + 0.10 * min(24, shifts[q])))
        )
    return result


def launch(e, rng, batch, work, *, width, fast):
    k = int(e.last.p.hitstun[0].argmax())
    j = 1 - k
    options = examine(e, batch, j, work, 64 if fast else 144)
    if len(options) < width:
        n = work.fit(720 if fast else 1900, 68)
        if n > 90:
            s = pr.propose(rng, n)
            s.objective[:, j] = pr.PURSUE
            s.style[:, j] = rng.choice([pr.FULL, pr.HOP, pr.JUMP_AGAIN, pr.PIVOT, pr.DIVE, pr.CROSS], n)
            s.delay[:, j] = rng.choice([0, 0, 0, 1, 2, 3, 5, 7], n)
            s.objective[:, k] = rng.choice([pr.WALL, pr.RECOVER, pr.CHASE, pr.GENERIC], n)
            rows = blank(n, 68)
            t, m = e.run(rows, stop=1, scripts=s)
            z = ev.measure(e.last, t, m, threads=e.threads)
            options += examine(e, (rows, t, m, z), j, work, 78 if fast else 192)
    return initiative.spread(
        options,
        width,
        lambda q: (q.evidence["starter"], q.evidence["alternative"]["move"], len(q.rows) // 7),
    )


def verify(e, tape, proof, *, launch=False):
    first = int(e.now.frame) + 1
    if proof["contact"] - first + 1 != len(tape):
        return False
    j = proof["player"]
    alt = proof["alternative"]
    reveal = proof["reveal"]
    if not first <= reveal < proof["contact"] - 1:
        return False
    other = initiative.restore(tape, first, j, alt["attack"])
    other = initiative.restore(other, first, 1 - j, alt["defense"])
    index = reveal - first
    offset = 2 if launch else 0
    if index < offset:
        return False
    if launch:
        # A different throw trajectory must come from exactly one
        # main-stick sample and preserve every subsequent defensive choice.
        k = 1 - j
        if not np.array_equal(other[1:, k], tape[1:, k]) or other[0, k] == tape[0, k]:
            return False
        row = other[:1].copy().view(np.recarray)
        row.main_x[0, k], row.main_y[0, k] = tape[0, k]["main_x"], tape[0, k]["main_y"]
        if not np.array_equal(row, tape[:1]):
            return False
    if not np.array_equal(other[: index + 1, j], tape[: index + 1, j]):
        return False
    valid, t, m, z, shift = matrix(
        e,
        tape[None],
        other[None],
        j,
        np.array([len(tape) - offset]),
        np.array([index - offset]),
        launch=launch,
    )
    if "tech_roll" in proof:
        import tech_chase

        if launch or not valid[0]:
            return False
        roll = tech_chase.describe(tape, other, t[0], m[0], j, index)
        if roll is None or roll != proof["tech_roll"]:
            return False
    return bool(
        valid[0]
        and first + offset + m[0, 3] - 1 == alt["contact"]
        and t.h.action[0, 3, -1, 1 - j] == alt["move"]
        and t.h.action[0, 0, -1, 1 - j] == proof["starter"]
        and abs(float(shift[0]) - proof["separation"]) < 0.001
        and abs(float(z.dmg[0, 0, 1 - j]) - proof["damage"]) < 0.01
    )
