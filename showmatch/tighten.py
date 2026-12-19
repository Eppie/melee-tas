"""Local stock edits that can preserve later attacks on the original pads.

Fork before a weak approach, change timing or drift, and replay the original
follow-ups from the *new* position. Never attach a previously simulated
state. A changed launch still goes through the normal survival search.
"""

import hashlib
import numpy as np
import challenges
import duels
import events as ev
from initiative import clean
import paths


def alternatives(e, rng, source, k, n, reason):
    """Compress the lead-in or ask the pursuer to cover a stronger escape."""
    j = 1 - k
    n = int(n)
    h = len(source)
    time = np.arange(h)[None, :]
    lag = int(max(e.now.p["hitlag"]))
    free = max(0, min(lag, h - 3))
    # Remove samples from either or both leads; independent ports need
    # not arrive together until the new contact has actually been seen.
    start = rng.integers(0, max(h - 3, 1), (n, 1))
    cut = rng.integers(1, max(2, 1 + h // 3), (n, 1))
    advance = np.minimum(h - 1, time + cut * (time >= start))
    data = np.repeat(source[None], n, axis=0).view(np.recarray)
    active = np.arange(n)
    for port in (0, 1):
        rows = active[(active % 3) != port]
        data[rows, :, port] = source[advance[rows], port]
    # A relative change in approach can earn the same hit even when
    # the defender's inward movement is taken away.
    sign = 1 if e.now.p[k].pos_x >= e.now.p[j].pos_x else -1
    if reason == "defense":
        data[:, :, k] = source[None, :, k]
        until = max(0, int(e.now.p[k].hitlag) - 2)
        if until:
            for field in ("main_x", "c_x", "main_y", "c_y"):
                data[field][:, :until, k] = 0
            data.main_x[1::2, :until:2, k] = sign * 80
        else:
            end = rng.integers(1, h, size=(n, 1))
            change = (time >= int(e.now.p[k].hitlag)) & (time < end)
            data.main_x[:, :, k] = np.where(change, sign * 75, data.main_x[:, :, k])
    rows = active if reason in ("defense", "flat") else active[n // 3 :]
    delay = rng.integers(0, h - 1, size=(n, 1))
    interval = rng.integers(1, max(4, h - free), size=(n, 1))
    x = rng.choice([-80, -48, 0, 26, 56, 80, 80], size=n)
    inputs = rows[:, None], np.arange(h), j
    data.main_x[inputs] = np.where(
        (time >= delay[rows]) & (time < delay[rows] + interval[rows]),
        sign * x[rows, None],
        data.main_x[inputs],
    )
    if reason == "repeat":
        r, t = np.nonzero((abs(data.c_x[:, :, j]) >= 46) | (abs(data.c_y[:, :, j]) >= 46))
        angle = rng.integers(0, 4, n)
        data.c_x[r, t, j] = np.array([-80, 0, 80, 0])[angle[r]]
        data.c_y[r, t, j] = np.array([0, 80, 0, -80])[angle[r]]
    return duels.clamp(data)


def test(e, rng, source, trace, issue, offset, work, width):
    """Try a shorter arrival while preserving the side that won the opening."""
    contact = issue["hit"] - offset
    if not 12 <= contact <= 124 or contact > len(source):
        return []
    b = contact - 1
    h = trace.h[b]
    if (h.kind != 0).sum() != 1 or trace.h.kind[:b].any():
        return []
    k = int((h.kind != 0).argmax())
    j = 1 - k
    if h.kind[k] != 1 or h.source[k] != j:
        return []
    damage = float(trace.p.percent[b, k] - trace.p.percent[b - 1, k])
    reason = issue["reason"]
    n = work.fit(width, contact)
    if n < 48:
        return []
    inputs = alternatives(e, rng, source[:contact], k, n, reason)
    t, m = e.run(inputs, stop=1)
    z = ev.measure(e.last, t, m, threads=e.threads)
    end = t.h[:, -1, k]
    # Require a live and clean response. Keep the roles consistent all
    # the way to the hand-off to a new search, including on a meteor.
    valid = (end.kind == 1) & (end.source == j) & (z.dmg[:, j] == 0) & clean(z)
    valid &= (z.dmg[:, k] >= max(0.1, min(8.0, damage * 0.72))) & (z.whiff.sum(1) <= 1)
    same = (end.action == h.action[k]) & (end.hitbox == h.hitbox[k])
    saving = contact - m
    if reason == "repeat":
        valid &= ~same
    elif reason == "defense":
        closing, pursuit = challenges.approach(e.now.p, t.p, m, z, k)
        valid &= pursuit >= 6
        if e.now.p[k].hitlag >= 3:
            valid &= closing < 3
    elif reason == "flat":
        valid &= z.stride[:, j] > 7
    else:
        valid &= saving >= max(3, min(10, contact // 6))
    if not valid.any():
        return []
    grade = (
        0.29 * saving
        + 0.11 * np.minimum(16, z.dmg[:, k])
        + 1.25 * same
        + 0.085 * np.minimum(z.stride[:, j], 24.0)
    )
    grade += 0.55 * np.minimum(z.steps.sum(1), 5) - 0.8 * z.idle.sum(1) - 0.85 * z.whiff.sum(1)
    grade += 1.45 * ((z["flags"][:, k] & ev.TRUE) != 0)
    # The next fight will be different if one of the approaches
    # ends on a different platform or on the opposite side.
    best = duels.diverse(
        valid,
        grade,
        [end.action, end.hitbox, m, t.p.pos_x[:, -1, j] // 4, t.p.pos_y[:, -1, k] // 3],
        24,
    )
    return [(inputs[q, : m[q]].copy(), float(grade[q]), bool(same[q])) for q in best]


def continue_original(e, candidates, source, trace, contact, work):
    """Measure which later attacks still connect with no further change."""
    tail = source[contact:]
    h = trace.h[contact:]
    indices = np.flatnonzero((h.kind == 1).any(1))[:5]
    indices = indices[indices < 176]
    results = []
    if not len(indices):
        return [(rows, v, matched, 0, 0) for rows, v, matched in candidates]
    steps = int(indices[-1]) + 1
    length = max(len(r) for r, _, _ in candidates) + steps
    count = work.fit(len(candidates), length)
    if not count:
        return [(rows, v, matched, 0, 0) for rows, v, matched in candidates]
    data = np.zeros((count, length, 4), dtype=source.dtype)
    for i, (rows, _, _) in enumerate(candidates[:count]):
        data[i, : len(rows)] = rows
        data[i, len(rows) : len(rows) + steps] = tail[:steps]
    t, m = e.run(data)
    for i, (rows, v, matched) in enumerate(candidates):
        kept = 0
        through = 0
        if i < count:
            n = len(rows)
            for at in indices:
                t0 = int(at) + 1
                if n + t0 > m[i]:
                    break
                # Same action, port, hitbox and relative frame for every
                # impact. No additional accidental hits may slip in.
                if not np.array_equal(t.h[i, n : n + t0], h[:t0]):
                    break
                z = ev.measure(e.last, t[i, : n + t0])
                if not clean(z)[0]:
                    break
                kept += 1
                through = t0
        result = duels.join(rows, tail[:through]) if through else rows
        results.append((result, v + 4.5 * min(3, kept), matched, kept, through))
    return results


def repair(e, rng, parent, end, issue, *, fast):
    """Return a playable prefix, never a finished or unchecked game."""
    parent.restore(e)
    saved = e.checkpoint()
    work = duels.Budget(e, 96000 if fast else 440000)
    try:
        source = end.tape(parent).view(np.recarray)
        trace = e.advance(source)
        e.rollback(saved)
        if len(trace) != len(source):
            raise ValueError("Unexpected draft termination")
        contact = issue["hit"] - parent.frame
        candidates = test(e, rng, source, trace, issue, parent.frame, work, 780 if fast else 3200)
        if not candidates:
            return None
        options = continue_original(e, candidates, source, trace, contact, work)
        if issue["reason"] == "setup":
            options = [opt for opt in options if opt[2] and opt[4] >= issue["keep"] - issue["hit"]]
            if not options:
                return None
        best = max(options, key=lambda r: r[1])
        rows, _, matched, kept, through = best
        path = paths.follow(e, parent, rows)
        if path.beat.kind not in ("hit", "trade") or not min(path.end.p["stocks"]):
            return None
        # Estimating a continuation from the same number of decisions
        # should carry the same score. Only the new draft can improve it.
        old = end
        while old is not parent and old.frame > issue["hit"] + through:
            old = old.parent
        path.score = old.score
        proof = dict(
            candidates=len(options),
            same_hit=matched,
            preserved=kept,
            continued=through,
            earlier=int(contact + through - len(rows)),
            root=parent.frame,
            through=path.frame,
            simulated=work.used,
            shared=hashlib.sha256(rows[-through:]).hexdigest() if through else None,
        )
        return path, proof
    finally:
        e.rollback(saved)
