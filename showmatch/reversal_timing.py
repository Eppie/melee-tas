"""Find reversals that depend on the timing of two different movement inputs.

Move one jump or shoulder press with its analog value. Hold every axis, all
other buttons and the other player fixed. Test both neighbors against the
second attack, so a contact that merely comes one frame later doesn't count.
"""

import numpy as np

import comebacks
import events

PRESSES = {"X": 0x400, "Y": 0x800, "L": 0x40, "R": 0x20}


def shifts(rows, player, stop):
    """One-frame presses. A shifted jump can coincide with a shoulder press."""
    pad = rows[:, player]
    for name, bit in PRESSES.items():
        trigger = name in ("L", "R")
        on = (pad["buttons"] & bit) != 0
        held = (pad["buttons"] & (0x60 if trigger else 0xC00)) != 0
        if trigger:
            held |= (pad["l"] != 0) | (pad["r"] != 0)
        for i in np.flatnonzero(on[1:-1] & ~held[:-2] & ~held[2:]) + 1:
            if i >= stop:
                continue
            pair = np.stack([rows, rows])
            for a, dst in enumerate((i - 1, i + 1)):
                pair["buttons"][a, i, player] ^= bit
                pair["buttons"][a, dst, player] |= bit
                if trigger:
                    pair[name.lower()][a, [dst, i], player] = [pad[name.lower()][i], 0]
            yield name, int(i), pair


def candidates(t):
    for a, b, k, _, again, end, _ in comebacks.windows(t):
        if not again or t.h.kind[a].sum() != 1:
            continue
        # The counter has to convert while the opponent is still in stun.
        if not (t.p.hitstun[b:end, 1 - k] > 0).all():
            continue
        yield int(a), int(b), k, int(end)


def detect(e, rows, t, a, b, player, end):
    """e is immediately after the launch on frame t[a]."""
    start = int(t.frame[a])
    span = rows[a + 1 : end + 1]
    edits = list(shifts(span, player, b - a - 4))
    if not any(name in "XY" for name, _, _ in edits) or not any(name in "LR" for name, _, _ in edits):
        return
    tr, n = e.run(np.concatenate([pair for _, _, pair in edits]))
    z = events.measure(e.last, tr, n)
    # Both sides must play out the full comparison with no hit or stock
    # loss. Require the alternate lines to be clean enough to publish.
    ok = (n == len(span)) & ~(tr.h.kind != 0).any((1, 2))
    ok &= (z.miss.sum(1) == 0) & (z.death_at.sum(1) == 0) & (z.dmg.sum(1) == 0)
    kept = {}
    alternatives = {}
    for (name, i, pair), keep in zip(edits, ok.reshape(-1, 2).all(1)):
        kind = "jump" if name in "XY" else "shoulder"
        if not keep or kind in kept:
            continue
        kept[kind] = dict(button=name, frame=start + i + 1)
        for label, rows_ in zip(("early", "late"), pair):
            alternatives[f"{name}-{label}"] = rows_
    if len(kept) == 2:
        proof = dict(
            from_frame=start,
            player=player,
            contact=int(t.frame[b]),
            through=int(t.frame[end]),
            moves=[int(t.h.action[i, 1 - player]) for i in (b, end)],
            counter_taps=kept,
            observed=True,
        )
        return proof, alternatives


def scan(e, rows, *, frame=None):
    """Measure after selection. No timing detail earns the search a bonus."""
    root = e.checkpoint()
    try:
        e.reset()
        t = e.advance(rows)
        if len(t) != len(rows):
            raise ValueError("Inputs extend past the match")
        e.reset()
        cursor = 0
        found = []
        for a, b, player, end in candidates(t):
            if frame is not None and int(t.frame[b]) != frame:
                continue
            e.advance(rows[cursor : a + 1])
            cursor = a + 1
            result = detect(e, rows, t, a, b, player, end)
            if result:
                proof, variants = result
                if frame is not None:
                    return proof, variants
                found.append(proof)
        if frame is not None:
            raise ValueError("Movement test no longer reproduces the counter")
        return found
    finally:
        e.rollback(root)
