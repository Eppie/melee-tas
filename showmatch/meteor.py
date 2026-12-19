"""Check if a single input during a plunge can save a lost stock.

The victim keeps the original DI, SDI and recovery plan. The other controller
is fixed. A save must interrupt ongoing hitstun, reach ground or ledge and
remain unharmed through the original KO. This is evidence to examine a
stock, never a claim that all deferred meteor cancels are wrong.
"""

import numpy as np
import events


def windows(t):
    """Find deep falls following a launch, before any further contact."""
    for k in (0, 1):
        p = t.p[:, k]
        # Look backwards from losses so a whole match and a single draft
        # give the same tests. A previous tech, ledge or landing ends a fall.
        for loss in np.flatnonzero(p.stocks[1:] < p.stocks[:-1]) + 1:
            start = max(0, loss - 158)
            strikes = (
                np.flatnonzero((t.h.kind[start:loss, k] != 0) & (p.hitstun[start:loss] > 12)) + start
            )
            for hit in strikes[::-1]:
                launch = hit + int(p.hitlag[hit])
                if launch + 7 >= loss or p.speed_y_attack[launch] >= -0.45:
                    continue
                span = slice(launch, loss)
                if p.on_ground[span].any() or np.isin(p.action_id[span], (252, 253)).any():
                    continue
                # A second blow can create a new cancel window. Never take
                # credit for escaping that one with a tap dated to the first.
                extra = np.flatnonzero(t.h.kind[launch + 1 : loss, k])
                end = launch + 1 + int(extra[0]) if len(extra) else loss
                falling = slice(launch, end)
                if not ((p.pos_y[falling] < -12) & (p.hitstun[falling] > 1)).any():
                    continue
                a = p.action_id[launch + 1 : end]
                if (
                    (p.hitstun[launch : end - 1] > 1)
                    & ((a == 27) | (a == 28) | (a >= 341))
                    & (p.hitstun[launch + 1 : end] == 0)
                ).any():
                    continue
                yield int(hit), int(launch), int(end), int(loss), k
                break


def trial(e, rows, t, entry, budget):
    hit, launch, end, loss, k = entry
    start = launch + 6
    p = t.p[:, k]
    n = loss - start + 1
    taps = []
    for at in range(start, min(end, start + 18)):
        if p.hitstun[at - 1] <= 1:
            break
        pad = rows[at, k]
        if pad.buttons or pad.c_x or pad.c_y or pad.l or pad.r:
            continue
        home = 1 if p.pos_x[at - 1] < 0 else -1
        taps.append((at, 512, 34 * home, 70))
        if p.jumps_left[at - 1]:
            taps.append((at, 1024, 80 * home, 0))
    taps = taps[: budget.fit(len(taps), n)]
    if not taps:
        return None
    prefix = rows[start : loss + 1]
    tests = np.repeat(prefix[None], len(taps), axis=0).view(np.recarray)
    for i, (at, buttons, x, y) in enumerate(taps):
        target = tests[i, at - start, k]
        target.buttons, target.main_x, target.main_y = buttons, x, y
    e.advance(rows[:start])
    z, c = e.run(tests)
    v = z.p[:, :, k]
    tap = np.arange(len(taps)), np.array([at - start for at, *_ in taps])
    action = v.action_id[tap]
    cancelled = (v.hitstun[tap] == 0) & ((action == 27) | (action == 28) | (action >= 341))
    returned = (v.on_ground != 0) | np.isin(v.action_id, (252, 253))
    ok = (
        cancelled
        & (c == n)
        & (v.stocks[:, -1] == p.stocks[hit])
        & returned.any(1)
        & ~(z.h.kind[:, :, k] != 0).any(1)
        & (events.measure(e.last, z, c).miss[:, k] == 0)
    )
    if not ok.any():
        return None
    best = int(np.flatnonzero(ok)[0])
    at, buttons, x, y = taps[best]
    landing = int(returned[best].argmax())
    return dict(
        player=k,
        hit=int(t.frame[hit]),
        at=int(t.frame[at]),
        through=int(t.frame[loss]),
        before_stun=int(p.hitstun[at - 1]),
        press=dict(buttons=buttons, main_x=x, main_y=y),
        action=int(action[best]),
        safe=int(z.frame[best, landing]),
        attempts=len(taps),
        saves=int(ok.sum()),
    )


def escapes(e, rows, t, budget):
    """Return compact witnesses. The caller has restored the starting frame."""
    saved = e.checkpoint()
    found = []
    try:
        for entry in windows(t):
            e.rollback(saved)
            witness = trial(e, rows.view(np.recarray), t, entry, budget)
            if witness:
                found.append(witness)
        return found
    finally:
        e.rollback(saved)
