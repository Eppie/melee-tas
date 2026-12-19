"""Find a late answer to a confirmed attack by editing one defender input.

Freeze the attack through its expected impact, then allow already started
moves to resolve. A failed candidate or exhausted budget returns no answer.
"""

from dataclasses import dataclass

import numpy as np

import duels
import events
from arena import blank


@dataclass
class Reply:
    rows: np.recarray
    evidence: dict
    gain: float


def commands(face):
    # Every fighter tries the same inputs. Only a real hit on the original
    # attacker counts, irrespective of the character's special moves.
    return [
        (512, 0, -80, 0, 0, 0, 0),
        (256, 0, 40, 0, 0, 0, 0),
        (0, 0, 0, 0, 80, 0, 0),
        (256, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, face * 80, 0, 0, 0),
        (256, 0, -40, 0, 0, 0, 0),
        (0, 0, 0, 0, -80, 0, 0),
        (512, 0, 80, 0, 0, 0, 0),
        (32, 0, 0, 0, 0, 0, 140),
        (256, face * 40, 0, 0, 0, 0, 0),
    ]


def respond(e, incoming, defender, work):
    """Try a moving window ending at the first hit in incoming. Keep
    identical tails in the two adjacent timing controls and the baseline.
    """
    j, k = int(defender), 1 - int(defender)
    n = len(incoming)
    span = min(17, n)
    length = n + 22
    if span < 4 or n > 56:
        return None
    face = 1 if e.now.p[j].pos_x < e.now.p[k].pos_x else -1
    choices = commands(face)
    count = (work.fit(1 + len(choices) * span, length) - 1) // span
    if count < 1:
        return None
    control = duels.join(incoming, blank(length - n))
    if not np.array_equal(duels.clamp(control.copy()), control):
        return None
    tests = np.repeat(control[None], 1 + count * span, axis=0)
    frame = np.arange(n - span, n)
    for i, command in enumerate(choices[:count]):
        tests[1 + i * span + np.arange(span), frame, j] = command
    t, m = e.run(tests)
    contact = (t.h.kind != 0).any(2)
    at = contact.argmax(1)
    ix = np.arange(len(t))
    hit = t.h[ix, at]
    if at[0] != n - 1 or hit.kind[0, j] != 1 or hit.source[0, j] != k or hit.kind[0, k]:
        return None
    lost = (
        (hit.kind[:, j] == 1)
        & (hit.source[:, j] == k)
        & (hit.action[:, j] == hit.action[0, j])
        & (hit.kind[:, k] == 0)
    )
    counter = (hit.kind[:, k] == 1) & (hit.source[:, k] == j) & (hit.kind[:, j] == 0) & (at < m)
    if not counter.any():
        return None
    # Index neighbours only inside this command's own sweep.
    when = frame[(ix - 1) % span]
    inside = (when > frame[0]) & (when < frame[-1])
    lost &= tests[ix, when, j] != control[when, j]
    clean_timing = inside & np.roll(lost, 1) & np.roll(lost, -1)
    z = events.measure(e.last, t, (at + 1).astype(np.int32), threads=e.threads)
    counter &= (at >= when) & (z.death_at.sum(1) == 0) & (z.miss.sum(1) == 0)
    counter &= (z.idle.max(1) < 9) & (z.halo.sum(1) == 0) & (z.clumsy.sum(1) < 6)
    if not counter.any():
        return None
    value = (
        5 * clean_timing
        + 0.14 * np.minimum(22, z.dmg[:, k])
        - 0.075 * abs(at - n + 1)
        + 0.11 * (when - n)
    )
    i = int(np.where(counter, value, -np.inf).argmax())
    frames = t.frame[ix, at]
    info = dict(
        defender=j,
        frame=int(t.frame[i, when[i]]),
        original=[int(x) for x in control[when[i], j]],
        replacement=[int(x) for x in tests[i, when[i], j]],
        incoming=int(frames[0]),
        incoming_move=int(hit.action[0, j]),
        incoming_damage=round(float(z.dmg[0, j]), 2),
        reply=int(frames[i]),
        move=int(hit.action[i, k]),
        damage=round(float(z.dmg[i, k]), 2),
        isolated=bool(clean_timing[i]),
        adjacent_hits=[int(frames[i - 1]), int(frames[i + 1])] if clean_timing[i] else [],
        trials=count * span,
        pursuit=round(float(abs(t.p.pos_x[i, at[i], k] - e.now.p[k].pos_x)), 2),
    )
    return Reply(tests[i, : at[i] + 1].copy(), info, float(value[i]))
