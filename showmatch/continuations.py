"""Look one exchange past a contact that has not dealt damage yet.

Start from controller rows the ordinary search would discard. Search for
the consequence on both controllers before it competes with a direct hit.
The first event alone earns nothing. There is no reserved slot in the game.
"""

import numpy as np
import events as ev
import initiative

KINDS = ("grab", "clash", "parry")
FOOTWORK = ev.PIVOT | ev.NIL | ev.WAVE | ev.LEDGEDASH | ev.MOON | ev.EC | ev.TDROP | ev.TEETER
ESCAPE = ev.TECH | ev.WALL | ev.SLIDE | ev.METEOR | ev.CEIL | ev.LEDGE


def priority(beat, prior):
    """Prefer a short interruption of a real attack or a catch on the escape."""
    if beat.kind not in KINDS or not 2 <= beat.duration <= 47 or beat.lull > 20:
        return
    if min(beat.y) < -16 or max(beat.percent) > 182:
        return
    both = beat.flags[0] | beat.flags[1]
    if both & (ev.SHIELD | ev.BREAK):
        return
    if beat.kind == "grab":
        j = beat.actor
        if j not in (0, 1) or not (beat.flags[1 - j] & ev.GRAB):
            return
        if not (
            beat.flags[1 - j] & (ev.ATTACK | ESCAPE)
            or both & FOOTWORK
            or beat.duration <= 21
            and prior.actor == 1 - j
        ):
            return
    if prior.kind in KINDS:
        return
    travel = sum(beat.motion[0]) if beat.motion else 0
    return (
        3 * bool(both & ESCAPE)
        + 2 * bool(both & FOOTWORK)
        + min(2.5, travel * 0.10)
        - 0.16 * beat.duration
    )


def denied(e, rows, kind, z, work):
    """Was the power shield or clash necessary against the same attack?

    Suppress one input sample, leaving both ports' later inputs intact.
    If the incoming hit would still miss there is no claim to a counter.
    """
    first = int(e.now.frame) + 1
    mark = first + len(rows) - 1
    tag = ev.PS if kind == "parry" else ev.CLANK
    options = []
    for j in (0, 1):
        if not z["flags"][j] & tag:
            continue
        port = rows[:, j]
        if tag == ev.PS:
            held = ((port.buttons & (32 | 64)) != 0) | (port.l > 0) | (port.r > 0)
        else:
            held = (
                ((port.buttons & (256 | 512 | 16)) != 0) | (abs(port.c_x) > 20) | (abs(port.c_y) > 20)
            )
        positions = np.flatnonzero(held)[-9:]
        n = work.fit(len(positions), len(rows))
        if not n:
            continue
        pads = np.repeat(rows[None], n, axis=0).view(np.recarray)
        at = np.arange(n), positions[-n:], j
        if tag == ev.PS:
            pads.buttons[at] &= np.uint16(0xFFFF ^ (32 | 64))
            pads.l[at] = pads.r[at] = 0
        else:
            pads.buttons[at] &= np.uint16(0xFFFF ^ (256 | 512 | 16))
            pads.c_x[at] = pads.c_y[at] = 0
        t, count = e.run(pads, stop=1)
        q = ev.measure(e.last, t, count)
        valid = (
            (count == len(rows))
            & (q.dmg[:, j] >= 2)
            & (q.dmg[:, 1 - j] == 0)
            & (t.h.kind[:, -1, j] == 1)
            & (t.h.source[:, -1, j] == 1 - j)
        )
        if valid.any():
            i = int(np.flatnonzero(valid)[-1])
            control = initiative.difference(pads[i], rows, first, j)
            options.append(
                initiative.Start(
                    rows,
                    j,
                    dict(
                        origin="guard" if tag == ev.PS else "avoid",
                        defender=j,
                        contact=mark,
                        avoided=int(q.move[i, j]),
                        grab=False,
                        damage=round(float(q.dmg[i, j]), 2),
                        control=control,
                        interruption=kind,
                    ),
                )
            )
    return options


def pursue(e, rng, rows, kind, work, *, fast, counter=True, shift=True):
    """Start from a discarded prefix. Both players can win after a release."""
    if not work.fit(1, len(rows)):
        return []
    rows = rows.view(np.recarray)
    t, n = e.run(rows[None], stop=1)
    z = ev.measure(e.last, t, n)
    if n[0] != len(rows) or not initiative.clean(z)[0] or z.dmg.any():
        return []
    if kind != "grab":
        options = denied(e, rows, kind, z[0], work)
        if counter and kind == "parry" and options:
            options.extend(initiative.after_block(e, rng, options, work, fast=fast, shift=shift))
        return options
    grips = initiative.grips((rows[None], t, n, z), 1)
    if not grips:
        return []
    grip = grips[0]
    # Newly generated proposals may normalize triggers. This prefix is
    # already playable. Preserve even a fully depressed analog trigger.
    grip.rows = rows
    if not work.fit(1, len(rows)):
        return []
    snap = e.checkpoint()
    try:
        e.advance(grip.rows)
        return initiative.releases(e, rng, grip, work, 4 if fast else 6, n=48 if fast else 104)
    finally:
        e.rollback(snap)


def select(candidates, parents, retained, seen, omit):
    """Compare unexpanded single contacts from across the current frontier."""
    parents, retained = set(parents), set(retained)
    best = None
    lead = max(p.score for p in parents)
    for _, line in candidates:
        node = line.parent
        if node not in parents or line in retained or node.frame < -39:
            continue
        beat = line.beat
        if beat.kind not in KINDS:
            continue
        if ("capture" if beat.kind == "grab" else "avoid") in omit:
            continue
        value = priority(beat, node.beat)
        if value is None:
            continue
        if any(b.kind == beat.kind for b in node.history[-5:]):
            continue
        # A strong prior contest matters. Do not spend the whole draft
        # re-examining the same kind of interruption from slightly different roots.
        value -= 0.10 * min(40, lead - node.score) + 2.0 * seen[beat.kind]
        if best is None or value > best[0]:
            best = value, line
    if best:
        return best[1]
