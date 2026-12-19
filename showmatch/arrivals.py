"""Find a contested opening and its reply from the current match.

Group by who made contact and what move they used before drawing among
well-converted options. A thousand nearby solutions to one dash attack
shouldn't make the same opening a thousand times as likely.
"""

import numpy as np
import contests
import counters
import duels
import events as ev
import paths
import proposals as pr
from arena import blank
from variety import contacts


def starts(e, rng, batch, width, style):
    pads, trace, length, z = batch
    end = trace.p[:, -1]
    flags = z["flags"]
    active = ((trace.h.kind[:, -1] > 0) & (z.dmg > 0.1)) | ((flags & ev.GRAB) != 0)
    trade = active.all(1)
    clean = (
        (z.miss.sum(1) == 0)
        & (z.whiff.sum(1) == 0)
        & (z.clumsy.sum(1) < 4)
        & (z.death_at.sum(1) == 0)
        & (z.halo.sum(1) == 0)
        & (length < pads.shape[1] - 2)
    )
    committed = (z.attack_at > 0).all(1)
    crossover = (end.pos_x[:, 0] - end.pos_x[:, 1]) * (e.now.p[0].pos_x - e.now.p[1].pos_x) < 0
    valid = clean & active.any(1)
    if not valid.any():
        return []
    # Allow strong interactions away from center. Allow a few extra frames
    # for crossing through, or for a defender to meet a real threat.
    motion = ((flags & (ev.PIVOT | ev.TEETER | ev.NIL | ev.MOON | ev.WAVE | ev.EC)) != 0).sum(1)
    value = (
        0.13 * np.minimum(z.dmg.sum(1), 30)
        - 0.14 * (length - length[valid].min())
        - 0.44 * z.idle.sum(1)
        - 0.62 * z.clumsy.sum(1)
        + 1.1 * committed
        + 1.2 * motion
        + 0.02 * z.stride.sum(1)
        + 1.1 * trade
    )
    if style == "collision":
        value += 3.8 * trade + 1.1 * committed
    elif style == "cross":
        value += 3.0 * crossover + 1.1 * motion
    elif style == "rush":
        value -= 0.10 * (length - length[valid].min())
    elif style == "answer":
        value += 1.6 * committed
    # Sample one route per actual attack before trying second locations.
    modes = np.where((flags & ev.GRAB) != 0, -1, z.move)
    priority = value + rng.gumbel(0, 0.85, len(pads))
    fields = [*modes.T]
    ordered = list(duels.diverse(valid, priority, fields, width))
    if len(ordered) < width:
        extra = duels.diverse(valid, priority, [*fields, end.pos_x[:, 0] // 9, length // 4], width)
        ordered.extend(i for i in extra if i not in ordered)
    return [
        contests.Route(
            duels.clamp(pads[i, : length[i]].copy()),
            float(value[i]),
            "arrival",
            dict(
                first_contact=int(trace.frame[i, -1]),
                trade=bool(trade[i]),
                crossed=bool(crossover[i]),
                both_attacked=bool(committed[i]),
            ),
        )
        for i in ordered[:width]
    ]


def choose(e, rng, options, variation, style):
    # Re-evaluate full routes on the same scale. Specialist scores only
    # choose which members of that family get a follow-up.
    top = {}
    for route in options:
        e.reset()
        before = e.last.copy()
        trace = e.advance(route.rows)
        if len(trace) != len(route.rows) or trace.done[-1] or ev.trigger_audit(trace)["missing"]:
            continue
        beats = paths.history(before, trace)
        relevant = [b for b in beats if b.kind in ("hit", "trade", "clash", "parry", "grab")]
        seq = contacts(relevant)
        if len(seq) < 2 or any(any(b.losses) for b in beats):
            continue
        a, b = relevant[0], relevant[1]
        contested = route.proof.get("shield") if "return_hit" in route.proof else None
        elapsed = b.frame - a.frame
        reverse = a.actor in (0, 1) and b.actor == 1 - a.actor
        flags = np.bitwise_or.reduce(np.array([b.flags for b in relevant]), axis=0)
        tricks = np.count_nonzero(
            flags & (ev.EC | ev.NIL | ev.SLIDE | ev.WAVE | ev.PIVOT | ev.MOON | ev.TEETER)
        )
        score = (
            0.125 * min(36.0, sum(sum(b.damage) for b in relevant))
            - 0.149 * a.frame
            - 0.18 * elapsed
            + 1.35 * tricks
            + 1.25 * reverse
            + 1.65 * (a.kind == "trade")
            + 1.5 * route.proof.get("both_attacked", False)
        )
        if contested is not None:
            # Include the interception at its own time. It is one real
            # interaction even though the controller summary omits it.
            score += min(4.0, 0.149 * (a.frame - contested)) + 0.9 * (elapsed < 26)
        if style == "collision":
            score += 4.0 * (a.kind in ("trade", "clash")) + 2.0 * (route.reason == "overlap")
        elif style == "cross":
            score += 3.0 * route.proof.get("crossed", False) + 0.94 * tricks
        elif style == "rush":
            score -= 0.065 * (a.frame + elapsed)
        elif style == "answer":
            score += 3.0 * reverse + 4.5 * (a.kind == "parry" or contested is not None)
        if variation:
            score -= variation.opener_cost(seq) * 2.7
        key = tuple(seq[:2])
        if key not in top or score > top[key].value:
            route.value = float(score)
            route.proof.update(
                style=style,
                contacts=seq[:3],
                first_contact=a.frame,
                next_contact=b.frame,
                reverse=bool(reverse),
            )
            top[key] = route
    if not top:
        return None
    # The shortlist has at most two continuations per first move. There
    # is no random bonus available to rescue an unconverted route.
    options = sorted(top.values(), key=lambda c: -c.value)
    shortlist = []
    for r in options:
        if r.value < options[0].value - 5.5:
            break
        if sum(o.proof["contacts"][0] == r.proof["contacts"][0] for o in shortlist) < 2:
            shortlist.append(r)
    picked = max(shortlist, key=lambda r: r.value + rng.gumbel(0.0, 2.0))
    picked.proof.update(combinations=len(top), competitive=len(shortlist))
    return picked


def opening(e, rng, variation, *, fast=True, omit=()):
    """Both controllers are proposed afresh from the fly-in on every stage."""
    e.reset()
    idle = blank(78)
    e.advance(idle)
    style = variation.open if variation else "rush"
    work = duels.Budget(e, 510_000 if fast else 1_750_000)
    n, width, count = (1728, 9, 238) if fast else (4480, 17, 574)
    pads, o, m, _ = pr.play(e, rng, n, 106, 0.26 if style == "collision" else 0.12, chase=True)
    z = ev.measure(e.last, o, m, threads=e.threads)
    batch = pads, o, m, z
    first = starts(e, rng, batch, width, style)
    options = counters.answer(e, rng, work, first, count=count, width=width)
    if style == "answer" and "shield" not in omit:
        options += counters.shield(e, rng, work, batch, width=4, count=count)
    if style == "collision" and "overlap" not in omit:
        options += counters.overlap(e, rng, work, batch, width=4, count=count)
    for route in options:
        route.rows = duels.join(idle, route.rows)
    return choose(e, rng, options, variation, style)
