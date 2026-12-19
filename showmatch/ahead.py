"""Find a moving continuation while the rest of the beam can still be searched."""

import numpy as np

import challenges
import events
import geometry
import paths
import proposals
import rank


def unassisted(e, pads, trace, flags, victim):
    """If SDI closes a gap, can this pursuit still land without those taps?

    Leave the actual launch input and all later play fixed. Techs, trades
    and offstage slides can be defensive. This filter applies only to the
    early search. The ordinary beam can still prefer a read that beats a
    specific escape.
    """
    k, j = victim, 1 - victim
    p, h = e.last.p[0], e.last.h[0]
    if h.kind[k] != 1 or h.source[k] != j or trace.h.kind[-1, j]:
        return True
    n = int(p.hitlag[k]) - 1
    if n < 2 or n >= len(trace) or trace.p.hitlag[n - 1, k] != 1:
        return True
    if flags & (events.TECH | events.WALL | events.SLIDE | events.METEOR | events.LEDGE):
        return True
    if abs(p.pos_x[k]) >= geometry.layout(e.now).edge - 4 or p.pos_y[k] < -1:
        return True
    release = trace.p[n - 1, k]
    closing = challenges.closer(p, k, release.pos_x, release.pos_y)
    if closing < 4:
        return True
    control = pads.copy()
    for field in ("main_x", "main_y", "c_x", "c_y"):
        control[field][:n, k] = 0
    other, count = e.run(control[None], stop=1)
    last = int(count[0]) - 1
    hit = other.h[0, last, k]
    return hit.kind == 1 and hit.source == j and hit.action == trace.h.action[-1, k]


def children(e, scene, parent, depth, batch, adjust):
    pads, t, m, z = batch
    aim = scene.aim(parent, depth)
    selected, val, focus = rank.shortlist(parent, aim, t, m, z, cap=7, adjust=adjust)
    if not selected:
        return
    valid = (m <= 50) & (z.dmg.max(1) > 1.1) & (z.whiff.sum(1) == 0) & (z.clumsy.sum(1) < 6)
    # Prefer a candidate that can go the distance to get the next hit.
    # Remove this preference, like the aim below, when scoring the path.
    travel = np.where(z.dmg[:, ::-1] > 0, z.stride, 0).max(axis=1)
    priority = val + 0.25 * focus + np.minimum(5.0, 0.25 * travel)
    if parent.beat.actor in (0, 1) and parent.beat.kind == "hit":
        victim = 1 - parent.beat.actor
        edge = geometry.layout(parent.end).edge
        valid &= np.logical_not(challenges.helping(parent.end.p, t, m, z, victim, edge))
    used = set()
    for i in sorted(selected, key=lambda i: -priority[i]):
        if not valid[i]:
            continue
        data, trace = pads[i, : m[i]], t[i, : m[i]]
        line = paths.add(parent, data, trace, z[i], grade=val[i])
        if paths.same_attack(parent.beat, line.beat):
            continue
        if line.beat.moves == parent.beat.moves and not line.beat.after_cancel:
            continue
        if line.beat.moves in used:
            continue
        if line.beat.actor in (0, 1):
            k = 1 - line.beat.actor
            if not unassisted(e, data, trace, z["flags"][i, k], k):
                continue
        used.add(line.beat.moves)
        yield line.score + focus[i], line


def preview(d, scene, node, depth, batch, adjust):
    """Follow two distinct first attacks, offering each completed reply.

    All offers use the ordinary attack grades. A jump in the RNG keeps
    the other searches independent even if this one runs out of time.
    """
    from itertools import islice

    e = d.e
    rng = np.random.Generator(d.rng.bit_generator.jumped(73))
    roots = list(islice(children(e, scene, node, depth, batch, adjust), 2))
    try:
        for _, parent in roots:
            for step in range(1, 5):
                parent.restore(e, retain=False)
                pads, t, m, _ = proposals.play(e, rng, 192, 53, chase=True, node=parent)
                z = events.measure(e.last, t, m, threads=e.threads)
                reply = next(children(e, scene, parent, depth + step, (pads, t, m, z), adjust), None)
                if reply is None:
                    break
                yield reply
                parent = reply[1]
                if parent.frame - node.frame >= 145:
                    break
    finally:
        node.restore(e)
