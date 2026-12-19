"""Recognize repeated exchanges inside the current match, including complete plans.

A similar move in a different role should stay available. Only start comparing
after two contacts recur in order. A new hitbox, reversal, stage area or
actual conversion distinguishes the third contact from a plain repeat.
"""

import numpy as np

import events as ev
import paths
import variety

PLAY = ("hit", "trade", "grab", "parry", "clash")
ESCAPE = ev.METEOR | ev.SLIDE | ev.WALL | ev.CEIL | ev.LEDGE
FINESSE = ev.PIVOT | ev.MOON | ev.TEETER | ev.NIL | ev.EC | ev.LEDGEDASH | ev.PS


def phrases(history):
    a = b = previous = None
    for beat in history:
        if any(beat.losses):
            a = b = previous = None
            continue
        if beat.kind not in PLAY:
            continue
        tick = previous is not None and paths.same_attack(previous, beat)
        previous = beat
        if tick:
            continue
        token = variety.move(beat.moves)
        if not token:
            # A clash or block is also a change in how the players interact.
            a = b = None
            continue
        if 10 in beat.characters:
            token = variety.partner_token(token, beat.characters)
        if token == b and beat.duration < 12:
            continue
        yield (a, b), token, beat
        a, b = b, token


def zones(x, y):
    """Relative position, separating a high juggle from a low pursuit."""
    return (abs(x) > 53).astype(np.int32) + 2 * (y < 0) + 4 * (y > 28)


def signature(b):
    x = sum(b.x) / 2
    y = min(b.y)
    region = int(abs(x) > 53) + 2 * int(y < 0) + 4 * int(y > 28)
    f = b.flags[0] | b.flags[1]
    return region, bool(f & ESCAPE), bool(f & FINESSE), bool(f & ev.TRUE)


def completion(groups, intervals):
    """Restore the value of later, independently earned hits in a long plan.

    The beam prices a whole proposal as one alternative at the current
    depth. The stock review later divides by the number of contacts. Settle
    extra contacts on that clock, once each, only after a plan survives
    through its last hit. Also recognize one sustained pursuit by each
    player, including ones built by ordinary single-hit expansions.
    """
    outstanding = set()
    for start, end in intervals:
        hits = [g[0].frame for g in groups if start < g[0].frame <= end]
        if hits and hits[-1] == end:
            outstanding.update(hits[2:])
    earned = 0.0
    streak = 0
    best = [0, 0]
    for earlier, group in zip(groups, groups[1:]):
        previous, b = earlier[-1], group[0]
        elapsed = b.frame - previous.frame
        j = b.actor
        if j not in (0, 1) or b.damage[1 - j] <= 0 or not b.motion or elapsed > 51:
            streak = 0
            continue
        same = previous.actor == j
        if any(not tick.flags[1 - j] & ev.TRUE for tick in earlier[1:]):
            streak = 0
        fresh = previous.moves != b.moves or previous.boxes != b.boxes
        skill = bool(b.flags[j] & (FINESSE | ESCAPE | ev.WAVE | ev.TECH))
        link = same and bool(b.flags[1 - j] & ev.TRUE)
        travel = b.motion[0][j]
        active = travel >= 7 or skill
        if link and (fresh or skill) and (active or elapsed <= 29):
            streak += 1
            if active:
                best[j] = max(best[j], streak)
        else:
            streak = 0
        if b.frame in outstanding and (fresh or skill) and (active or link):
            # Typical independent hits cost 10–20 on the beam's scale.
            # Repeating a stationary, nearly identical tap earns nothing.
            earned += min(16.0, 3 + 4 * link + 3 * skill + 0.25 * min(travel, 16) + 3 * (elapsed <= 30))
    extra = 4.0 * earned / max(3, sum(map(len, groups)))
    return min(18.0, extra) + sum(min(9, 3 * max(0, n - 1)) for n in best)


def alternatives(history):
    previous = {}
    last = None
    for context, token, beat in phrases(history):
        if context[0] is not None:
            previous.setdefault(context, []).append((token, beat))
        last = (context[1], token)
    if last is None or history[-1].kind not in PLAY:
        return []
    return previous.get(last, [])


def adjust(node, t, c, z, val):
    """Take the most similar earlier occurrence, not one fee per tick."""
    prior = alternatives(node.history)
    if not prior:
        return
    moves = variety.partner_moves(z.move, node.beat.characters)
    labels = moves[:, 1] * 1024 + moves[:, 0]
    last = t.p[:, -1]
    where = zones(last.pos_x.mean(1), last.pos_y.min(1))
    effect = z["flags"][:, 0] | z["flags"][:, 1]
    price = np.zeros(len(labels))
    matched = np.zeros(len(labels))
    for token, b in prior:
        same = (labels == token) & (c >= 11)
        if not same.any():
            continue
        region, escape, skill, true = signature(b)
        box = (z.box[:, 1] == b.boxes[0]) & (z.box[:, 0] == b.boxes[1])
        cost = 2.0 + 1.8 * box + 2.1 * (where == region) + 1.15 * (((effect & ev.TRUE) != 0) == true)
        changed = ((effect & ESCAPE) != 0) & ~np.bool_(escape)
        changed |= ((effect & FINESSE) != 0) & ~np.bool_(skill)
        cost *= np.where(changed, 0.31, 1.0)
        cost *= np.where(((effect & (ev.NIL | ev.EC)) != 0) & (c < 22), 0.27, 1.0)
        price = np.maximum(price, cost * same)
        matched += same
    val -= price * np.minimum(1.75, 1.0 + 0.6 * np.maximum(0, matched - 1))


def review(scene, end):
    """Give the editor the actual frame before the reused sequence resolves."""
    seen = {}
    result = []
    for context, token, beat in phrases(end.history):
        if context[0] is None:
            continue
        key = (*context, token)
        prior = seen.setdefault(key, [])
        # Overlapping triples inside a single chain of aerial cancels
        # are one string. A separate use later remains a repeat.
        overlap = prior and beat.after_cancel and beat.frame - beat.duration == prior[-1].frame
        if prior and beat.frame > scene.start.frame and not overlap:
            state = signature(beat)
            similar = max(
                1.8 * (x.boxes == beat.boxes)
                + 1.5 * (signature(x)[0] == state[0])
                + 2.15 * (signature(x)[1:] == state[1:])
                for x in prior
            )
            cost = 1.5 + similar + min(7, 3.5 * (len(prior) - 1))
            if beat.duration < 22 and (beat.flags[0] | beat.flags[1]) & (ev.EC | ev.NIL):
                cost *= 0.16
            result.append(
                dict(
                    start=beat.frame - beat.duration,
                    hit=beat.frame,
                    reason="repeat",
                    severity=round(cost, 2),
                    earlier=prior[-1].frame,
                )
            )
        prior.append(beat)
    return result
