"""Separate contacts by a pair sharing the same controller.

Only make an attribution when the impact agrees with one fighter's action
and hitlag. Both halves can be making the same attack. Leave those open.
"""

import numpy as np

import talents
import variety

# Ground and air states for both hammers are one spinning attack.
SPIN = (*variety.SQUALL, *variety.SQUALL.values())


def distinct(a, b):
    return a != b and not (a in SPIN and b in SPIN)


def present(e):
    return any(talents.read(char)["partner"] for char in e.match.chars)


def owners(hit, leader, follower):
    """One value per defender. 0 = leader, 1 = follower, -1 = unknown."""
    matching = (hit.kind == 1) & (hit.source == [1, 0])
    p = leader[..., ::-1]
    f = follower[..., ::-1]
    first = (p.action_id == hit.action) & (p.present != 0)
    second = (f.action_id == hit.action) & (f.present != 0)
    return np.select(
        [
            matching & first & ~second & (p.hitlag > 0),
            matching & second & ~first & (f.hitlag > 0),
        ],
        [0, 1],
        default=-1,
    )


def contacts(e, rows, *, trace=None):
    """Return the longest uninterrupted alternation per controller.

    Also drop trades, ally hits, impacts with no damage and consecutive
    taps of the same move. A response from the other player ends a run.
    The game tape and every prefix that could win are checked identically.
    """
    if not present(e):
        return []
    t, m, data = trace if trace is not None else e.run(rows[None], partners=True)
    if int(m[0]) != len(rows):
        raise ValueError("Expected a playable sequence")
    t = t[0]
    f = data[0]
    who = owners(t.h, t.p, f)
    pct = np.vstack([e.last.p.percent, t.p.percent])
    dealt = np.diff(pct, axis=0) > 0
    relevant = np.flatnonzero(dealt.any(1) | t.h.kind.any(1))
    reports = []
    for j, char in enumerate(e.match.chars):
        if not talents.read(char)["partner"]:
            continue
        k = 1 - j
        hits = []
        best = []
        run = []
        for at in relevant:
            owner = int(who[at, k])
            if owner < 0 or not dealt[at, k] or dealt[at, j] or t.h.kind[at, j]:
                run = []
                continue
            mark = {
                "who": "follower" if owner else "leader",
                "frame": int(t.frame[at]),
                "move": int(t.h.action[at, k]),
                "hitbox": int(t.h.hitbox[at, k]),
            }
            hits.append(mark)
            if run and (
                mark["who"] == run[-1]["who"]
                or mark["frame"] - run[-1]["frame"] > 42
                or not distinct(mark["move"], run[-1]["move"])
            ):
                run = []
            run.append(mark)
            if len(run) > len(best):
                best = run.copy()
        reports.append(dict(player=j, hits=hits, longest=best if len(best) > 1 else []))
    return reports
