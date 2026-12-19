"""Try omitting a distant aerial before a trade, keeping the actual approach."""

import numpy as np
import events
import paths


def repeats(trace, impact):
    """Yield an earlier, airborne part of a repeated swing.

    Stay away from close calls. A hitbox can guard an escape without
    connecting, particularly immediately before the trade.
    """
    p = trace.p[:impact]
    gap = np.hypot(p.pos_x[:, 0] - p.pos_x[:, 1], p.pos_y[:, 0] - p.pos_y[:, 1])
    for j in (0, 1):
        move = trace.h.action[impact, 1 - j]
        if not 65 <= move <= 69:
            continue
        a, age = p.action_id[:, j], p.action_frame[:, j]
        starts = 1 + np.flatnonzero((a[1:] == move) & ((a[1:] != a[:-1]) | (age[1:] < age[:-1])))
        if len(starts) < 2:
            continue
        start, stop = map(int, starts[-2:])
        if (
            stop - start < 12
            or not (a[start:] == move).all()
            or p.on_ground[start:, j].any()
            or gap[start] < 50
            or gap[start:stop].min() < 28
        ):
            continue
        yield j, start, stop


def omit(e, rows, original, j, start, stop):
    """Release the earlier C-stick inputs. Require an exact rejoin.

    Even *during* the removed attack, every observation except that
    player's animation and animation counter must agree byte for byte.
    The replacement must be airborne drift. This protects a turnaround
    back air, a stall and any new interaction during the approach.
    """
    test = rows.copy().view(np.recarray)
    segment = test[start:stop, j]
    if not (segment.c_x.any() or segment.c_y.any()):
        return
    segment.c_x = segment.c_y = 0
    changed, count = e.run(test[None])
    if int(count[0]) != len(test):
        return
    track = changed[0]
    drift = track.p[start:stop, j]
    if not ((drift.action_id >= 25) & (drift.action_id <= 34)).all():
        return
    expected = original.copy()
    slot = expected.p[start:stop, j]
    slot.action_id = drift.action_id
    slot.action_frame = drift.action_frame
    if expected.tobytes() != track.tobytes():
        return
    return test, track


def clean(e, rows, impact):
    """Return a checked alternative, starting one frame after the root."""
    if impact < 25:
        return
    saved = e.checkpoint()
    try:
        original = e.advance(rows)
        if len(original) != len(rows) or not original.h.kind[impact].all():
            return
        trace = original
        changes = []
        for j, start, stop in repeats(original, impact):
            e.rollback(saved)
            alternative = omit(e, rows, trace, j, start, stop)
            if not alternative:
                continue
            changes.append(
                dict(
                    player=j,
                    move=int(trace.p.action_id[start, j]),
                    start=int(trace.frame[start]),
                    rejoin=int(trace.frame[stop]),
                    hit=int(trace.frame[impact]),
                    removed=[
                        [int(trace.frame[i]), int(rows["c_x"][i, j]), int(rows["c_y"][i, j])]
                        for i in range(start, stop)
                        if rows["c_x"][i, j] or rows["c_y"][i, j]
                    ],
                )
            )
            rows, trace = alternative
        if changes:
            e.rollback(saved)
            serial = e.advance(rows)
            if serial.tobytes() != trace.tobytes():
                raise RuntimeError("Different observation after omitting an aerial")
            return rows, serial, changes
    finally:
        e.rollback(saved)


def verify(e, rows, proof):
    """Restore every removed pulse and independently repeat the comparison."""
    first = proof["start"] + 1
    hit = proof["hit"] - first
    if int(e.now.frame) != first - 1 or not 0 <= hit < len(rows):
        return False
    original = rows.copy().view(np.recarray)
    for change in proof["changes"]:
        j = change["player"]
        if j not in (0, 1):
            return False
        for frame, x, y in change["removed"]:
            i = frame - first
            if not 0 <= i < hit or original.c_x[i, j] or original.c_y[i, j]:
                return False
            original.c_x[i, j], original.c_y[i, j] = x, y
    replay = clean(e, original, hit)
    return bool(replay and replay[2] == proof["changes"] and np.array_equal(rows, replay[0]))


def double(d, scene, end, proof):
    trade = end.parent
    if (
        trade is scene.start
        or trade is None
        or trade.beat.kind != "trade"
        or trade in d.planner.proofs
        or len(trade.pads) < 26
    ):
        return end
    anchor = trade.parent
    if anchor is None or anchor.frame < scene.start.frame:
        return end
    e = d.e
    if e.scheduler and anchor.frame + 123 < e.scheduler.written:
        return end
    anchor.restore(e)
    split = len(trade.pads)
    result = clean(e, end.tape(anchor), split - 1)
    if not result:
        return end
    rows, t, changes = result
    if trade.end.tobytes() != t[split - 1].tobytes() or end.end.tobytes() != t[-1].tobytes():
        raise RuntimeError("Recorded endpoints differ before cleaning a trade")
    stats = events.measure(e.last, t[:split])[0]
    if stats.miss.any():
        return end
    approach = paths.add(anchor, rows[:split], t[:split], stats, grade=trade.beat.grade)
    exit_stats = events.measure(t[split - 1 : split], t[split:])[0]
    revised = paths.add(
        approach, rows[split:], t[split:], exit_stats, kind="double", grade=end.beat.grade
    )
    proof["omitted_swings"] = dict(
        start=anchor.frame, through=end.frame, hit=trade.frame, changes=changes
    )
    return revised
