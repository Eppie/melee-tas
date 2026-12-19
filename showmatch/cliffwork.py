"""Branch below Stadium on actual strikes, including a recovery from the
underside. Preserve a path back and verify that a tech changed the answer.
"""

import numpy as np
import duels
import events as ev
import proposals as pr
from arena import blank
from contests import Route


def exposed(p, edge=78.0):
    return (max(abs(p.pos_x)) >= edge - 11 or min(p.pos_y) < -8) and (
        min(p.pos_y) < 26
        and max(p.pos_y) < 57
        and min(abs(p.pos_x)) > edge - 41
        and p.pos_x[0] * p.pos_x[1] > 0
    )


def opportunities(e, pads, t, m, z, previous, width, *, measured=False):
    p = t.p[:, -1]
    on_surface = (z["flags"] & (ev.WALL | ev.CEIL)) != 0
    tech = (z["flags"] & (ev.WALL | ev.CEIL | ev.METEOR)) != 0
    active = (z.dmg > 0.01) | ((z["flags"] & ev.GRAB) != 0)
    clean = (
        (z.death_at == 0)
        & (z.miss == 0)
        & (z.clumsy < 12)
        & ((z["flags"] & (ev.SHIELD | ev.BREAK)) == 0)
    ).all(1)
    both = active.all(1)
    actor = np.where(both, 2, active[:, 0].astype(int))
    return_blow = (tech & active[:, ::-1]).any(1)
    low = np.min(p.pos_y, 1)
    ax = np.abs(p.pos_x)
    edge = duels.edge(e)
    underneath = (low < -9) & (ax.min(1) < edge + 10)
    # One player must have a return route, and a player already too
    # low to reach the lip needs an actual hit or an available jump.
    if measured:
        import talents

        risk = p.pos_y.copy()
        for j, slot in enumerate(e.now.p):
            prop = talents.read(slot.char_id)
            leap = np.clip(prop["jump_rise"], 8, 64)
            lift = max(
                (v["rise"] for mode, v in prop["air"].items() if mode in ("side", "up")), default=0.0
            )
            # A launch below a wall can still be techable. The estimate
            # only steers exploration. The route must actually come back.
            risk[:, j] += np.minimum(99.0, p.jumps_left[:, j] * leap + min(75.0, lift))
    else:
        risk = p.pos_y + np.where(p.char_id == 14, 56 * p.jumps_left, 40 + 30 * p.jumps_left)
    risk -= 0.5 * np.maximum(0, ax - edge - 18)
    aggressive = (p.hitstun == 0) & (p.jumps_left == 0) & (p.pos_y < -4)
    ok = clean & active.any(1) & ((low > -60) | underneath) & (m <= 94)
    if previous.proof.get("contacts"):
        ok &= tech.any(1) | underneath | (ax.max(1) > edge - 6)
    else:
        ok &= tech.any(1) | underneath | ((ax.max(1) > edge - 12) & (low < 18))
    spike = (active & (p.speed_y_attack < -0.35)).any(1)
    position = np.minimum(np.abs(ax - edge), 28).sum(1)
    stairs = (previous.proof.get("last", -1) != actor) & (m <= 40)
    score = (
        4 * spike
        + 4 * underneath
        + 6 * on_surface.any(1)
        + 4 * return_blow
        + 2 * tech.any(1)
        + 3 * stairs
        + 1.5 * both
        - 0.19 * position
        - 0.074 * m
        - 0.2 * np.maximum(0, m - 55)
        + 0.12 * z.dmg.sum(1)
        + 0.7 * p.jumps_left.sum(1)
        - 3 * aggressive.sum(1)
        + 0.4 * np.minimum(0, risk.min(1))
        - 1.5 * z.whiff.sum(1)
        - 0.4 * z.idle.sum(1)
    )
    # Favor the opponent who reached the stage over letting a death
    # truncate the whole line (a separate terminal search can still use it).
    keys = [
        actor,
        p.pos_x[:, 0] / 5,
        p.pos_y[:, 1] / 5,
        p.jumps_left[:, 0],
        p.jumps_left[:, 1],
        p.speed_y_attack[:, 0],
        p.speed_y_attack[:, 1],
    ]
    chosen = list(duels.diverse(ok, score, keys, width))
    for target in [on_surface.any(1), return_blow, underneath, spike, actor == 0, actor == 1]:
        ix = np.flatnonzero(ok & target)
        if len(ix):
            i = ix[score[ix].argmax()]
            if i not in chosen:
                chosen.append(i)
    results = []
    for i in chosen:
        frames = int(m[i])
        data = duels.join(previous.rows, duels.clamp(pads[i, :frames].copy()))
        if not len(data):
            continue
        new = dict(previous.proof)
        new["contacts"] = [
            *new.get("contacts", []),
            dict(
                frame=int(t.frame[i, -1]),
                actor=int(actor[i]),
                move=z.move[i, ::-1].astype(int).tolist(),
                wall=on_surface[i].astype(int).tolist(),
                defense=tech[i].astype(int).tolist(),
                counter=bool(return_blow[i]),
                low=round(float(low[i]), 1),
            ),
        ]
        new["last"] = int(actor[i])
        new["hazard"] = round(float(risk[i].min()), 2)
        merit = previous.value + float(score[i])
        results.append(Route(data, merit, "corner", new))
    return results


def advance(e, rng, n, length, *, measured=False):
    """Resolve aerial captures without using each grab tick as a decision."""
    held = np.flatnonzero(e.last.p.action_id[0] == 275)
    captured = bool(len(held))
    if captured:
        y = int(held[0])
        if not measured and set(e.match.chars) == {14, 25}:
            captured = e.match.chars[y] == 14 and 353 <= e.now.p[1 - y].action_id <= 356
    data = blank(n, length)
    s = pr.propose(rng, n)
    pr.scramble(e, rng, s, force=True)
    if measured:
        import talents

        edge = duels.edge(e)
        for j, p in enumerate(e.now.p):
            prop = talents.read(p.char_id)
            outside = abs(p.pos_x) > edge or p.pos_y < -5
            if not outside:
                continue
            steer = prop["air"].get("up", {}).get("steer", 0)
            share = 0.48 if steer > 25 or prop["jumps"] > 2 else 0.25
            recovery = rng.random(n) < share
            s.objective[recovery, j] = pr.HOMING
            if prop["jumps"] > 2:
                s.style[recovery, j] = pr.JUMP_AGAIN
            # Keep aggressive intercepts available from either port.
            s.attack[:, j] = rng.choice([0, 1, 2, 2, 3, 3, 4, 4, 11], n)
    if captured:
        # Reach the release without letting a later hit count as the throw.
        t, m = e.run(data, scripts=s)
        a = t.p.action_id[:, :, y]
        ready = (a != 275) & (t.p.hitstun[:, :, y] > 0)
        m = np.where(ready.any(1), ready.argmax(1) + 1, m).astype(np.int32)
        last = t[np.arange(n), m - 1]
        t[:, -1] = last
    else:
        t, m = e.run(data, scripts=s, stop=1)
    z = ev.measure(e.last, t, m, threads=e.threads)
    return data, t, m, z


def witness(e, route):
    """Remove a single tech press from one port with all other pads fixed."""
    tape = route.rows
    trace, n = e.run(tape[None])
    actor = trace.p.action_id[0]
    wall = np.isin(actor, [202, 203, 204])
    first = np.argwhere(wall & ~np.vstack(([False, False], wall[:-1])))
    trials = []
    labels = []
    for at, j in first:
        later = [
            a
            for a in route.proof["contacts"]
            if a["frame"] >= int(trace.frame[0, at]) and a["actor"] in (j, 2)
        ]
        if not later:
            continue
        contact = later[0]
        k = contact["frame"] - int(e.now.frame) - 1
        for i in range(at, max(-1, at - 21), -1):
            p = tape[i, j]
            if not (p.buttons & 96 or max(p.r, p.l) >= 45):
                continue
            # An L-cancel analog tap can coincide with a tech. Reject
            # counterfactuals that miss the previous landing.
            tr = tape.copy()
            tr[i, j].buttons = int(p.buttons) & ~96
            tr[i, j].l = 0
            tr[i, j].r = 0
            trials.append(tr)
            labels.append((at, j, k, i))
    if not trials:
        return None
    t, m = e.run(np.stack(trials))
    proofs = []
    for r, (at, j, k, i) in enumerate(labels):
        if t.p.action_id[r, at, j] in (202, 203, 204):
            continue
        if t.h.kind[r, k, 1 - j] and t.h.action[r, k, 1 - j] == trace.h.action[0, k, 1 - j]:
            continue
        if ev.trigger_audit(t[r, : at + 1])["missing"]:
            continue
        proofs.append(
            dict(
                port=int(j),
                input=int(trace.frame[0, i]),
                tech=int(trace.frame[0, at]),
                hit=int(trace.frame[0, k]),
                instead=int(t.p.action_id[r, at, j]),
                stun=int(t.p.hitstun[r, at, j]),
            )
        )
    return proofs or None


def skirmish(e, rng, budget, *, batch=None, n=576, width=4, links=6, measured=False):
    root = e.checkpoint()
    edge = duels.edge(e) if measured else 78.0
    best = []
    if not exposed(e.last.p[0], edge):
        return []
    live = [Route(blank(0), 0.0, "corner", {})]
    try:
        for depth in range(links):
            options = []
            for path in live:
                e.rollback(root)
                if len(path.rows):
                    e.advance(path.rows)
                if not exposed(e.last.p[0], edge):
                    continue
                length = 102 if e.last.p.pos_y.min() < -12 else 82
                count = budget.fit(n, length)
                if not depth and batch is not None:
                    inp = batch
                elif count < 24:
                    continue
                else:
                    inp = advance(e, rng, count, length, measured=measured)
                options.extend(opportunities(e, *inp, path, width, measured=measured))
            if not options:
                break
            live = []
            taken = set()
            for option in sorted(options, key=lambda r: -r.value):
                info = option.proof
                contacts = info["contacts"]
                walls = sum(sum(c["wall"]) for c in contacts)
                turns = sum(c["counter"] for c in contacts)
                low = min(c["low"] for c in contacts)
                if (
                    turns
                    and walls
                    and len(contacts) >= 2
                    and (walls >= 2 or low < -11)
                    and info["hazard"] > -32
                ):
                    best.append(option)
                last = contacts[-1]
                key = (last["actor"], tuple(last["move"]), int(last["low"] / 5), bool(turns))
                if key not in taken and len(live) < width:
                    taken.add(key)
                    live.append(option)
            budget.note("chase", depth=depth, alternatives=len(live), finished=len(best))
            if not live or budget.fit(32, 100) < 32:
                break
        e.rollback(root)
        kept = []
        for option in sorted(best, key=lambda r: -r.value)[:8]:
            if budget.fit(10, len(option.rows)) < 10:
                break
            tested = witness(e, option)
            if tested:
                option.proof["removal"] = tested
                kept.append(option)
                if len(kept) >= 3:
                    break
        return kept
    finally:
        e.rollback(root)
