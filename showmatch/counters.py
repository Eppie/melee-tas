"""Counterfactual pressure and near-simultaneous attacks on either port.

These providers take a population already simulated by the ordinary planner.
Each saves one changed input as evidence. A parry, clash or trade does not
count as success until the next exchange resolves.
"""

import numpy as np
from arena import blank
from contests import Route
import duels, events as ev
import proposals as pr
import reversal


def answer(e, rng, work, options, *, count=320, width=4, length=55):
    """Reopen both players from their observed collision, never earlier."""
    root = e.checkpoint()
    out = []
    try:
        for route in options[:width]:
            e.rollback(root)
            t = e.advance(route.rows)
            if e.now.done or len(t) != len(route.rows):
                continue
            n = work.fit(count, length)
            if n < 20:
                break
            d, o, m, _ = pr.play(e, rng, n, length, 0.12, chase=True)
            z = ev.measure(e.last, o, m, threads=e.threads)
            hits = (o.h.kind[:, -1] > 0) & (z.dmg > 0.5)
            grab = (z["flags"] & ev.GRAB) != 0
            usable = (
                (z.death_at.sum(1) == 0)
                & (z.halo.sum(1) == 0)
                & (z.whiff.sum(1) == 0)
                & (z.clumsy.sum(1) < 5)
                & (z.miss.sum(1) == 0)
                & (m < 49)
            )
            active = hits | grab
            if "defender" in route.proof:
                j = route.proof["defender"]
                usable &= active[:, 1 - j] & ~active[:, j] & (m < 39)
            else:
                usable &= active.any(1) & ~active.all(1)
            mover = z.stride.sum(1)
            score = (
                4
                + 0.22 * z.dmg.sum(1)
                + np.minimum(4.0, 0.095 * mover)
                - 0.16 * m
                - 1.7 * z.idle.sum(1)
            )
            for i in duels.diverse(usable, score, [m // 3, *z.move.T], 2):
                recipient = int(np.flatnonzero(active[i])[0])
                proof = dict(
                    route.proof,
                    next_contact=int(o.frame[i, -1]),
                    attacker_port=2 - recipient,
                    defender_port=1 + recipient,
                    attacker_character=e.match.chars[1 - recipient],
                    defender_character=e.match.chars[recipient],
                    move=int(z.move[i, recipient]),
                    grab=bool(grab[i, recipient]),
                    attempts=int(n),
                    conversions=int(usable.sum()),
                )
                out.append(
                    Route(
                        duels.join(route.rows, duels.clamp(d[i, : m[i]].copy())),
                        route.value + float(score[i]),
                        route.reason,
                        proof,
                    )
                )
        # Challenge a predicted follow-up, without erasing the original
        # choice or changing an earlier hit. For a shield punish, preserve
        # the obligation that the player who blocked now connects.
        if out:
            best = max(out, key=lambda r: r.value)
            if "defender" not in best.proof and not best.proof["grab"]:
                e.rollback(root)
                first = e.advance(best.rows)
                hits = np.flatnonzero(first.h.kind.any(1))
                if len(hits) >= 2 and hits[-1] == len(best.rows) - 1:
                    e.rollback(root)
                    begin = int(hits[-2]) + 1
                    e.advance(best.rows[:begin])
                    j = best.proof["defender_port"] - 1
                    reply = reversal.respond(e, best.rows[begin:], j, work)
                    if reply:
                        mark = reply.evidence
                        proof = dict(
                            best.proof,
                            next_contact=mark["reply"],
                            attacker_port=j + 1,
                            defender_port=2 - j,
                            attacker_character=int(e.now.p[j].char_id),
                            defender_character=int(e.now.p[1 - j].char_id),
                            move=mark["move"],
                            reversal=mark,
                        )
                        out.append(
                            Route(
                                duels.join(best.rows[:begin], reply.rows),
                                best.value + reply.gain,
                                best.reason,
                                proof,
                            )
                        )
    finally:
        e.rollback(root)
    return sorted(out, key=lambda r: -r.value)


def shield(e, rng, work, batch, *, width=4, count=320):
    """Either player can challenge a confirmed threat, turning if useful.
    Intervene on just the trigger while retaining the turn and other pads.
    """
    d, o, m, z = batch
    length = d.shape[1]
    candidates = []
    if (o.h.kind[:, -1] == 2).any():
        import returns

        # Reserve most of this budget for a response after the intercept.
        reserve = duels.Budget(e, max(0, (work.cap - work.used) * 2 // 5))
        counters = returns.search(e, rng, reserve, batch, width=width, count=min(120, count))
        candidates.extend(counters)
        work.note("redirect", converted=len(counters))
    for j in range(2):
        if e.match.chars[j] == 14:
            continue
        last = m - 1
        prev = o.p[np.arange(len(m)), np.maximum(last - 1, 0), j]
        ok = (
            (o.h.kind[:, -1, j] == 1)
            & (o.h.kind[:, -1, 1 - j] == 0)
            & (last > 1)
            & (last < 60)
            & (prev.on_ground != 0)
            & (prev.hitstun == 0)
            & (prev.hitlag == 0)
        )
        possible = np.flatnonzero(ok)
        if not len(possible):
            continue
        limit = work.fit(min(72, len(possible)) * 4, length * 2) // 4
        if not limit:
            continue
        parents = np.repeat(rng.choice(possible, limit, replace=False), 4)
        rows = np.arange(len(parents))
        pivot = rows % 2 == 1
        at = last[parents] - rows % 4 // 2
        inputs = d[parents].copy().view(np.recarray)
        port = inputs[:, :, j]
        turn = rows[pivot], at[pivot] - 1
        port[turn] = blank(1)[0, 0]
        port.main_x[turn] = np.where(prev.facing[parents[pivot]], -80, 80)
        port[rows, at] = blank(1)[0, 0]
        port.buttons[rows, at] = 32
        port.r[rows, at] = 140
        t, c = e.run(inputs, stop=1)
        stats = ev.measure(e.last, t, c, threads=e.threads)
        actual = (
            (t.p.action_id[:, -1, j] == 181)
            & (t.h.kind[:, -1].sum(1) == 0)
            & ((stats["flags"][:, j] & ev.PS) != 0)
            & (c > at)
            & (c <= at + 3)
            & (stats.miss.sum(1) == 0)
            & (stats.death_at.sum(1) == 0)
        )
        valid = np.flatnonzero(actual)
        if not len(valid):
            continue
        check = inputs[valid].copy().view(np.recarray)
        check[np.arange(len(valid)), at[valid], j] = blank(1)[0, 0]
        hit, _ = e.run(check, stop=1)
        stolen = (hit.h.kind[:, -1, j] == 1) & (hit.h.kind[:, -1, 1 - j] == 0)
        good = valid[stolen]
        score = 0.45 * stats.stride.sum(1) - 0.27 * c + 3 * ((stats["flags"][:, j] & ev.PIVOT) > 0)
        for i in good[np.argsort(-score[good])[:width]]:
            proof = dict(
                defender=j,
                trigger=int(t.frame[i, at[i]]),
                shield=int(t.frame[i, -1]),
                pivot=bool(stats["flags"][i, j] & ev.PIVOT),
                without_trigger=True,
                threat=int(hit.h.action[np.searchsorted(valid, i), -1, j]),
            )
            candidates.append(
                Route(
                    duels.clamp(inputs[i, : c[i]].copy()),
                    float(np.clip(score[i], -2.0, 4.0)),
                    "shield",
                    proof,
                )
            )
    work.note("powershield", proven=len(candidates))
    return answer(e, rng, work, sorted(candidates, key=lambda r: -r.value), width=width, count=count)


def overlap(e, rng, work, batch, *, width=4, count=320):
    """Keep a proven analog counter alongside a timing change if both work."""
    import grazes

    timing = shifted(e, rng, work, batch, width=width, count=count)
    # The opening picker requires two ordinary contacts. A phantom can
    # leave neither fighter in hitstun, so test it in the main exchange.
    if e.now.frame < 0 or work.cap - work.used < 5000:
        return timing
    # Speculative drift probes shouldn't change the next ordinary draw.
    independent = np.random.default_rng([e.match.seed, int(e.now.frame), 0xB10])
    analog = grazes.search(e, independent, work, batch, width=width, count=count)
    return analog[:1] + timing + analog[1:]


def shifted(e, rng, work, batch, *, width=4, count=320):
    """Cross the boundary between one clean winner and a clash or a trade.
    Move one attack press one tick. Require the result to change when the
    original input is restored, with other fighter and analog drift fixed.
    """
    data, t, m, z = batch
    length = data.shape[1]
    attack = z.attack_at
    active = t.h.kind[:, -1] > 0
    already = active.all(1) | ((z["flags"] & ev.CLANK) > 0).any(1)
    valid = (
        (attack > 0).all(1)
        & (m > 2)
        & (m < 54)
        & (z.death_at.sum(1) == 0)
        & (z.miss.sum(1) == 0)
        & ~already
        & active.any(1)
    )
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return []
    selected = rng.permutation(candidates)[: work.fit(180, length * 4)]
    if not len(selected):
        return []
    source = np.repeat(selected, 4)
    port = np.tile([0, 0, 1, 1], len(selected))
    frame = attack[source, port] - 1
    alt = frame + np.tile([-1, 1, -1, 1], len(selected))
    ix = np.arange(len(source))
    d = data[source].copy().view(np.recarray)
    # C-stick and buttons may have different release timings. Touch only
    # the actual attack control, never the other port's DI or momentum.
    place = ix, frame, port
    cstick = (d.c_x[place] != 0) | (d.c_y[place] != 0)
    button = ((d.buttons[place] & 768) != 0) & ~cstick
    viable = (alt >= 0) & (alt < m[source] - 1) & (cstick | button)
    dest = ix, np.clip(alt, 0, length - 1), port
    viable &= ((d.buttons[dest] & 768) == 0) & (d.c_x[dest] == 0) & (d.c_y[dest] == 0)
    for axis in ("c_x", "c_y"):
        d[axis][dest] = d[axis][place]
        d[axis][place] = 0
    d.buttons[dest] |= np.where(button, d.buttons[place] & 768, 0).astype(d.buttons.dtype)
    d.buttons[place] &= np.where(button, 65535 ^ 768, 65535).astype(d.buttons.dtype)
    ids = np.flatnonzero(viable)
    if not len(ids):
        return []
    test = d[ids].copy().view(np.recarray)
    o, c = e.run(test, stop=1)
    s = ev.measure(e.last, o, c, threads=e.threads)
    trade = (o.h.kind[:, -1] == 1).all(1)
    clank = ((s["flags"] & ev.CLANK) > 0).any(1)
    ok = (
        (trade | clank)
        & (s.miss.sum(1) == 0)
        & (s.death_at.sum(1) == 0)
        & (s.halo.sum(1) == 0)
        & (s.whiff.sum(1) == 0)
        & (abs(c - m[source[ids]]) < 7)
    )
    value = 0.16 * s.stride.sum(1) - 0.08 * c + 0.2 * s.dmg.sum(1)
    live = []
    for u in duels.diverse(ok, value, [*s.move.T, port[ids], c // 3], width):
        i = ids[u]
        proof = dict(
            port=int(port[i]),
            pressed=int(e.now.frame) + int(alt[i]) + 1,
            original=int(e.now.frame) + int(frame[i]) + 1,
            clank=bool(clank[u]),
            trade=bool(trade[u]),
            shift=int(alt[i] - frame[i]),
            contact=int(o.frame[u, -1]),
            original_victim=int(np.flatnonzero(active[source[i]])[0]),
        )
        live.append(Route(duels.clamp(test[u, : c[u]].copy()), float(value[u]), "overlap", proof))
    work.note("one-frame shift", checked=len(ids), outcomes=int(ok.sum()))
    return answer(e, rng, work, live, width=width, count=count)
