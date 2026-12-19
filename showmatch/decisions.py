"""Evaluate both players' commitments using only the current fork.

These checks never infer that a move was guaranteed. Counts refer only to
the specified controller interventions. Prefixes use indices relative to
the fork, even when they came from a longer archived stock.
"""

from dataclasses import dataclass
import numpy as np

from arena import blank, portable
import duels
import events
import proposals as pr


def play_lines(e, rows):
    n = len(rows)
    lengths = np.fromiter(map(len, rows), np.int32)
    batch = blank(n, int(lengths.max()))
    for i, pads in enumerate(rows):
        batch[i, : len(pads)] = pads
    t, m = e.run(batch)
    return batch, t, np.minimum(m, lengths)


def contact_chain(h, moves):
    """Group adjacent hits from one move on one target, preserving trades.

    A second target, a new move, or a gap of 12 frames starts a new
    interaction, consistent with the recent-game contact history.
    """
    starts = h.copy()
    clock = np.arange(1, h.shape[1] + 1)
    changes = np.zeros(len(h), int)
    for j in range(h.shape[2]):
        last = np.maximum.accumulate(np.where(h[:, :, j], clock, 0), axis=1)[:, :-1]
        prev = np.take_along_axis(moves[:, :, j], np.maximum(0, last - 1), axis=1)
        different = moves[:, 1:, j] != prev
        changes += (different & h[:, 1:, j] & (last > 0)).sum(1)
        starts[:, 1:, j] &= (last == 0) | (clock[1:] - last >= 12) | different
    return starts.any(2), changes


def longest_gap(starts, counts):
    """Count empty time before, between and after interactions."""
    clock = np.arange(1, starts.shape[1] + 1)
    last = np.maximum.accumulate(np.where(starts, clock, 0), axis=1)
    return np.maximum(0, np.minimum(clock, counts[:, None]) - last).max(1)


def assess(e, t, counts, *, pressure=None):
    """Fast pass. Keep misses near a real threat until the fork test."""
    z = events.measure(e.last, t, counts, threads=e.threads)
    n, length = t.shape
    valid = np.arange(length)[None, :] < counts[:, None]
    # Force a new contact per event. In particular, stop-padded rows must
    # never create extra hits or lengthen a simultaneous KO.
    h = (t.h.kind != 0) & valid[:, :, None]
    moves = np.where(h, t.h.action, 0)
    p = t.p
    starts, changes = contact_chain(h, moves)
    n_hits = starts.sum(1)
    if pressure is not None:
        starts |= pressure & valid
    total = z.dmg.sum(1)
    flips = ((h.any(1)).sum(1) == 2) & (n_hits >= 2)
    flags = np.bitwise_or.reduce(z["flags"], axis=1)
    # Footwork counts only if an actual attack is in progress nearby.
    walk = (
        (p.action_id >= 15)
        & (p.action_id <= 17)
        & ((p.speed_ground_x_self * np.where(p.facing, 1, -1)) < -0.01)
    )
    attacking = (p.action_id >= 65) & (p.action_id <= 69) & valid[:, :, None]
    slip = (walk & valid[:, :, None]).sum(1) >= 2
    evade = (h.any(1) & slip[:, ::-1] & attacking.any(1)).any(1)
    recovery = (flags & (events.WALL | events.CEIL | events.SLIDE | events.METEOR)) != 0
    successful = (((p.action_id == 27) | (p.action_id == 28)) & (p.hitstun == 0) & h).any(1)
    score = (
        np.sqrt(total) * 1.4
        + 2.5 * np.minimum(n_hits, 4)
        + flips * 3.0
        + 0.9 * changes
        + 3 * recovery
        + 2 * successful.any(1)
        + 1.8 * ((flags & (events.PS | events.EC | events.GRAB)) > 0)
        + evade * 2
        - 0.16 * z.idle.sum(1)
        - 0.5 * z.whiff.sum(1)
        - 0.04 * z.lull[:, 0]
        - 0.015 * longest_gap(starts, counts)
    )
    dirty = (z.miss > 0).any(1) | (z.halo > 0).any(1)
    score[dirty] -= 100
    return score, evade & ~dirty


def probe_coast(e, rows, trace, budget):
    """Find and remove backwards walking, without being told when or by whom."""
    p = trace.p
    for j in range(2):
        walk = (
            (p.action_id[:, j] >= 15)
            & (p.action_id[:, j] <= 17)
            & (p.speed_ground_x_self[:, j] * np.where(p.facing[:, j], 1, -1) < -0.001)
        )
        for start in np.flatnonzero(walk & ~np.r_[False, walk[:-1]]):
            x = int(rows.main_x[start, j])
            if x == 0 or abs(x) >= 79:
                continue
            end = int(start) + 1
            while end < len(rows) and rows.main_x[end, j] == x and rows.buttons[end, j] == 0:
                end += 1
            if end - start < 2:
                continue
            hits = np.flatnonzero(trace.h.kind[start:, 1 - j] == 1) + start
            if not hits.size:
                continue
            k = int(hits[0])
            v = p.action_id[k - 1, 1 - j]
            if not (65 <= v <= 69) or trace.h.kind[start : k + 1, j].any():
                continue
            if budget.fit(3, k + 1) < 3:
                return None
            tests = blank(3, k + 1)
            tests[:] = rows[: k + 1]
            tests.main_x[:, start:end, j] = np.array([0, x - 1, x + 1])[:, None]
            out, _ = e.run(portable(tests))
            lose = []
            for r in range(3):
                hit = np.flatnonzero(out.h.action[r, start:k, j] == v) + start
                if hit.size and np.all(p.action_id[hit[0] : k, 1 - j] == v):
                    lose.append((int(tests.main_x[r, start, j]), int(out.frame[r, hit[0]])))
            if lose and lose[0][0] == 0:
                risk = float(
                    out.p.percent[0, lose[0][1] - int(trace.frame[0]), j]
                    - trace.p.percent[start - 1 if start else 0, j]
                )
                return dict(
                    evader=j,
                    start=int(trace.frame[start]),
                    held=int(end - start),
                    tilt=x,
                    threat=int(v),
                    reply=int(trace.h.action[k, 1 - j]),
                    threatened_hit=lose[0][1],
                    hit=int(trace.frame[k]),
                    risk=round(risk, 2),
                    neighbors_lost=lose[1:],
                )
    return None


def opportunities(e):
    """Coarse routing from the observable game. May propose several solvers."""
    p = e.last.p[0]
    at = duels.edge(e)
    future = p.pos_x + (p.speed_x_attack + p.speed_air_x_self) * np.minimum(20, p.hitstun)
    near = np.maximum(abs(p.pos_x), abs(future)) > at - 17
    opts = ["combat"]
    if np.any(near) and min(p.pos_y) > -34 and abs(float(np.diff(p.pos_x)[0])) < 55:
        opts.append("surface")
    if (
        np.any(p.speed_ground_x_self * np.where(p.facing, 1, -1) < -0.12)
        or ("surface" in opts and np.any(p.hitstun))
        or np.any((p.hitstun > 10) & (p.speed_y_attack > 1.2))
        or (np.all((p.action_id >= 65) & (p.action_id <= 69)) and np.all(p.pos_y > 0))
    ):
        opts.append("evasion")
    if np.any((p.pos_y > 17) & (p.speed_y_self < 0)):
        opts.append("landing")
    if min(p.percent) > 74 and p.stocks[0] == p.stocks[1]:
        opts.append("trade")
    if abs(float(np.diff(p.pos_x)[0])) < 26 and min(p.pos_y) > -10:
        opts.append("spacing")
    return opts


@dataclass
class Choice:
    pads: np.recarray
    provider: str
    score: float = 0
    evidence: dict | None = None


def rank_choices(e, budget, choices, keep=24):
    if not choices:
        return [], {}
    width = max(len(c.pads) for c in choices)
    if budget.fit(len(choices), width) < len(choices):
        raise ValueError("Insufficient reserved work to evaluate all finalists")
    data, t, m = play_lines(e, [c.pads for c in choices])
    scores, investigate = assess(e, t, m)
    order = np.argsort(-scores, kind="stable")
    first_order = np.empty(len(order), int)
    first_order[order] = np.arange(1, len(order) + 1)
    # Keep independent close calls until the payoff can be checked.
    shortlist = list(order[:keep])
    # Checking three analog alternatives is cheaper than another search.
    # Reserve verification work for all close calls when the budget permits.
    checks = min(len(order), (budget.cap - budget.used) // (3 * width))
    shortlist.extend(i for i in order[investigate[order]][:checks] if i not in shortlist)
    for i in shortlist:
        choice = choices[i]
        if investigate[i]:
            choice.evidence = probe_coast(e, data[i, : m[i]], t[i, : m[i]], budget)
            if choice.evidence:
                # An isolated success under a fixed credible challenge
                # demonstrates stakes that a bare movement event lacks.
                info = choice.evidence
                scores[i] += 4 + 2 * len(info["neighbors_lost"]) + 0.18 * info["risk"]
        choice.score = float(scores[i])
    ranked = sorted(shortlist, key=lambda i: -scores[i])
    budget.note("selection", offered=len(choices), retained=len(ranked))
    result = {}
    for i, c in enumerate(choices):
        if c.provider == "archive":
            result = dict(
                early_rank=int(first_order[i]),
                offered=len(choices),
                rank=ranked.index(i) + 1 if i in ranked else None,
                first_loss=("early" if i not in ranked else "final" if ranked[0] != i else None),
                detected=c.evidence,
            )
    return [choices[i] for i in ranked], result


def matchup(e, rng, budget, hint=None, inserted=(), width=24):
    """Open search, class-only request, or blind insertion among finalists.
    The solver runs before any external inputs are passed to selection.
    """
    menu = opportunities(e) if hint is None else [hint]
    budget.note("opportunities", considered=menu)
    reserve = min(600000, budget.cap // 5)
    choices = []
    if "evasion" in menu:
        search = duels.Budget(e, max(0, budget.cap - budget.used - reserve))
        options = duels.slide_options(e, rng, search)
        # Pass only controllers to the judge. Rederive all evidence.
        choices += [Choice(o.pads, "evasion") for o in options[: width * 2]]
        budget.log.extend(search.log)
    if hint is None:
        # Full, uninterrupted alternatives can win on another merit.
        size = max(0, budget.fit(2048, 240) - 100)
        if size:
            data = blank(size, 112)
            scripts = pr.propose(rng, size)
            if "trade" in menu:
                pr.converge(rng, e.now, scripts[: size // 4], 112)
            if "surface" in menu:
                scripts[size // 4 : size // 2].objective = pr.BREAKWATER
            out, m = e.run(data, scripts=scripts)
            score, _ = assess(e, out, m)
            for i in np.argsort(-score)[: width * 2]:
                choices.append(Choice(duels.clamp(data[i, : m[i]].copy()), "combat"))
            budget.note("combat", tested=size)
    choices.extend(inserted)
    rng.shuffle(choices)
    return rank_choices(e, budget, choices, keep=width)


def cross_exam(e, pads, evidence, budget, rng, challenges=48, answers=16):
    """A small simultaneous-move game at the last shared commitment.

    The first row/column are exactly the selected controllers. Other attacks
    vary aerial timing and drift, other responses change slide and jump.
    Cross-play is open loop, including the answer to each alternate threat.
    """
    root = e.checkpoint()
    j = evidence["evader"]
    start = evidence["start"] - int(e.now.frame) - 1
    try:
        if start:
            e.advance(pads[:start])
        rows = pads[start:].copy().view(np.recarray)
        if budget.fit(answers * challenges + 1, len(rows)) < answers * challenges + 1:
            return {"skipped": "work limit"}
        trace = e.run(rows[None])[0][0]
        k = np.flatnonzero(trace.p.action_id[:, 1 - j] == evidence["threat"])
        if not k.size:
            return {"skipped": "no attack start"}
        at = int(k[0])
        held = evidence["held"]
        x = evidence["tilt"]
        replies = [rows[:, j].copy()]
        for tilt in [0, x - 1, x + 1, x + int(np.sign(x)) * 12, int(np.sign(x)) * 68]:
            reply = replies[0].copy()
            reply.main_x[:held] = tilt
            replies.append(reply)
        for dx in (-2, -1, 1, 2):
            if 0 < held + dx < len(rows):
                reply = replies[0].copy()
                reply[: held + dx] = reply[0]
                reply[held + dx :] = replies[0][
                    np.clip(np.arange(held + dx, len(rows)) - dx, 0, len(rows) - 1)
                ]
                replies.append(reply)
        for drift in (-80, 0, 80):
            reply = replies[0].copy()
            reply.main_x[held : held + 6] = drift
            replies.append(reply)
        threats = [rows[:, 1 - j].copy()]
        for dx in (0, -1, 1, -2, 2, -3, 3, -5, 5):
            if not 1 <= at + dx < len(rows):
                continue
            for drift in (None, -80, -40, 0, 40, 80):
                attack = threats[0].copy()
                for name in ("buttons", "c_x", "c_y"):
                    attack[name][at] = 0
                    attack[name][at + dx] = threats[0][name][at]
                if drift is not None:
                    attack.main_x[at + dx + 1 :] = drift
                threats.append(attack)
        # Include independently sampled answers to avoid interpreting this
        # local stick experiment as exhaustive opponent coverage.
        if len(replies) < answers:
            extra = answers - len(replies)
            if budget.fit(extra + answers * challenges, len(rows)) == extra + answers * challenges:
                d, s, _ = duels.challenge(e, rng, extra, j, x, max(len(rows), 34))
                replies.extend(d[:, : len(rows), j])

        def distinct(lines, limit):
            unique = {}
            for line in lines:
                portable(line)
                unique.setdefault(line.tobytes(), line)
            return list(unique.values())[:limit]

        threats = distinct(threats, challenges)
        replies = distinct(replies, answers)
        shape = len(replies), len(threats)
        data = blank(shape[0] * shape[1], len(rows))
        data[:, :, j] = np.repeat(np.stack(replies), shape[1], axis=0)
        data[:, :, 1 - j] = np.tile(np.stack(threats), (shape[0], 1))
        t, m = e.run(data, stop=1)
        # Neutral includes no contact, a shield, and a grab; do not treat
        # these as successful defenses.
        threat_hit = (t.h.kind[:, -1, j] == 1).reshape(shape)
        response_hit = (t.h.kind[:, -1, 1 - j] == 1).reshape(shape)
        win = response_hit & ~threat_hit
        loss = threat_hit & ~response_hit
        result = np.select([win, loss, threat_hit], [1, -1, 2], default=0)
        budget.note("cross-play", pairs=len(data))
        return dict(
            shape=list(shape),
            start=evidence["start"],
            challenge_input=int(e.now.frame) + 1 + at,
            response_input=int(e.now.frame) + 1 + held,
            first_commitment=("read" if held <= at else "later input"),
            selected_response_wins=int(win[0].sum()),
            selected_response_losses=int(loss[0].sum()),
            wins_vs_original=int(win[:, 0].sum()),
            losses_vs_original=int(loss[:, 0].sum()),
            beaten_alternatives_with_an_answer=int((loss[0] & win.any(0)).sum()),
            first_contact=np.where(
                (threat_hit | response_hit), m.reshape(shape) + int(e.now.frame), -1
            ).tolist(),
            outcomes=result.tolist(),
            legend={"1": "counter", "-1": "challenge", "2": "trade", "0": "unresolved"},
        )
    finally:
        e.rollback(root)
