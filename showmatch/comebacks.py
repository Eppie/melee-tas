"""Seek a real counterattack after a dangerous launch.

Other proposals dying at the same position can only justify another look.
To establish an escape, change just the defender's control, keep everything
else fixed, and require an uninterrupted launch to a stock loss. The saved
inputs have to land the next attack and survive through the comparison.
"""

import numpy as np

import boundaries
import duels
import events as ev
import initiative

DEFENSE = ev.METEOR | ev.WALL | ev.CEIL | ev.TECH | ev.SLIDE | ev.LEDGE


def support(node, t, c, z, focus):
    """Preserve a counter among lethal branches with a limited exposure bonus."""
    if node.beat.kind not in ("hit", "trade"):
        return
    for k, victim in enumerate(node.end.p):
        if not victim["hitstun"] or victim["hitlag"] < 2 or not node.beat.damage[k]:
            continue
        loss = z.death_at[:, k]
        if not loss.any():
            continue
        j = 1 - k
        lethal = (loss > 1) & (loss <= z.last_stun[:, k] + 1) & (z.death_at[:, j] == 0)
        direct = lethal & (z.dmg[:, k] == 0) & (z.dmg[:, j] == 0)
        risk = np.count_nonzero(direct)
        if risk < 2:
            continue
        counter = (t.h.kind[:, -1, j] == 1) & (t.h.source[:, -1, j] == k)
        counter &= (z.dmg[:, j] > 2) & (z.dmg[:, k] == 0) & (c <= 79)
        counter &= (z.idle.sum(1) < 6) & (z.whiff.sum(1) <= 1)
        if not counter.any():
            continue
        earned = (z["flags"][:, k] & DEFENSE) != 0
        # More time for offstage pursuit only if the danger is real.
        rare = min(1.0, 2.7 * np.sqrt(risk / len(c)))
        difficulty = 2.7 + 5.7 * rare + 1.65 * earned
        focus += counter * difficulty
        # This provisional lift decays at the next contact. No change
        # to the value ultimately used for comparing completed drafts.


def payoff(t, b, k):
    """First consequence of the counter after grouping hits of one attack."""
    j = 1 - k
    attacks = (t.h.kind[b + 1 :] != 0).any(1)
    departures = (t.p.stocks[b + 1 :] != t.p.stocks[b]).any(1)
    last = b
    for q in np.flatnonzero(attacks | departures):
        at = int(b + 1 + q)
        if departures[q]:
            takes = t.p.stocks[at, j] < t.p.stocks[b, j] and t.p.stocks[at, k] == t.p.stocks[b, k]
            return bool(takes), False, at if takes else b
        if t.h.kind[at, k] or t.h.kind[at, j] != 1 or t.h.source[at, j] != k:
            break
        move = int(t.h.action[at, j])
        if (
            70 <= move <= 74
            and t.h.action[b, j] == move - 5
            and np.isin(t.p.action_id[b : at + 1, k], [move - 5, move]).all()
        ):
            last = at
            continue
        if t.h.action[at, j] == t.h.action[b, j]:
            span = t.p[last : at + 1, k]
            if at - last <= 10 or (
                (span.action_id == t.h.action[b, j]).all()
                and (span.action_frame[1:] >= span.action_frame[:-1]).all()
            ):
                last = at
                continue
        if at - last <= 46 and t.p.percent[at, j] > t.p.percent[at - 1, j] + 0.1:
            return False, True, at
        break
    return False, False, b


def windows(t):
    strikes = t.h.kind != 0
    actions = np.flatnonzero(strikes.any(1))
    for a, b in zip(actions, actions[1:]):
        if b - a < 6 or b - a > 92 or strikes[b].sum() != 1:
            continue
        j = int(strikes[b].argmax())
        k = 1 - j
        if (t.p.stocks[a] != t.p.stocks[b]).any() or not t.p.hitstun[a, k] or t.p.hitlag[a, k] < 2:
            continue
        if t.h.kind[a, k] != 1 or t.h.source[a, k] != j or t.h.kind[b, j] != 1 or t.h.source[b, j] != k:
            continue
        if t.p.percent[b, j] - t.p.percent[b - 1, j] < 3:
            continue
        # Count the immediate end of the exchange. A returned blow may
        # lead somewhere even if it doesn't end the stock.
        takes, again, through = payoff(t, b, k)
        priority = (
            takes,
            max(0, int(t.p.hitstun[a, k]) - 12) + 9 * again + max(0, -float(t.p.pos_y[a, k])),
        )
        yield int(a), int(b), k, takes, bool(again), int(through), priority


def experiments(source, k, lag, before):
    """One-pad controls. Do not replace a long stretch with no input."""
    release = lag - 2
    labels = []
    pads = []
    for x, y in (
        (0, 0),
        (-75, 27),
        (75, 27),
        (-27, -75),
        (27, -75),
        (0, -80),
        (0, 80),
        (75, -27),
        (-75, -27),
        (-27, 75),
        (27, 75),
        (80, 0),
        (-80, 0),
    ):
        if not 0 <= release < before:
            break
        data = source.copy()
        data.main_x[release, k], data.main_y[release, k] = x, y
        if not np.array_equal(source, data):
            labels.append("angle")
            pads.append(data)
    if release > 0 and release < before:
        data = source.copy()
        for key in ("main_x", "main_y", "c_x", "c_y"):
            data[key][:release, k] = 0
        if not np.array_equal(source, data):
            labels.append("early")
            pads.append(data)
    # Just the local decision during hitlag or shortly after impact.
    for change in boundaries.edits(source, stop=min(before, lag + 14)):
        if change.player != k:
            continue
        for delta in (-1, 1):
            labels.append("unit" if change.channel in boundaries.FIELDS else "timing")
            pads.append(boundaries.gesture(source, change, delta))
    return labels, pads


def losses(t, m, player, stocks):
    """First loss, still in hitstun, without an intermediate impact or trade."""
    active = np.arange(t.shape[1])[None] < m[:, None]
    death = (t.p.stocks[:, :, player] < stocks[player]) & active
    at = death.argmax(1)
    before = np.arange(t.shape[1])[None] < at[:, None]
    through = np.arange(t.shape[1])[None] <= at[:, None]
    valid = (at > 0) & ~((t.p.hitstun[:, :, player] == 0) & before).any(1)
    valid &= ~(((t.p.stocks[:, :, 1 - player] != stocks[1 - player]) | t.h.kind.any(2)) & through).any(
        1
    )
    return np.where(valid, at + 1, 0)


def check(e, rows, *, cap=19500):
    """Test one change at a time after each selected launch."""
    saved = e.checkpoint()
    work = duels.Budget(e, cap)
    try:
        rows = rows.view(np.recarray)
        t = e.advance(rows)
        if len(t) != len(rows):
            raise ValueError("Stock extends past end of game")
        e.rollback(saved)
        offers = sorted(windows(t), key=lambda r: r[-1], reverse=True)
        # Allocate to the most dangerous positions first. Return to
        # chronological order to share one replay of their prefixes.
        priority = []
        remaining = cap
        for a, b, k, takes, again, paid, _ in offers:
            length = min(len(rows) - 1 - a, 105)
            n = min(74, remaining // length)
            if n < 8:
                continue
            source = rows[a + 1 : a + 1 + length]
            labels, pads = experiments(source, k, int(t.p.hitlag[a, k]), b - a)
            if pads:
                raw = np.stack(pads[:n])
                priority.append((a, b, k, takes, again, paid, source, labels, raw))
                remaining -= len(raw) * length
        cursor = 0
        found = []
        for a, b, k, takes, again, paid, source, labels, raw in sorted(priority, key=lambda x: x[0]):
            size = len(raw)
            e.advance(rows[cursor : a + 1])
            cursor = a + 1
            trial, m = e.run(raw)
            loss = losses(trial, m, k, t.p.stocks[a])
            if not loss.any():
                continue
            ok = np.flatnonzero(loss)

            def key(q):
                return labels[q] in ("unit", "timing"), labels[q] == "early", -int(loss[q])

            q = max(ok, key=key)
            through = max(paid, a + int(loss[q]))
            if t.p.stocks[through, k] != t.p.stocks[a, k]:
                continue
            first = int(t.frame[a])
            edits = initiative.difference(raw[q], source, first + 1, k)
            found.append(
                dict(
                    start=first,
                    player=k,
                    input=edits,
                    method=labels[q],
                    reply=int(t.frame[b]),
                    move=int(t.h.action[b, 1 - k]),
                    payoff=int(t.frame[paid]),
                    death=first + int(loss[q]),
                    through=int(t.frame[through]),
                    trials=size,
                    losses=len(ok),
                    converted=again,
                    finish=takes,
                )
            )
        return dict(frames=work.used, tested=len(priority), counters=found)
    finally:
        e.rollback(saved)


def value(proof):
    # Only the best such reversal counts. It pays more if the defender
    # actually wins the exchange, with a decisive one-input timing change.
    return max(
        (
            9.0 + 8 * r["converted"] + 14 * r["finish"] + 5 * (r["method"] in ("unit", "timing"))
            for r in proof["counters"]
        ),
        default=0.0,
    )


def verify(e, rows, info):
    """Reproduce the counter and uninterrupted loss from the same hit."""
    start = info["start"]
    k = info["player"]
    j = 1 - k
    span = info["through"] - start
    if (
        int(e.now.frame) != start
        or len(rows) != span
        or e.now.h[k].source != j
        or not e.now.p[k].hitstun
    ):
        return False
    other = initiative.restore(rows, start + 1, k, info["input"])
    now = info["reply"] - start - 1
    # Verify that the recorded difference has the advertised size, as
    # well as checking the two outcomes against the same opponent.
    labels, pads = experiments(rows.view(np.recarray), k, int(e.now.p[k].hitlag), now + 1)
    if not any(
        name == info["method"] and np.array_equal(other, pad) for name, pad in zip(labels, pads)
    ):
        return False
    t, m = e.run(np.stack([rows, other]))
    loss = int(losses(t, m, k, e.now.p["stocks"])[1])
    chosen = t[0]
    if not (0 <= now < span) or m[0] != span:
        return False
    if "payoff" in info:
        took, again, at = payoff(chosen, now, k)
        if (took, again, int(chosen.frame[at])) != (info["finish"], info["converted"], info["payoff"]):
            return False
    return bool(
        loss > 0
        and loss == info["death"] - start
        and not chosen.h.kind[:now].any()
        and chosen.h.kind[now, j] == 1
        and chosen.h.source[now, j] == k
        and chosen.h.action[now, j] == info["move"]
        and not chosen.h.kind[now, k]
        and chosen.p.stocks[-1, k] == e.now.p[k].stocks
    )
