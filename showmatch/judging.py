"""Judge a fork without knowing its provenance, target or expected result.

The search and the evaluation harness can both use this reader. It sees
only the current state and a batch of anonymous joint controller tapes.
No archived frame numbers, move inputs or test labels enter the ranking.
"""

from dataclasses import dataclass, field as dataclass_field
import numpy as np
from arena import blank, portable
from geometry import layout
import decisions
import events


@dataclass
class Line:
    pads: np.recarray
    provider: str
    work: int = 0
    index: int = -1
    score: float = -np.inf
    early: int = 0
    rank: int | None = None
    loss: str | None = None
    facts: dict = dataclass_field(default_factory=dict)


def change(a):
    return np.r_[True, a[1:] != a[:-1]]


def outline(e, t, flight):
    """Read chronological relationships. A setup must have a payoff."""
    h = t.h.kind != 0
    a = t.p.action_id
    x = t.p.pos_x
    y = t.p.pos_y
    f = t.frame
    p = t.p
    total = len(t)
    hits = np.flatnonzero(h.any(1))
    last = int(hits[-1]) if len(hits) else -1
    out = {"hits": len(hits), "hit": int(f[last]) if last >= 0 else None}
    wall = np.isin(a, [202, 203, 204])
    both = np.flatnonzero(h.all(1))
    losses = np.diff(np.vstack([e.last.p.stocks, t.p.stocks]).astype(int), axis=0) < 0
    ties = np.flatnonzero(losses.all(1))
    if len(ties):
        out["simultaneous"] = int(f[ties[0]])
        for i in both:
            if (p.speed_y_attack[i] >= -0.25).any():
                continue
            for k in both[(both > i) & (both < ties[0])]:
                if wall[i:k].any(0).all():
                    techs = wall[i:k].argmax(0) + i
                    out["retrade"] = dict(
                        spikes=int(f[i]),
                        walls=f[techs].astype(int).tolist(),
                        hit=int(f[k]),
                        loss=int(f[ties[0]]),
                        gap=int(k - techs.min()),
                    )
                    break
            if "retrade" in out:
                break
    if last < 0:
        return out
    if flight is not None:
        on = np.flatnonzero(flight.exists)
        for ident in np.unique(flight.spawn_id[on]):
            live = on[flight.spawn_id[on] == ident]
            owner = flight.owner[live].astype(int)
            transitions = live[1:][np.diff(owner) != 0]
            if not len(transitions):
                continue
            for j in (0, 1):
                stop = np.flatnonzero((t.h.kind[:, j] == 2) & (np.arange(total) > transitions[-1]))
                stop = stop[stop <= live[-1] + 2]
                if len(stop) and owner[-1] != j:
                    k = stop[0]
                    out["reflected"] = dict(
                        item=int(ident),
                        flips=f[transitions].astype(int).tolist(),
                        hit=int(f[k]),
                        receiver=j,
                        interrupted=int(a[k - 1, j]),
                        grabbed=bool(a[k - 1, j] in (212, 214)),
                    )
    stage = layout(e.now)
    for j in (0, 1):
        k = 1 - j
        attack = np.flatnonzero(h[:, k])
        struck = np.flatnonzero(h[:, j])
        if not len(attack) and not len(struck):
            continue
        # Consecutive aerial -> one ground tick -> fall chains. A
        # canceled landing after a whiff cannot lengthen a string.
        steps = (
            np.flatnonzero(
                (a[1:-1, j] >= 70) & (a[1:-1, j] <= 74) & (a[1:-1, j] != a[:-2, j]) & (a[2:, j] == 29)
            )
            + 1
        )
        chain = []
        for land in steps:
            prior = attack[(attack < land) & (attack >= land - 20)]
            if not len(prior):
                chain = []
                continue
            s = int(prior[-1])
            if chain and (s <= chain[-1][1] or s - chain[-1][1] > 18):
                chain = []
            chain.append((s, land))
            later = hits[hits > land]
            if len(later) and len(chain) > len(out.get("cycles", [])):
                out["cycles"] = [[int(f[u]), int(f[v])] for u, v in chain]
                out["exit"] = int(f[later[0]])
                out["chase"] = round(abs(float(x[later[0], j] - x[land, j])), 2)
        broken = np.flatnonzero(a[:, k] == 205)
        for b in broken[:1]:
            contact = attack[attack > b]
            if len(contact):
                i = contact[0]
                if p.hurtbox_state[i - 1, k] and not p.hurtbox_state[i, k]:
                    out["pressure"] = dict(
                        break_at=int(f[b]), hit=int(f[i]), cancels=int((steps < i).sum())
                    )
        # The return matters more than how far someone fell.
        last_hit = attack[-1] if len(attack) else last
        low = float(y[: last_hit + 1, j].min())
        if len(attack) and (low < -30 or wall[:last_hit, j].any()):
            out.setdefault("recoveries", []).append(
                dict(
                    player=j,
                    low=round(low, 3),
                    hit=int(f[last_hit]),
                    tech=bool(wall[:last_hit, j].any()),
                    height=round(float(y[last_hit, j]), 2),
                )
            )
        buried = (y[:last_hit, j] < -32) & (np.abs(x[:last_hit, j]) < stage.edge - 20)
        if (
            len(attack)
            and buried.any()
            and e.match.stage == "POKEMON_STADIUM"
            and np.isin(t.stadium_type[:last_hit][buried], [3, 6, 9, 4]).any()
            and (np.abs(x[:last_hit, j]) < stage.edge - 5).all()
            and y[last_hit, j] > -10
            and not losses[: last_hit + 1].any()
        ):
            out["underpass"] = dict(
                player=j, low=round(low, 3), hit=int(f[last_hit]), move=int(t.h.action[last_hit, k])
            )
        # A challenge at the ledge, or a slow high-commitment attack.
        char = e.match.chars[j]
        if char in (2, 25):
            special = np.isin(a[:, j], [347, 348])
            if char == 25:
                special |= a[:, j] == 56
            for start in np.flatnonzero(special & change(a[:, j])):
                end = start + int(np.flatnonzero(np.r_[a[start:, j] != a[start, j], True])[0])
                if end - start < 24:
                    continue
                strike = attack[(attack >= start) & (attack <= end)]
                counter = struck[struck >= start]
                if len(counter) and (not len(strike) or counter[0] < strike[0]):
                    at = counter[0]
                    out["intercept"] = dict(
                        player=k,
                        start=int(f[start]),
                        hit=int(f[at]),
                        elapsed=int(at - start),
                        threat=int(a[start, j]),
                    )
                    grab = (a[start:at, k] == 252) | (a[start:at, k] == 253)
                    if grab.any() and y[:at, k].min() < -29 and at <= end + 48:
                        out["escaped"] = dict(
                            start=int(f[start]),
                            ledge=int(f[start + np.flatnonzero(grab)[0]]),
                            hit=int(f[at]),
                            threat=int(a[start, j]),
                            player=k,
                        )
                if not len(strike):
                    continue
                at = strike[0]
                # A player who has already committed to an edgeguard is
                # different from one who runs off into a visible windup.
                runs = np.flatnonzero(
                    (p.on_ground[start:at, k] > 0)
                    & (p.on_ground[start + 1 : at + 1, k] == 0)
                    & (
                        (a[start + 1 : at + 1, k] == 29)
                        | (np.abs(x[start + 1 : at + 1, k]) > stage.edge - 0.6)
                    )
                )
                if len(runs) and runs[0] > 6 and at - start > 26:
                    out["telegraph"] = dict(
                        victim=k, start=int(f[start]), step=int(f[start + runs[0] + 1]), hit=int(f[at])
                    )
        for start in np.flatnonzero(np.isin(a[:, j], [212, 214]) & change(a[:, j])):
            end = start + int(np.flatnonzero(np.r_[a[start:, j] != a[start, j], True])[0])
            candidates = struck[(struck > start) & (struck <= end + 10)]
            if not len(candidates) or np.isin(a[start : end + 1, j], [213, 215]).any():
                continue
            if candidates[0] - start < 4:
                continue
            out["grab"] = dict(grabber=j, start=int(f[start]), punish=int(f[candidates[0]]))
        # An attack aimed at the end of a launch. Preserve the distance
        # traveled and the number of victim inputs toward the pursuer.
        for prev, nxt in zip(attack, attack[1:]):
            if nxt - prev < 12 or nxt - prev > 62 or h[prev + 1 : nxt, j].any():
                continue
            amount = float(p.percent[nxt, k] - p.percent[nxt - 1, k])
            if amount < 14 or p.hitlag[prev, k] < 2:
                continue
            span = int(p.hitlag[prev, k]) - 1
            release = min(prev + span, nxt - 1)
            travel = abs(float(x[nxt, j] - x[release, j]))
            toward = (x[prev, j] - x[prev, k]) * np.sign(x[release, k] - x[prev, k])
            distance = float(abs(x[release, k] - x[prev, k]))
            info = dict(
                attacker=j,
                first=int(f[prev]),
                hit=int(f[nxt]),
                release=int(f[release]),
                travel=round(travel, 2),
                damage=round(amount, 2),
                move=int(t.h.action[nxt, k]),
                approach=round(distance if toward > 0 else -distance, 2),
            )
            if travel >= 6 and (amount >= 18 or distance > 7):
                out["reach"] = info
            if travel < 6 and toward > 0 and distance > 7:
                out["assist"] = info
    return out


def probe_runoff(e, rows, meta, budget):
    """Hold the slow attack fixed. Can changing only the approach earn a hit?"""
    s = meta["step"] - int(e.now.frame) - 1
    j = meta["victim"]
    end = meta["hit"] - int(e.now.frame)
    if end <= s + 1:
        return None
    choices = []
    data = rows[:end].copy().view(np.recarray)
    start = np.flatnonzero(
        (data.c_x[s:end, j] != 0) | (data.c_y[s:end, j] != 0) | (data.buttons[s:end, j] & 256)
    )
    if start.size:
        at = int(start[0]) + s
        for k in range(max(0, at - 5), end):
            if k == at:
                continue
            d = data.copy()
            for name in ("c_x", "c_y", "buttons"):
                d[name][k, j] = d[name][at, j]
                d[name][at, j] = 0
            choices.append(d)
    for k in range(s, end - 4):
        d = data.copy()
        d.main_x[k : k + 4, j] = -80 * np.sign(d.main_x[s, j])
        choices.append(portable(d))
    n = budget.fit(len(choices), end)
    if not n:
        return None
    trace, _ = e.run(np.stack(choices[:n]))
    counter = trace.h.kind[:, s:, 1 - j].any(1) & ~trace.h.kind[:, s:, j].any(1)
    if counter.any():
        i = int(np.flatnonzero(counter)[0])
        return dict(counter=int(trace.frame[i, s + trace.h.kind[i, s:, 1 - j].argmax()]))
    return None


def neutral_release(e, rows, meta, budget):
    """Remove defender stick motion in hitlag, keep attack and timing fixed."""
    if not budget.fit(1, len(rows)):
        return None
    prev, hit, end = [meta[key] - int(e.now.frame) - 1 for key in ("first", "hit", "release")]
    j = 1 - meta["attacker"]
    check = rows.copy().view(np.recarray)
    for name in ("main_x", "main_y", "c_x", "c_y"):
        check[name][prev + 1 : end + 1, j] = 0
    result, _ = e.run(check[None])
    same = (result.h.action[0, :, j] == meta["move"]) & (result.h.kind[0, :, j] != 0)
    ix = np.flatnonzero(same & (np.abs(np.arange(len(rows)) - hit) <= 5))
    return dict(
        hit=int(result.frame[0, ix[0]]) if len(ix) else None,
        damage=round(float(result.p.percent[0, ix[0], j] - result.p.percent[0, ix[0] - 1, j]), 2)
        if len(ix)
        else 0.0,
    )


def stop_short(e, rows, t, meta, budget):
    """Keep the attack and the defender fixed. Remove the approach
    between launch and startup, leaving the attack command intact.
    """
    j = meta["attacker"]
    k = 1 - j
    first, hit = [meta[key] - int(e.now.frame) - 1 for key in ("first", "hit")]
    a = t.p.action_id[:, j]
    launch = t.p.action_id[hit, j]
    startup = hit
    while startup > first and a[startup - 1] == launch:
        startup -= 1
    # The attack register can change one tick after its C-stick edge.
    end = startup - 1
    if end <= first + 1 or not budget.fit(1, len(rows)):
        return None
    check = rows.copy()
    check.main_x[first + 1 : end, j] = 0
    if np.array_equal(check, rows):
        return None
    result, _ = e.run(check[None])
    active = (abs(np.arange(len(rows)) - hit) <= 5) & (result.h.kind[0, :, k] != 0)
    hits = np.flatnonzero(active & (result.h.action[0, :, k] == meta["move"]))
    amount = max(
        (float(result.p.percent[0, i, k] - result.p.percent[0, i - 1, k]) for i in hits), default=0.0
    )
    return dict(
        from_frame=meta["first"] + 1,
        through=int(t.frame[end - 1]),
        hit=bool(len(hits)),
        damage=round(amount, 2),
        needed=amount < 0.85 * meta["damage"],
    )


def probe_grab(e, rows, t, meta, budget):
    """One-unit counterfactuals on either port. Keep all buttons fixed."""
    j = meta["grabber"]
    offset = int(e.now.frame) + 1
    first = meta["start"] - offset
    end = meta["punish"] - offset
    limit = min(end + 1, first + 31)
    changes = []
    tests = []
    for when in range(max(0, first - 27), limit):
        for port in [j, 1 - j]:
            for field in ("main_x", "main_y"):
                if not int(rows[field][when, port]):
                    continue
                for delta in [-1, 1]:
                    new = rows[:limit].copy()
                    new[field][when, port] += delta
                    portable(new[when : when + 1])
                    original = int(rows[field][when, port])
                    if abs(int(new[field][when, port]) - original) != 1:
                        continue
                    tests.append(new)
                    changes.append((when, port, field, original, original + delta))
    if not tests:
        return None
    n = budget.fit(len(tests), limit)
    for i in range(0, n, 128):
        out, _ = e.run(np.stack(tests[i : min(i + 128, n)]))
        caught = np.isin(out.p.action_id[:, :, j], [213, 215])
        caught[:, :first] = False
        if caught.any():
            k, at = np.argwhere(caught)[0]
            frame, port, field, before, after = changes[i + k]
            return dict(
                frame=offset + frame,
                port=port,
                field=field,
                original=before,
                changed=after,
                grab=offset + int(at),
            )
    return None


def grab_timing(e, rows, meta, work):
    """A one-frame grab race, with all other inputs held fixed."""
    offset = int(e.now.frame) + 1
    j = meta["grabber"]
    k = meta["start"] - offset
    stop = meta["punish"] - offset
    if k < 1 or stop <= k or stop >= len(rows):
        return None
    if not rows["buttons"][k, j] & 16 or rows["buttons"][k - 1, j] & 16:
        return None
    if not work.fit(1, stop):
        return None
    alt = rows[:stop].copy()
    alt["buttons"][k, j] ^= 16
    alt["buttons"][k - 1, j] |= 16
    t, m = e.run(alt[None])
    a = t.p.action_id[0]
    if (
        m[0] == stop
        and a[-1, j] in (213, 215)
        and a[-1, 1 - j] in (223, 226)
        and a[-2, j] in (212, 214)
    ):
        return dict(port=j, press=meta["start"], earlier_catch=meta["punish"] - 1)
    return None


def read(e, pads, t, flight, work, coast=True):
    info = outline(e, t, flight)
    if coast and info["hits"]:
        proof = decisions.probe_coast(e, pads, t, work)
        if proof:
            info["coast"] = proof
    if "assist" in info:
        info["assist"]["neutral"] = neutral_release(e, pads, info["assist"], work)
    if "reach" in info:
        info["reach"]["neutral"] = neutral_release(e, pads, info["reach"], work)
        info["without_approach"] = stop_short(e, pads, t, info["reach"], work)
    if "telegraph" in info:
        info["telegraph"]["alternative"] = probe_runoff(e, pads, info["telegraph"], work)
    if "grab" in info:
        timing = grab_timing(e, pads, info["grab"], work)
        if timing:
            info["grab_timing"] = timing
        info["grab"]["change"] = probe_grab(e, pads, t, info["grab"], work)
    return info


def consequences(info):
    """Value a converted opportunity. Discount repeated evidence of the
    same event. A one-frame movement that changes nothing adds nothing."""
    earned = []
    penalty = 0.0
    if info.get("coast"):
        d = info["coast"]
        earned.append(5 + 0.18 * d["risk"] + min(4.0, 2.0 * len(d["neighbors_lost"])))
    if info.get("grab", {}).get("change") or info.get("grab_timing"):
        earned.append(10.0)
    if info.get("retrade"):
        earned.append(12.0 + 2.0 * (info["retrade"]["gap"] <= 20))
    if info.get("pressure"):
        earned.append(9.0 + min(4, info["pressure"]["cancels"] * 0.7))
    if info.get("escaped"):
        earned.append(12.0)
    elif info.get("intercept"):
        earned.append(5.0)
    if info.get("underpass"):
        earned.append(12.0)
    if info.get("cycles"):
        earned.append(min(9.0, 2.0 * len(info["cycles"])) + min(4.0, info["chase"] * 0.2))
    if info.get("reflected"):
        item = info["reflected"]
        earned.append(min(9.0, 2.0 * len(item["flips"])) + 4.0 * item["grabbed"])
    if info.get("reach"):
        r = info["reach"]
        if r.get("neutral") and r["neutral"]["hit"] is not None:
            needed = (info.get("without_approach") or {}).get("needed", False)
            resistance = min(2.0, max(0, -r["approach"]) * 0.2)
            # If skipping SDI turns the strong hit into a weak one, the
            # defender may have helped place themselves on the sweetspot.
            # Reward reach that preserves the hit against both releases.
            stable = min(1.0, r["neutral"]["damage"] / max(1.0, r["damage"]))
            voluntary = max(0.0, 1.0 - stable) * min(10.0, abs(r["approach"]))
            earned.append(4.0 + min(4.0, r["travel"] * 0.25) + 3.5 * needed + resistance - voluntary)
    if info.get("telegraph", {}).get("alternative"):
        penalty += 23.0
    help = info.get("assist", {}).get("neutral")
    if help and help["hit"] is None:
        penalty += 14.0
    return max(earned, default=0.0) * 0.8 + min(5.0, sum(earned) * 0.2) - penalty


def rank(e, choices, work, *, keep=24):
    """Rerun anonymous proposals using their actual lengths. The cheap
    shortlist and delayed conversion grade never inspect provider names.
    The caller can examine how a held-out line fell out of contention.
    """
    if not choices:
        return []
    n = len(choices)
    width = max(len(c.pads) for c in choices)
    if work.fit(n, width) < n:
        raise ValueError("Insufficient ranking reserve")
    data = blank(n, width)
    lengths = np.asarray([len(c.pads) for c in choices], np.int32)
    for i, row in enumerate(choices):
        data[i, : lengths[i]] = row.pads
    t, m, f = e.run(data, follow=(86, -1))
    m = np.minimum(m, lengths)
    active = np.arange(width)[None, :] < m[:, None]
    # The interval between purposeful contacts includes pressure. Treat
    # a shield being struck or an item changing hands as an interaction
    # without attributing extra damage to it.
    a = t.p.action_id
    pressure = active & (
        (a == 181)
        & (
            np.diff(t.p.hitlag, axis=1, prepend=e.last.p.hitlag[:, None, :].repeat(n, 0).astype(int))
            > 0
        )
    ).any(2)
    pressure[:, 1:] |= (
        (f.exists[:, 1:] != 0)
        & (f.exists[:, :-1] != 0)
        & (f.spawn_id[:, 1:] == f.spawn_id[:, :-1])
        & (f.owner[:, 1:] != f.owner[:, :-1])
        & active[:, 1:]
    )
    scores, coast = decisions.assess(e, t, m, pressure=pressure)
    z = events.measure(e.last, t, m, threads=e.threads)
    flags = z["flags"]
    # These short-lived slots are reserved by the observed simulation,
    # including weak contacts and near misses. The final score has to
    # justify them, independently of who proposed each line.
    leads = (np.isin(t.p.action_id, [205, 212, 214, 252, 203, 204]) & active[:, :, None]).any((1, 2))
    leads |= (np.isin(t.p.action_id, [347, 348, 56]) & active[:, :, None]).any((1, 2))
    leads |= ((t.p.pos_y < -19) & active[:, :, None]).any((1, 2))
    leads |= (f.exists.astype(bool) & active).any(1)
    leads |= ((flags & (events.BREAK | events.EC | events.FIRST)) > 0).any(1)
    clean = (z.miss.sum(1) == 0) & (z.halo.sum(1) == 0)
    leads = (leads | coast) & clean
    scores += np.clip((z.stride.sum(1) - 0.6 * m) * 0.018, -2.0, 3.0)
    # A stationary windup or a defender already locked in shieldstun
    # is not waiting. Penalize a free fighter who could be doing more.
    waiting = ((a == 14) | (a == 253)) & (t.p.hitlag == 0) & (t.p.hitstun == 0) & active[:, :, None]
    scores -= 0.18 * np.maximum(0, waiting.sum((1, 2)) - 10)
    # The contact summary counts damage. Pressure on a live shield and
    # a reflected projectile are real contacts too. Do not let the fast
    # pass silently turn either into a long stream of whiffs.
    challenges = pressure.sum(1)
    scores += 1.45 * np.minimum(5, challenges)
    scores += np.where(
        challenges > 1, np.minimum(3.0, 0.33 * z.whiff.sum(1) + 0.02 * z.lull[:, 0]), 0.0
    )
    order = np.argsort(-scores, kind="stable")
    # Preserve informative representatives. Do not use tape hashes
    # to identify either the reference or the altered controls.
    selected = set(order[:keep])
    selected.update(i for i in order if leads[i])
    for k, i in enumerate(order):
        line = choices[i]
        line.early = k + 1
        line.score = float(scores[i])
        line.index = int(i)
        line.loss = None if i in selected else "shortlist"
    # All candidate outcomes, even the independent control, are counted.
    # Unused probes of cut lines are diagnostic only and cannot reinstate
    # a candidate after selection.
    for i in order:
        line = choices[i]
        size = m[i]
        if not size:
            continue
        info = read(e, data[i, :size], t[i, :size], f[i, :size], work, bool(coast[i]))
        line.facts = info
        if line.loss is None:
            line.score += consequences(info)
    finalists = sorted((line for line in choices if line.loss is None), key=lambda c: -c.score)
    for k, line in enumerate(finalists):
        line.rank = k + 1
        if k:
            line.loss = "final"
    work.note("selection", offered=n, retained=len(finalists))
    return finalists
