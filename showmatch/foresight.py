"""Continue different threats until their effects on the next decisions are known.

A search starts at a playable prefix. We can try a future landing, a contested
recovery, a grab release or a collision that almost happened. The score that
keeps a setup available is dropped before comparing the completed exchanges.
"""

import numpy as np
import challenges
import duels
import events as ev
import extensions
import geometry
import hitboxes
import interceptions
import partners
import shield_shift
import talents
import specialties
from initiative import Start, clean, spread
import proposals as pr
from contests import Route

FOOTWORK = ev.PIVOT | ev.MOON | ev.EC | ev.NIL | ev.TEETER | ev.WAVE | ev.LEDGEDASH
RECOVERY = ev.METEOR | ev.SLIDE | ev.WALL | ev.CEIL | ev.LEDGE


def potential(e, last, z, frames):
    """What can still happen after a contact? Only steers exploration."""
    p = last.p
    stage = geometry.layout(e.now)
    lower = geometry.below(last, p.pos_x[:, 0], p.pos_y[:, 0], allow=4, stage=stage)
    other = geometry.below(last, p.pos_x[:, 1], p.pos_y[:, 1], allow=4, stage=stage)
    height = p.pos_y - np.stack([lower, other], 1)
    # A descending player about to land while the opponent is launched.
    falling = (p.speed_y_self < -0.1) & (height >= -2) & (height < 7) & (~p.on_ground.astype(bool))
    follow = (falling & (p.hitstun[:, ::-1] > 8) & (p.hitstun == 0)).any(1)
    low = (p.pos_y < stage.platform_y + 8) & (p.pos_y > -42)
    wall = np.abs(np.abs(p.pos_x) - stage.edge) < 14
    collision = (low & wall & (p.hitstun > 0)).any(1)
    # Either a victim can escape to another surface or an attacker
    # can immediately cancel. Use an estimated landing only as a hint.
    window = (p.hitstun > 6) & (p.hitstun < 48) & (p.speed_y_attack < 0.4) & (height < 19)
    shared = (np.abs(p.pos_x[:, 0] - p.pos_x[:, 1]) < 32) & (np.abs(p.pos_y[:, 0] - p.pos_y[:, 1]) < 21)
    return 2.2 * follow + 1.7 * collision + 1.35 * window.any(1) + 1.1 * shared


def extend(e, start, batch, width, *, work=None):
    d, t, m, z = batch[:4]
    p = t.p[:, -1]
    origin = e.last.p[0]
    i = np.arange(len(d))
    # Only score a new contact. A shield, throw and glancing hit can
    # initiate a search without pretending that they were another attack.
    impact = t.h[:, -1]
    hit = (((impact.kind == 1) & (impact.source == [1, 0])) | (impact.kind == 2)) & (z.dmg > 0.01)
    ok = hit.any(1) & clean(z) & (z.whiff.sum(1) <= 1)
    if not ok.any():
        return []
    k = np.argmax(z.dmg * hit, 1)
    j = 1 - k
    flags = z["flags"]
    both = flags[:, 0] | flags[:, 1]
    motion = z.stride.sum(1)
    hurt = hit.all(1)
    move = z.move[i, k].astype(int)
    repeat = np.zeros(len(d), bool)
    stale = repeat.copy()
    # Include long gaps inside a single fighter animation, e.g. the
    # rising and late hits of a Parasol. A fresh attack resets attack_at.
    same_swing = (
        (impact.kind[i, k] == 1)
        & (p.action_id[i, j] == move)
        & (origin.action_id[j] == move)
        & (z.attack_at[i, j] == 0)
    )
    tick = (m <= 10) | same_swing
    landing = (move >= 70) & (move <= 74) & (origin.action_id[j] == move - 5) & (z.attack_at[i, j] == 0)
    if start.links:
        prev = start.links[-1]
        repeat = (j == prev["actor"]) & (
            ((move == prev["move"]) & tick) | (landing & (move - 5 == prev["move"]))
        )
        for last in start.links[-3:]:
            stale |= (j == last["actor"]) & (move == last["move"])
    elif start.family == "capture":
        # A blaster firing as part of the throw or a pummel is still
        # part of the setup. It cannot prove the throw converted.
        repeat = (
            (j == start.actor)
            & (origin.action_id[j] >= 219)
            & (origin.action_id[j] <= 222)
            & (z.attack_at[i, j] == 0)
        )
    elif start.family in (*specialties.ORDERS, "read") and start.family != "reflection":
        starter = start.evidence["starter"]
        repeat = (j == start.actor) & (((move == starter) & tick) | (landing & (move - 5 == starter)))
    cancel = None
    if not start.links and start.family == "interrupt":
        actor = start.actor
        states = specialties.switches(origin.char_id[actor])
        activity = t.p.action_id[:, :, actor]
        prev = np.empty_like(activity)
        prev[:, 1:] = activity[:, :-1]
        prev[:, 0] = origin.action_id[actor]
        transition = np.isin(prev, list(states)) & np.isin(activity, [24, 27, 28])
        ok &= transition.any(1)
        cancel = transition.argmax(1)
    if start.family in ("avoid", "guard", "reflection") and not start.links:
        ok &= (j == start.actor) & ~hurt
        if "pose" in start.evidence:
            ok &= m <= 36
    if "stronger" in start.evidence and not start.links:
        # This proposal only pays off if the very next attack combos.
        ok &= (j == start.actor) & ~hurt & ~repeat
        ok &= ((flags[i, k] & ev.TRUE) != 0) & (impact.kind[i, k] == 1)
        ok &= move != start.evidence["starter"]
    if len(start.links) >= 2 and start.links[-1]["tick"] and start.links[-2]["tick"]:
        ok &= ~repeat
    if not ok.any():
        return []
    # If the attacker's displacement alone can't explain the contact,
    # check that the defender was contesting the position. Test the
    # finalist against alternate inputs after building the whole passage.
    close = np.sign(origin.pos_x[j] - origin.pos_x[k])
    slid = (p.pos_x[i, k] - origin.pos_x[k]) * close
    travel = np.abs(p.pos_x[i, j] - origin.pos_x[j])
    tech = (flags[i, k] & (ev.TECH | ev.SLIDE | ev.METEOR | ev.LEDGE)) != 0
    skill = (flags[i, j] & (FOOTWORK | RECOVERY)) != 0
    force = (flags[i, k] & ev.TRUE) != 0
    exposed = (np.abs(origin.pos_x[k]) > geometry.layout(e.now).edge - 4) | (origin.pos_y[k] < -1)
    edge = geometry.layout(e.now).edge
    fed = challenges.helping(origin, t, m, z, 0, edge) | challenges.helping(origin, t, m, z, 1, edge)
    counter = j != start.actor
    if "extending" in start.evidence:
        # Every attack must arrive before the victim gets a single
        # frame to act. A trade or a projectile ends this specific try.
        ok &= ~counter & ~hurt & np.logical_not(fed) & (impact.kind[i, k] == 1)
        ok &= extensions.uninterrupted(t, m, 1 - start.actor)
        if not ok.any():
            return []
    crossing = (origin.pos_x[0] - origin.pos_x[1]) * (p.pos_x[:, 0] - p.pos_x[:, 1]) < 0
    # Independent fast hits and reversals matter more than damage ticks.
    swift = np.clip((43.0 - m) / 19.0, 0, 1.35)
    movement = np.clip((motion / (np.maximum(1, m - int(max(origin.hitlag))) + 4) - 0.34), 0, 1.4)
    answered = (flags[i, j] & (ev.TECH | ev.SLIDE | ev.METEOR | ev.LEDGE)) != 0
    danger = (both & (ev.WALL | ev.CEIL | ev.METEOR | ev.FIRST | ev.SLIDE)) != 0
    reached = (travel > 9) & ((slid < -3) | tech | exposed)
    signal = skill | danger | reached | (crossing & counter)
    # Once one player has taken the initiative, seek a genuine extension
    # through the escape. A back-and-forth exchange isn't a string.
    streak = 0
    for prev in reversed(start.links):
        if prev["tick"]:
            continue
        if prev["actor"] != start.actor or not prev["true"]:
            break
        streak += 1
    link = force & ~counter & ~hurt & ~stale
    prior_damage = start.links[-1]["damage"] if start.links else start.evidence.get("damage", 0)
    gain = (
        2.85 * movement
        + 2.4 * link * (0 < prior_damage < 8)
        + 1.6 * force
        + (2.3 + min(3, streak) * 1.15) * link
        + 2.35 * link * ((travel > 8) | skill)
        + 0.64 * counter
        + 1.8 * np.minimum(1.4, 18.0 * z.steps.sum(1) / (m + 1.0))
        + 1.0 * crossing
        + 2.65 * signal
        + 1.4 * reached
        + 1.15 * answered
        + 0.285 * np.minimum(z.dmg.sum(1), 17)
        + 4.35 * swift
        - 0.48 * np.maximum(0, m - 36)
        - 0.52 * z.idle.sum(1)
        - 0.31 * z.clumsy.sum(1)
        - 1.4 * z.whiff.sum(1)
        - 3.9 * stale
        - 10.0 * fed
        - 1.5 * ((move >= 44) & (move <= 46))
    )
    member = np.full(len(d), -1)
    if len(batch) > 4:
        contributors = partners.owners(impact, p, batch[4][i, m - 1])[i, k]
        for port, fighter in enumerate(e.match.chars):
            if talents.read(fighter)["partner"]:
                member[j == port] = contributors[j == port]
        source = start.links[-1] if start.links else start.evidence
        prev_member = source.get("member", -1)
        if prev_member >= 0:
            if source.get("move", source.get("starter")) in partners.SPIN:
                spin = (j == start.actor) & np.isin(move, partners.SPIN)
                repeat |= spin
                stale |= spin
            change = (member >= 0) & (member != prev_member)
            change &= (j == start.actor) & (m <= 42) & ~hurt & ~stale
            gain += 4.2 * change
    gain = np.where(repeat, 0.0, gain)
    priority = gain + potential(e, t[:, -1], z, m)
    priority += np.where(repeat, -1, 0)
    if "pursue" in start.evidence:
        interceptions.prioritize(start, origin, edge, t, m, z, ok, priority)
        if not start.links:
            ok &= ~repeat & (impact.kind.sum(1) > 0)
        if not ok.any():
            return []
    result = []
    keys = [j, move, (p.pos_x.mean(1) // 10), k + 2 * signal, tech, m // 9]
    for a in duels.diverse(ok, priority, keys, width):
        fact = dict(
            frame=int(t.frame[a, -1]),
            actor=int(j[a]),
            move=int(move[a]),
            tick=bool(repeat[a]),
            true=bool(force[a]),
            trade=bool(hurt[a]),
            chase=bool(reached[a]),
            travel=round(float(travel[a]), 2),
            pressure=bool(signal[a]),
            escape=bool(tech[a] or answered[a]),
            movement=int(flags[a, j[a]] & (FOOTWORK | RECOVERY)),
            item=bool(t.h.kind[a, -1, k[a]] == 2),
            damage=round(float(z.dmg[a].sum()), 2),
        )
        if member[a] >= 0:
            fact["member"] = int(member[a])
        if cancel is not None:
            fact["jump_cancel"] = int(t.frame[a, cancel[a]])
        if fact["item"]:
            if work is not None and work.fit(1, int(m[a])) == 0:
                continue
            if not specialties.item(e, d[a, : m[a]], int(k[a])):
                continue
        result.append(
            Start(
                duels.join(start.rows, duels.clamp(d[a, : m[a]].copy())),
                int(j[a]),
                start.evidence,
                start.score + float(priority[a]),
                start.score + float(gain[a]),
                [*start.links, fact],
            )
        )
    return result


def convert(line):
    """Compare only sequences which made something of the approach."""
    real = [a for a in line.links if not a["tick"]]
    if len(real) < 2 or line.links[-1]["tick"]:
        return
    base = line.evidence
    first = base["contact"]
    # Separately count an independent counter and an exchange of attacks.
    times = np.diff([first, *[r["frame"] for r in real]])
    if max(times) > 83 or len(set((x["actor"], x["move"]) for x in real)) < 2:
        return
    turn = sum(a["actor"] != b["actor"] for a, b in zip(real, real[1:]))
    skill = sum(q["pressure"] or q["escape"] for q in real)
    fast = int((times <= 30).sum())
    if line.family in specialties.ORDERS:
        # A shot inserted in an approach needs a real approach. A fast
        # counter also qualifies if the defender breaks the string.
        if line.family == "shot" and base["travel"] < 6 and real[0]["travel"] < 7:
            return
        if (
            line.family == "setup"
            and not {"hitboxes", "pursue", "extending"}.intersection(base)
            and not (skill and fast and real[0]["actor"] == base["player"] and real[0]["true"])
        ):
            return
        if line.family == "partner" and not (turn or any(r["move"] != base["starter"] for r in real)):
            return
    if line.family == "read" and not (fast and (skill or real[0]["true"])):
        return
    if line.family == "capture":
        # An interception after the defender's choice of tech also
        # counts as a chase. Never reward the throw on its own.
        pursuit = base.get("pursuit")
        if pursuit and (pursuit["contact"] != real[0]["frame"] or real[0]["actor"] != base["holder"]):
            return
        if pursuit and pursuit["tech"]:
            skill += 1
        # A real throw follow-up or an escape with a fight over the landing.
        if real[0]["actor"] != base["holder"] and not (skill and turn):
            return
        if not (skill or fast or (turn and real[0]["true"])):
            return
    if "pursue" in base and not (turn or skill or real[0]["true"] or real[1]["true"]):
        return
    if not (skill or (turn and fast) or {"hitboxes", "pursue", "extending"}.intersection(base)) or not (
        turn or fast or any(x["true"] for x in real)
    ):
        return
    if sum(a["trade"] for a in real) > 1:
        return
    span = len(line.rows)
    at = int(real[-1]["frame"])
    if at - span > first or span > 320:
        return
    previous = base.get("holder", base.get("player"))
    chain = best = links = 0
    relays = 0
    prior = base
    for r in line.links:
        if r["tick"]:
            if not r["true"] or r["trade"]:
                chain = 0
            continue
        if previous == r["actor"] and r["true"] and not r["trade"]:
            chain += 1
            links += 1
        else:
            chain = 0
        if (
            prior.get("member", -1) >= 0
            and r.get("member", -1) >= 0
            and r["member"] != prior["member"]
            and previous == r["actor"]
            and partners.distinct(r["move"], prior.get("move", prior.get("starter")))
            and not (r["trade"] or prior.get("trade"))
            and r["frame"] - prior.get("frame", first) <= 42
        ):
            relays += 1
        prior = r
        previous = r["actor"]
        best = max(chain, best)
    if line.family == "setup" and best < 2 and not {"hitboxes", "pursue"}.intersection(base):
        return
    points = (
        line.score + 1.85 * (turn > 0) + min(4, fast) * 2.1 + min(3, skill) * 1.15 + min(3, best) * 2.45
    )
    # Discount a lengthy approach and repeated near-identical follow-ups.
    points -= 0.124 * len(line.rows) + 0.37 * max(0, max(times) - 38)
    if not links and len(real) > 2:
        points -= 6 + 1.5 * turn
    points += 2.45 * min(relays, 3)
    if "pursuit" in base:
        # The two matched paths hit in different places. Prefer the
        # pursuit when the next exchange also converts promptly.
        witness = base["pursuit"]
        if real[1]["true"] or times[1] <= 34:
            points += min(7.0, witness["separation"] * 0.24) + 1.6 * witness["tech"]
    if points < 5:
        return
    return Route(
        line.rows,
        float(points),
        line.family,
        dict(
            **base,
            replies=line.links,
            turns=int(turn),
            quick=fast,
            longest=best,
            extensions=links,
            actions=len(real),
            conversions=int(skill),
            relays=relays,
            last=at,
        ),
    )


def replies(e, rng, line, work, saved, *, n, width, paired, horizon=None):
    """One real response from an already simulated threat."""
    if not work.fit(1, len(line.rows)):
        return []
    e.rollback(saved)
    t = e.advance(line.rows)
    if len(t) != len(line.rows) or t.done[-1]:
        return []
    if horizon is None:
        horizon = 82 if not line.links or min(e.last.p.pos_y[0]) < 2 else 64
    if "extending" in line.evidence:
        target = e.now.p[1 - line.actor]
        horizon = min(horizon, 46, int(target.hitlag + target.hitstun) + 2)
        if horizon < 3 or target.hitstun == 0:
            return []
    count = work.fit(n, horizon)
    if count < 48:
        return []
    batch = pr.play(e, rng, count, horizon, chase=True, partners=paired)
    z = ev.measure(e.last, batch[1], batch[2], threads=e.threads)
    result = extend(e, line, (*batch[:3], z, *batch[4:]), width, work=work)
    if "stronger" in line.evidence and not line.links:
        e.rollback(saved)
        result = hitboxes.confirm(e, result, work)
    return result


def first_reply(e, rng, options, work, *, fast=False, width=1):
    """Try the counter while there is still a choice of setups.

    The actual next hit competes for a place in the longer search.
    An unanswered near miss or a claim about a future launch never does.
    """
    saved = e.checkpoint()
    pool = []
    paired = partners.present(e)
    try:
        for option in options:
            candidates = replies(
                e,
                rng,
                option,
                work,
                saved,
                n=112 if fast else 264,
                width=3 if fast else 6,
                paired=paired,
                horizon=36 if "pose" in option.evidence else 65,
            )
            pool.extend(candidates)
        return spread(pool, width, lambda a: (a.actor, a.links[0]["move"], a.evidence["contact"]))
    finally:
        e.rollback(saved)


def contested(proof):
    """Answers that need more than a single hit to show their value."""
    return bool(
        {"shield_choice", "pursuit", "pose", "hitboxes", "delayed", "tilt", "tech_roll"}.intersection(
            proof
        )
        or "action" in proof.get("shield_shift", {})
    )


def follow(e, rng, options, work, *, fast=False, width=4, layers=5, log=None):
    """Carry threats in parallel across several decisions with a common start."""
    saved = e.checkpoint()
    finalists = []
    paired = partners.present(e)
    try:
        live = options[:width]
        # Keep enough of the same budget to test the final controls before
        # claiming that the grab needed shield DI or calling a hit a pursuit.
        checks = max(
            (
                2
                if "action" in a.evidence.get("shield_shift", {})
                else 15
                if "extending" in a.evidence
                else 1
                if "pursue" in a.evidence
                else 0
                for a in live
            ),
            default=0,
        )
        remaining = max(0, work.cap - work.used)
        reserve = min(remaining // 10, width * checks * (280 + 82))
        search = duels.Budget(e, remaining - reserve) if reserve else work
        for depth in range(layers):
            if not live:
                break
            pool = []
            for line in live:
                if len(line.links) >= layers:
                    continue
                forks = replies(
                    e,
                    rng,
                    line,
                    search,
                    saved,
                    n=224 if fast else 416,
                    width=max(3, width - 1),
                    paired=paired,
                    horizon=82 if depth == 0 else None,
                )
                for option in forks:
                    settled = convert(option)
                    if settled:
                        finalists.append(settled)
                    if len(option.rows) < 280:
                        pool.append(option)
            if log is not None:
                log.append([len(live), len(pool), len(finalists), work.used])

            # Do not let tiny drift changes during a throw take every slot.
            def key(row):
                entry = row.evidence
                first = next((x for x in row.links if not x["tick"]), row.links[0])
                return row.family, entry.get("throw"), first["actor"], first["move"], row.actor

            live = spread(pool, width, key)
            # A demonstrated choice can lose the first race to an
            # immediate hit. Carry one such plan until it has had a
            # chance to meet a second response, within the same width.
            if depth < 2 and len(live) >= 2:

                def paired_choice(a):
                    return contested(a.evidence)

                if not any(paired_choice(a) for a in live):
                    trial = max(
                        (a for a in pool if paired_choice(a)), key=lambda x: x.priority, default=None
                    )
                    if trial is not None:
                        live[-1] = trial

        # Total points favor a rambling six-hit sequence even if it
        # contains a much better three-hit exchange. Compare efficiencies.
        def efficiency(r):
            links = r.proof["actions"]
            return (r.value + 2.3 * r.proof["longest"]) / (links + 1.2) ** 0.72

        finalists.sort(key=lambda r: -efficiency(r))
        # Retain one competitive alternative with a demonstrated counter
        # to the other pursuit. It still has to win a complete stock.
        if finalists:
            paired = next(
                (r for r in finalists if contested(r.proof)),
                None,
            )
            if (
                paired
                and paired is not finalists[0]
                and efficiency(paired) >= 0.78 * efficiency(finalists[0])
            ):
                finalists.insert(1, paired)
        e.rollback(saved)
        seen = set()
        out = []
        for f in finalists:
            first = f.proof["replies"][0]
            key = (f.reason, first["actor"], first["move"], f.proof.get("throw"), f.proof["last"] // 25)
            if key not in seen:
                shift = f.proof.get("shield_shift", {})
                if "action" in shift:
                    # A late active frame of the same grab could still catch.
                    # Test through the end of the miss with the actual suffix.
                    until = (
                        shield_shift.check(e, f.rows, f.proof)
                        if work.fit(2, len(f.rows)) == 2
                        else None
                    )
                    if until is None:
                        f.proof.pop("shield_shift")
                    else:
                        f.proof["shield_shift"] = dict(shift, miss_until=until)
                if "extending" in f.proof:
                    if not work.fit(1, len(f.rows)):
                        break
                    t, c = e.run(f.rows[None])
                    trace = t[0, : c[0]]
                    mark = extensions.probe(e, f.rows, trace, f.proof, work)
                    if mark is not None:
                        f.proof["drift"] = mark
                    else:
                        pursuit = extensions.pursuit(e, trace, f.proof)
                        if not pursuit:
                            continue
                        f.proof["carry"] = pursuit
                if "pursue" in f.proof:
                    if not work.fit(1, len(f.rows)):
                        break
                    t, c = e.run(f.rows[None])
                    mark = interceptions.check(t[0, : c[0]], duels.edge(e), f.proof)
                    if not mark:
                        continue
                    f.proof["offstage"] = mark
                    f.reason = "offstage"
                out.append(f)
                seen.add(key)
            if len(out) >= width:
                break
        return out
    finally:
        e.rollback(saved)
