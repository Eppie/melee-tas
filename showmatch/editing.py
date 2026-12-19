"""Choose what to redo from the actual inputs of a completed stock.

Score fast *different* interactions and what follows a setup. Localize the
weakest passage in playable time, including slow resets between two moves.
The search can then fork a genuine prefix just before the problem.
"""

from collections import Counter
import numpy as np

import partners

import events as ev
import geometry
import paths

CONTACTS = ("hit", "trade", "grab", "parry", "clash")
DEFENSE = ev.WALL | ev.CEIL | ev.METEOR | ev.SLIDE | ev.LEDGEDASH | ev.PS
MOTION = ev.NIL | ev.EC | ev.MOON | ev.PIVOT | ev.TEETER | ev.WAVE
CHOICES = DEFENSE | MOTION | ev.CLANK
FEATURES = (
    "interactions",
    "damage",
    "quick",
    "pursuit",
    "escape",
    "weak_link",
    "answer",
    "swing",
    "repeated",
    "stationary",
    "empty",
    "commit",
    "travel",
    "trapped",
    "variation",
    "short_states",
    "conversion",
    "crossing",
    "gaps",
    "longest",
    "loss_of_center",
    "climb",
)


def actions(beats):
    """Group ticks, retaining damage and the last frame of each attack."""
    result = []
    for b in beats:
        if b.kind not in CONTACTS:
            continue
        if result and paths.same_attack(result[-1][-1], b):
            result[-1].append(b)
        else:
            result.append([b])
    return result


def trace(before, t, *, beats=None):
    """One entry per independent choice. Count only active play in the lead-in."""
    if beats is None:
        beats = paths.history(before, t)
    groups = actions(beats)
    first = int(before[0].frame)
    p = t.p
    a = p.action_id
    stage = geometry.layout(before[0])
    live = (a > 13).all(1) & (t.frame >= -39)
    unlocked = (p.hitlag == 0) & (p.hitstun == 0)
    age = np.r_[0, np.cumsum(live)]
    x = np.vstack((before.p.pos_x, p.pos_x))
    y = np.vstack((before.p.pos_y, p.pos_y))
    dx = np.diff(x, axis=0)
    dy = np.diff(y, axis=0)
    still = (np.maximum(abs(dx), abs(dy)).max(1) < 0.38) & unlocked.any(1) & live
    prev = np.vstack((before.p.action_id, a))
    change = prev[:-1] != a
    single = np.vstack((change[:-1] & change[1:], [[False, False]]))
    awake = live[:, None] & unlocked
    rise = np.maximum(0, dy) * awake
    drive = abs(dx) * awake
    result = []
    last = first
    for g, group in enumerate(groups):
        b = group[0]
        at = b.frame - first
        end = group[-1].frame - first
        prior = last - first
        start = last
        last = group[-1].frame
        if not 0 <= prior < at <= end <= len(t):
            raise ValueError("Expected ordered contacts inside the trace")
        # Suppress misleading gap lengths across the halo. Get-up and
        # airborne chases remain active if either character can do anything.
        elapsed = int(age[at] - age[prior])
        duration = int(age[end] - age[prior])
        if elapsed <= 0:
            continue
        free = slice(prior, at)
        j = b.actor
        motion = int(b.flags[0] | b.flags[1])
        old = result[-1] if result else None
        same = bool(old and old["actor"] == j and j in (0, 1))
        reverse = bool(old and j in (0, 1) and old["actor"] == 1 - j)
        repeated = bool(
            old and b.moves == old["moves"] and b.boxes == old["boxes"] and not b.after_cancel
        )
        # After a multi-hit move the next link can only carry the
        # previous chain if no frame between damage ticks was free.
        true = bool(
            j in (0, 1)
            and b.flags[1 - j] & ev.TRUE
            and (not same or (p.hitstun[groups[g - 1][0].frame - first - 1 : at - 1, 1 - j] > 0).all())
        )
        weak = bool(same and true and old["damage"] < 8 and b.moves != old["moves"] and elapsed <= 44)
        span = drive[free].sum(0)
        travel = float(span[j] if j in (0, 1) else max(span))
        height = float(rise[free].sum(0).max())
        crossing = bool((x[prior, 0] - x[prior, 1]) * (x[at, 0] - x[at, 1]) < 0)
        deep = bool(max(abs(x[at])) > stage.edge + 2 or min(y[at]) < -4)
        contest = bool((motion & DEFENSE) or b.kind in ("grab", "parry", "clash"))
        pursuit = bool(travel >= 10 and (true or reverse or deep or (motion & ev.TECH)))
        stall = int(still[free].sum())
        stopped = bool(same and travel < 4 and height < 4.5 and elapsed >= 19 and not contest)
        skill = bool(motion & CHOICES)
        damage = sum(sum(q.damage) for q in group)
        # An action change with an immediate exit, separated from the
        # actual displacement. It is a feature, never a goal by itself.
        tiny = int((single[free] & awake[free]).sum())
        speed = float(span.sum())
        distance = float(abs(x[prior, j] - x[at, j])) if j in (0, 1) else 0
        response = bool(reverse and (contest or pursuit or crossing or old["skill"]))
        earns = bool(weak or response or pursuit or true and (skill or crossing))
        conversion = bool(
            old
            and (old["skill"] or old["contest"])
            and elapsed <= 47
            and (earns or reverse or b.kind == "trade" or true)
        )
        run = (old["run"] if old else 0) + 1 if same and true and not repeated else 1
        result.append(
            dict(
                start=start,
                hit=b.frame,
                end=last,
                actor=j,
                kind=b.kind,
                flags=motion,
                moves=b.moves,
                boxes=b.boxes,
                damage=round(float(damage), 2),
                span=duration,
                elapsed=elapsed,
                still=stall,
                stationary=stopped,
                short=tiny,
                travel=round(travel, 2),
                speed=round(speed, 2),
                height=round(height, 2),
                distance=round(distance, 2),
                skill=skill,
                reverse=reverse,
                repeat=repeated,
                after_cancel=b.after_cancel,
                true=true,
                weak=weak,
                contest=contest,
                pursuit=pursuit,
                deep=deep,
                over_edge=bool(j in (0, 1) and (abs(x[at, j]) > stage.edge + 1.0 or y[at, j] < -4)),
                crossing=crossing,
                conversion=conversion,
                response=response,
                run=run,
            )
        )
    return result


def features(rows):
    n = len(rows)
    if not n:
        return np.zeros(len(FEATURES))
    span = max(1, sum(r["span"] for r in rows))

    def mean(key):
        return sum(r[key] for r in rows) / n

    # The features contain no player, move, stage, seed or game identity.
    return np.clip(
        np.array(
            [
                n * 30 / span,
                sum(min(r["damage"], 23) for r in rows) * 3 / span,
                sum(r["elapsed"] <= 29 and not r["repeat"] for r in rows) / n,
                mean("pursuit"),
                mean("contest"),
                mean("weak"),
                mean("response"),
                mean("reverse"),
                mean("repeat"),
                mean("stationary"),
                sum(r["still"] for r in rows) * 4 / span,
                sum(r["kind"] == "trade" for r in rows) / n,
                sum(r["speed"] for r in rows) / span,
                mean("true"),
                len(set(r["moves"] for r in rows)) / n,
                sum(r["short"] for r in rows) * 18 / span,
                mean("conversion"),
                mean("crossing"),
                sum(max(0, r["elapsed"] - 40) for r in rows) / span,
                max(r["run"] for r in rows) / 5,
                mean("deep"),
                mean("height") / 12.0,
            ]
        ),
        0.0,
        2.0,
    )


def conclusion(rows, proof, scene, *, game_over=False):
    """Judge what made the last hit possible, including the preceding reply.

    A threat that changed sides, a chase that had to follow an escape, a
    fight below the lip and a counter after a would-be KO can all make
    the same move feel different. The move alone earns nothing.
    """
    last = rows[-1]
    j = last["actor"]
    prior = rows[-2] if len(rows) >= 2 else None
    earlier = scene.start.history
    same = []
    if j in (0, 1) and last["moves"][j]:
        same = [
            attack.frame
            for attack, ko in zip(earlier, earlier[1:])
            if ko.losses[1 - j] and attack.moves[j] == last["moves"][j]
        ]
    linked = prior and last["elapsed"] <= 45
    reasons = []
    if proof.get("timing_changes"):
        reasons.append("alternate_winner")
    if proof.get("simultaneous") and not proof.get("easy_escape"):
        reasons.append("trade")
    if any(r.get("finish") for r in proof.get("comebacks", {}).get("counters", [])):
        reasons.append("survival")
    if last["pursuit"] and (last["deep"] or last["crossing"] or last["contest"]):
        reasons.append("chase")
    if linked and (last["response"] or prior["response"] and last["true"]):
        reasons.append("reversal")
    if linked and (last["weak"] or last["run"] >= 4 or last["true"] and prior["weak"]):
        reasons.append("extension")
    if linked and last["conversion"] and (prior["contest"] or last["skill"]):
        reasons.append("conversion")
    if last["kind"] == "trade" and (last["deep"] or last["contest"]):
        reasons.append("contested")
    # The main ranking already compares finishing moves across stocks.
    # Ask for a different ending only if the old approach also lacks
    # a payoff. Work backwards enough to change who has the initiative.
    decisive = game_over or scene.finale
    reopen = not reasons and (decisive or same or last["stationary"])
    return dict(
        reasons=reasons,
        previous=same,
        hit=last["hit"],
        start=prior["start"] if prior else last["start"],
        severity=(11.0 * decisive + 5.0 * bool(same) + 3.0 * last["stationary"]) if reopen else 0,
    )


def payoffs(rows, plans):
    """Only the strongest pursuit and the strongest decision can count.

    The pursuit can come from ordinary play. Measure the attacking player's
    own travel after hitstun and check what the next independent action did.
    The decision needs a demonstrated consequence on changed controller
    inputs. Repetition within a stock cannot accumulate credit.
    """
    chased = decision = 0.0
    for a, b in zip(rows, rows[1:]):
        if not (a.get("over_edge") and a["travel"] >= 9 and a["elapsed"] <= 55):
            continue
        if a["repeat"] or b["repeat"] or b["elapsed"] > 46:
            continue
        if not (b["true"] or b["reverse"] or b["contest"] or b["kind"] == "trade"):
            continue
        chased = max(
            chased,
            3.0 + min(4.0, (a["travel"] - 9) * 0.24) + 2.7 * b["reverse"] + 2.0 * b["conversion"],
        )
    for plan in plans:
        if not (
            "replies" in plan
            and (
                plan.get("pursuit")
                or plan.get("shield_choice")
                or plan.get("hitboxes")
                or plan.get("pose")
                or plan.get("alternative")
                and plan.get("origin") == "read"
                or "miss_until" in plan.get("shield_shift", {})
                or plan.get("interruption")
                or plan.get("shield", plan).get("tilt")
            )
        ):
            continue
        replies = [r for r in plan["replies"] if not r["tick"]]
        if len(replies) < 2:
            continue
        x, y = replies[:2]
        wait = x["frame"] - plan["contact"]
        linked = x["true"] or (y["true"] and not y["trade"])
        returned = x["actor"] != y["actor"] and (y["travel"] >= 9 or y["pressure"] or y["escape"])
        if (linked or returned) and wait <= 56 and y["frame"] - x["frame"] <= 46:
            decision = max(decision, 4.0 + 3.0 * linked + 2.5 * returned + 2.0 * (wait <= 32))
    return dict(pursuit=round(chased, 3), choice=decision)


def passages(rows, issues):
    """Find a long, moving conversion that a weaker ending could bury.

    Only inspect complete strings with sustained hitstun. The movements
    have to be made by the pursuer on two distinct approaches. Multiple
    damage ticks of an aerial are already together in a single row.
    """
    for i, row in enumerate(rows):
        n = row["run"]
        if n < 5 or (i + 1 < len(rows) and rows[i + 1]["run"] > n):
            continue
        part = rows[i + 1 - n : i + 1]
        if not all(r["kind"] == "hit" and r["damage"] > 0 for r in part):
            continue
        links = part[1:]
        if any(r["stationary"] or not r["true"] for r in links):
            continue
        reach = sum(r["travel"] >= 10 or r["after_cancel"] for r in links)
        if reach < 2 or len({r["moves"] for r in part}) < 2:
            continue
        if any(src["reason"] == "defense" and src["hit"] <= row["end"] for src in issues):
            continue
        yield dict(
            start=part[0]["hit"],
            through=row["end"],
            count=n,
            moving=reach,
            remaining=len(rows) - i - 1,
        )


def describe(rows, proof, *, scene=None, plans=(), game_over=False):
    """Rank actual passages. Never reward a setup merely for its label."""
    issues = []
    strengths = []
    counts = Counter()
    pace = []
    for i, r in enumerate(rows):
        lead = rows[i - 1] if i else None
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        benefit = 0.0
        costs = {}
        stalled = max(0, r["elapsed"] - 43)
        if stalled:
            # A long dive, chase or desperate tech can earn the extra time.
            relief = (
                0.25 if r["contest"] or (r["deep"] and r["pursuit"]) else 0.68 if r["pursuit"] else 1.0
            )
            costs["gap"] = relief * (0.24 * stalled + 0.22 * max(0, stalled - 20))
        if r["still"] > 6:
            costs["idle"] = 0.67 * (r["still"] - 6)
        if r["stationary"]:
            costs["flat"] = 3.3 + 1.4 * bool(lead and lead["stationary"])
        if r["repeat"] or (
            i >= 3
            and not r.get("after_cancel")
            and r["moves"] == rows[i - 2]["moves"]
            and lead["moves"] == rows[i - 3]["moves"]
        ):
            costs["repeat"] = 5.0 + 1.5 * r["stationary"]
        if (
            lead
            and lead["kind"] in ("parry", "clash", "grab")
            and r["elapsed"] > 48
            and not r["conversion"]
        ):
            costs["dropped"] = 4.0
        if r["conversion"] or r["weak"]:
            benefit += 1.45
        if r["response"] or (r["pursuit"] and r["true"]):
            benefit += 1.0
        quick = r["elapsed"] <= 30 and not r["repeat"] and (r["damage"] or r["contest"])
        if quick:
            benefit += 0.72
        if r["run"] >= 3 and (r["crossing"] or r["pursuit"] or r["skill"]):
            benefit += 1.25
        if r["skill"] and nxt and nxt["conversion"]:
            benefit += 1.25
        if benefit >= 2.3:
            strengths.append(
                dict(
                    start=r["start"],
                    hit=r["hit"],
                    through=nxt["hit"] if nxt and nxt["conversion"] else r["hit"],
                    gain=round(benefit, 2),
                )
            )
        if costs:
            reason = max(costs, key=costs.get)
            counts[reason] += 1
            loss = sum(costs.values())
            issues.append(
                dict(
                    start=r["start"],
                    hit=r["hit"],
                    reason=reason,
                    severity=round(max(0.15, loss - 0.8 * benefit), 2),
                )
            )
        pace.append(benefit)
    # Look for a conspicuous wait on the way into an actual payoff.
    # Try to shorten that wait *with the next impact still intact*.
    for r, nxt in zip(rows, rows[1:]):
        if r["contest"] or r["pursuit"] or r["kind"] != "hit" or nxt["kind"] != "hit":
            continue
        pause = max(0, r["elapsed"] - 39) + max(0, r["still"] - 5)
        earned = (
            nxt["response"]
            or nxt["conversion"]
            or nxt["weak"]
            or (nxt["true"] and nxt["pursuit"] and nxt["run"] >= 3)
        )
        if pause >= 5 and earned and 0 < nxt["hit"] - r["hit"] <= 60:
            issues.append(
                dict(
                    start=r["start"],
                    hit=r["hit"],
                    keep=nxt["hit"],
                    reason="setup",
                    severity=round(6.0 + 0.39 * pause, 2),
                )
            )
            counts["setup"] += 1
    ending = None
    if scene is not None and rows:
        ending = conclusion(rows, proof, scene, game_over=game_over)
        if ending["severity"]:
            issues.append(
                dict(
                    start=ending["start"],
                    hit=ending["hit"],
                    reason="finish",
                    severity=ending["severity"],
                )
            )
            counts["finish"] += 1
    for plan in plans:
        if any(plan.get(k) for k in ("pose", "delayed", "hitboxes")):
            strengths.append(
                dict(
                    start=plan["from_frame"],
                    hit=plan["contact"],
                    through=plan["through"],
                    gain=4.0,
                    alternative=True,
                )
            )
        if plan.get("origin") == "read" or plan.get("pursuit") or plan.get("shield_choice"):
            strengths.append(
                dict(
                    start=plan["from_frame"],
                    hit=plan["contact"],
                    through=plan["through"],
                    gain=7.0,
                    paired=True,
                )
            )
    for row in proof.get("challenges", {}).get("checks", []):
        if row.get("helped", row["suspicious"]):
            issues.append(
                dict(
                    start=row["start"],
                    hit=row["hit"],
                    reason="defense",
                    severity=36.0 if row["ko"] else 19.0,
                )
            )
    if proof.get("locked_attack", {}).get("escapes") or proof.get("survivors"):
        if rows:
            r = rows[-1]
            issues.append(dict(start=r["start"], hit=r["hit"], reason="escape", severity=28.0))
    for saved in proof.get("comebacks", {}).get("counters", []):
        # The best saved counter is already valued in the draft. Retain
        # it when possible while shortening a weaker part of the stock.
        strengths.append(
            dict(
                start=saved["start"],
                hit=saved["reply"],
                through=saved["through"],
                gain=4.5 + 3.0 * saved["finish"] + 1.5 * saved["converted"],
            )
        )
    issues.sort(key=lambda r: -r["severity"])
    strengths.sort(key=lambda r: -r["gain"])
    x = features(rows)
    outcomes = payoffs(rows, plans)
    value = 0.0
    if rows:
        total = max(sum(r["span"] for r in rows), 60)
        n = len(rows)
        density = min(1.35, n * 30 / total)
        damage = min(1.35, sum(min(r["damage"], 24) for r in rows) * 3.0 / total)
        value = (density - 1.0) * 31 + (damage - 0.9) * 26
        value += min(16.0, (sum(pace) / max(4, n) - 1.15) * 13.0)
        value += min(10.0, sum(r["gain"] for r in strengths) * 0.61)
        # A setup can be the same pause already counted as a gap.
        # Prioritize an extra repair attempt without charging twice.
        costs = [r["severity"] for r in issues if r["reason"] != "setup"]
        value -= min(32.0, 0.72 * sum(costs[:4]))
        if n < 5:
            value -= 2.0 * (5 - n)
    return dict(
        value=round(float(value), 3),
        outcomes=outcomes,
        ending=ending,
        opportunities=len(rows),
        passages=list(passages(rows, issues)),
        longest=max((r["run"] for r in rows), default=0),
        pauses=[
            [r["hit"], r["still"], r["elapsed"]] for r in rows if r["still"] > 6 or r["elapsed"] > 43
        ],
        features=np.round(x, 5).tolist(),
        issues=issues,
        strengths=strengths,
        counts=dict(counts),
    )


def inspect(e, rows, proof, *, scene=None, plans=()):
    saved = e.checkpoint()
    try:
        before = e.last.copy()
        t = e.advance(rows)
        if len(t) != len(rows):
            raise ValueError("Draft extends beyond terminal state")
        report = describe(
            trace(before, t), proof, scene=scene, plans=plans, game_over=not min(t.p.stocks[-1])
        )
        if partners.present(e):
            e.rollback(saved)
            # Reward at most one relay per port in a stock. Keep the rest
            # of the assessment identical, including the defense screen.
            for pair in partners.contacts(e, rows):
                longest = pair["longest"]
                if len(longest) >= 3:
                    gain = min(8, 2 * (len(longest) - 1))
                    report["value"] += gain
                    report["strengths"].append(
                        dict(
                            start=longest[0]["frame"],
                            hit=longest[1]["frame"],
                            through=longest[-1]["frame"],
                            gain=gain,
                        )
                    )
            report["strengths"].sort(key=lambda r: -r["gain"])
        return report
    finally:
        e.rollback(saved)


def target(scene, end, proof, tried):
    """Reconsider a different cause after a failed edit. Prefer a cut
    *after* an exceptional passage over one that discards it needlessly.
    """
    import resistance

    report = proof["review"]
    issues = list(report["issues"])
    check = resistance.revisit(proof)
    if check is not None:
        issues.append(dict(start=check, hit=check + 1, reason="defense", severity=46.0))
    if not issues:
        return
    candidates = []
    for issue in issues:
        branch = end
        while branch is not scene.start and branch.frame > issue["start"]:
            branch = branch.parent
        if (branch.frame, issue["reason"]) in tried:
            continue
        # Do not cut midway through a repeated-hit attack if a different
        # approach is needed. Move back before the move was selected.
        if issue["reason"] == "dropped" and branch is not scene.start:
            branch = branch.parent
        if (branch.frame, issue["reason"]) in tried:
            continue
        protected = sum(
            max(0, s["gain"] - 2.2) for s in report["strengths"] if s["through"] > branch.frame
        )
        cost = issue["severity"] - 0.62 * min(10, protected)
        if issue["reason"] == "escape" and scene.finale:
            cost += 8.0
        candidates.append((cost, issue, branch))
    if candidates:
        _, issue, branch = max(candidates, key=lambda r: r[0])
        return branch, dict(**issue, cut=branch.frame)


def preserve(old, new, goal):
    """Reject a rewound stock that loses the best play or creates a worse lull."""
    prior = old["review"]
    candidate = new["review"]
    before = prior["strengths"]
    after = candidate["strengths"]
    if any(s.get("paired") for s in before) and not any(s.get("paired") for s in after):
        return False

    # Compare a passage by its context, irrespective of the named move.
    def power(rows):
        return sum(x["gain"] for x in rows[:3])

    if power(before) - power(after) > 4.0 and candidate["value"] < prior["value"] + 9:
        return False
    count = lambda report, reason: sum(1 for i in report["issues"] if i["reason"] == reason)
    if count(candidate, "defense") > count(prior, "defense"):
        return False
    if not goal:
        return True
    cause = goal["reason"]
    if cause == "setup":
        local = goal.get("local", {})
        if not (
            local.get("same_hit")
            and local.get("earlier", 0) >= 3
            and local.get("continued", 0) >= goal["keep"] - goal["hit"]
        ):
            return False
    if cause == "finish" and not (candidate.get("ending") or {}).get("reasons"):
        return False

    def remaining(rep):
        return max(
            (i["severity"] for i in rep["issues"] if i["reason"] == cause and i["hit"] > goal["cut"]),
            default=0,
        )

    if cause in ("defense", "escape"):
        return not remaining(candidate)
    if cause in ("idle", "gap"):
        # Benefit from a later attack can reduce a severity score even
        # when the players stand still for exactly as long. Use the
        # underlying frames in the changed part of both stocks.
        index = 1 if cause == "idle" else 2

        def worst(report):
            return max((r[index] for r in report.get("pauses", []) if r[0] > goal["cut"]), default=0)

        if worst(prior) and worst(candidate) >= worst(prior):
            return False
    if (
        candidate["opportunities"] * 3 < prior["opportunities"] * 2
        and candidate["longest"] + 1 < prior["longest"]
    ):
        return False
    return remaining(candidate) < remaining(prior) or not remaining(candidate)


def record_edit(original, replacement, *, goal, attempt, old_score, new_score, branch):
    """Record a selected rewrite even if it came from a sibling, with no named flaw."""
    import hashlib

    before, after = original.tape(), replacement.tape()
    length = min(len(before), len(after))
    different = np.flatnonzero((before[:length] != after[:length]).any(1))
    shared = int(different[0]) if len(different) else length
    common = shared - 123
    if goal is None:
        # The archive can offer a sibling whose own prefix diverges
        # earlier than its end frame. Promise only the real common rows.
        goal = dict(reason="variation", cut=min(common, branch.frame))
    if common < goal["cut"]:
        raise ValueError("Revision changed inputs before its declared cut")
    return dict(
        **goal,
        attempt=attempt,
        original=float(old_score),
        replacement=float(new_score),
        same_through=common,
        old_inputs=hashlib.sha256(before).hexdigest(),
        new_inputs=hashlib.sha256(after).hexdigest(),
    )
