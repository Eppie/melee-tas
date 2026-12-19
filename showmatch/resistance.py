"""Test whether the follow-up was earned from a legal input prefix.

Hold the attack fixed and remove just the victim's SDI inputs. Preserve
buttons and the release frame for DI. Cross that pair with several earlier
approaches. This is a small set of counterfactuals, not a guarantee that
one side could force or avoid the hit.
"""

from pathlib import Path
import argparse
import json
import numpy as np

from arena import Engine, Match, portable
from duels import Budget
from geometry import layout
import judging
import meteor


def exchanges(t):
    """Find two separate attacks by the same fighter. Ignore environmental
    damage, throw ticks, simultaneous counters and stock transitions.
    """
    p = t.p
    contact = t.h.kind != 0
    ix = np.flatnonzero(contact.any(1))
    for a, b in zip(ix, ix[1:]):
        if not 12 <= b - a <= 74 or contact[a].sum() != 1 or contact[b].sum() != 1:
            continue
        k = int(contact[a].argmax())
        j = 1 - k
        if not (
            contact[b, k]
            and t.h.kind[b, k] == 1
            and t.h.source[b, k] == j
            and t.h.kind[a, k] in (1, 2)
            and t.h.source[a, k] == j
        ):
            continue
        if (p.stocks[b] != p.stocks[a]).any() or p.hitlag[a, k] < 2:
            continue
        end = a + int(p.hitlag[a, k]) - 1
        if end >= b or p.hitlag[end, k] != 1:
            continue
        move = int(t.h.action[b, k])
        if not (44 <= move <= 74 or move >= 341):
            continue
        damage = float(p.percent[b, k] - p.percent[b - 1, k])
        if damage < 9:
            continue
        start = int(b)
        while start > a + 1 and p.action_id[start - 1, j] == p.action_id[b, j]:
            start -= 1
        if start <= a + 1:
            continue
        travel = float(abs(p.pos_x[b, j] - p.pos_x[a, j]))
        dx = float(p.pos_x[end, k] - p.pos_x[a, k])
        distance = float(p.pos_x[a, j] - p.pos_x[a, k])
        # Overlapping hurtboxes give no clear direction toward either
        # fighter. Moving apart is often the fastest way out.
        sign = float(np.sign(distance)) if abs(distance) > 2.5 else 0.0
        toward = sign * dx
        if abs(dx) < 3 and travel < 7:
            continue
        # If the next contact is another hit, do not call this one a finisher.
        future = np.flatnonzero(contact[b + 1 :].any(1))
        limit = b + 1 + int(future[0]) if len(future) else len(t)
        ko = bool(p.stocks[limit - 1, k] < p.stocks[b, k])
        yield (
            int(a),
            int(b),
            start,
            k,
            end,
            dict(
                first=int(t.frame[a]),
                hit=int(t.frame[b]),
                attacker=j,
                move=move,
                startup=int(t.frame[start]),
                sdi_end=int(t.frame[end]),
                toward=round(toward, 2),
                travel=round(travel, 2),
                damage=round(damage, 2),
                ko=ko,
            ),
        )


def approaches(rows, k, end, stop, sign):
    """Settle the approach *before* the original attack command.
    Hold subsequent inputs fixed, including the analog release on defense.
    """
    j = 1 - k
    source = rows.copy().view(np.recarray)
    no_sdi = source.copy()
    for field in ("main_x", "main_y", "c_x", "c_y"):
        no_sdi[field][:end, k] = 0
    options = {}

    def add(name, raw):
        if not np.array_equal(raw[:, j], source[:, j]):
            pair = np.stack([raw, no_sdi])
            pair[1, :, j] = raw[:, j]
            options[name] = pair

    options["actual"] = np.stack([source, no_sdi])
    if stop <= 0:
        return options
    still = source.copy()
    still.main_x[:stop, j] = 0
    add("stop", still)
    if sign:
        for delay in sorted({0, stop // 2, max(0, stop - 4)}):
            attack = source.copy()
            attack.main_x[delay:stop, j] = int(sign) * 80
            # Only touch the attacker's modified samples. Re-clamping
            # an unrelated diagonal would invalidate the paired test.
            portable(attack[delay:stop, j])
            add(f"chase+{delay}", attack)
    return options


def impact(t, n, k, move, frame):
    """Compare the same move near its scheduled contact. Also count ANY
    substitute hit, preemption or collision with the blast zone.
    """
    j = 1 - k
    n = min(n, len(t))
    p = t.p[:n]
    h = t.h[:n]
    v = h.kind[:, k] != 0
    exact = v & (h.kind[:, k] == 1) & (h.source[:, k] == j) & (h.action[:, k] == move)
    where = np.flatnonzero(exact & (np.abs(t.frame[:n] - frame) <= 6))
    damage = 0.0
    if len(where):
        damage = max(float(p.percent[i, k] - p.percent[i - 1, k]) for i in where)
    return dict(
        hit=int(t.frame[where[0]]) if len(where) else None,
        damage=round(damage, 2),
        struck=bool(v.any()),
        counter=bool((h.kind[:, j] != 0).any()),
        lost=bool(p.stocks[-1, k] < p.stocks[0, k]),
    )


def test(e, rows, t, exchange, work):
    a, b, start, k, end, info = exchange
    j = 1 - k
    first = a + 1
    stop = min(len(t), b + 32)
    length = stop - first
    sign = np.sign(t.p.pos_x[a, k] - t.p.pos_x[a, j])
    # Mask the earlier pulses only. The director keeps the final launch
    # angle and ASDI controls untouched even when suppressing SDI.
    pulses = end - a - int(e.launch_di)
    if e.launch_di:
        info = dict(info, launch_input=int(t.frame[end]))
    turns = approaches(rows[first:stop], k, pulses, start - first - 1, sign)
    count = work.fit(len(turns) * 2, length) // 2
    if not count:
        return None
    names = list(turns)[:count]
    trials = np.concatenate([turns[name] for name in names])
    traces, counts = e.run(trials)
    pairs = {}
    for i, name in enumerate(names):
        pairs[name] = [
            impact(traces[r], counts[r], k, info["move"], info["hit"]) for r in (2 * i, 2 * i + 1)
        ]
    actual, plain = pairs["actual"]
    if actual["hit"] is None:
        raise RuntimeError(f"Counterfactual control lost original move at {info['hit']}")
    moved = info["travel"] >= 6
    threshold = 0.83 * info["damage"]
    stationary = pairs.get("stop")
    reach = bool(
        moved and stationary and stationary[0]["damage"] < threshold and plain["damage"] >= threshold
    )
    # This only counts as a defensive read if the same slide beats a
    # specific alternate attack that connects against no SDI.
    answers = [
        name
        for name, (chosen, other) in pairs.items()
        if name.startswith("chase")
        and other["damage"] >= threshold
        and not chosen["struck"]
        and not chosen["lost"]
    ]
    leg = t.p[first:b, k]
    tech = bool(np.isin(leg.action_id, [199, 200, 201, 202, 203, 204, 252, 253]).any())
    offstage = bool(abs(t.p.pos_x[a, k]) > layout(t[a]).edge - 4 or t.p.pos_y[a, k] < -3)
    # Sliding toward safety, a wall tech, a losing alternate defense,
    # and escaping from a grab are not evidence of cooperation.
    # Do not punish using SDI to contest the next attack. Clanks and
    # shields have no body impact, so the contact list skips them.
    contested = bool(
        np.isin(leg.action_id, [178, 179, 181, 182, 237, 238]).any()
        or np.any(leg.hitlag[end - a :] > 0)
    )
    rescue = tech or contested or offstage or plain["lost"] or plain["struck"]
    assist = bool(info["toward"] >= 5.5 and not moved and not rescue and not answers)
    return dict(
        **info,
        answers=answers,
        tech=tech,
        offstage=offstage,
        assisted=assist,
        reach=reach,
        contested=contested,
        through=int(t.frame[stop - 1]),
        pairs=pairs,
    )


def check(e, rows, cap=24000, *, check_meteors=True):
    """Return the engine to exactly its initial snapshot on every path."""
    saved = e.checkpoint()
    work = Budget(e, cap)
    try:
        rows = rows.view(np.recarray)
        t = e.advance(rows)
        if len(t) != len(rows):
            raise ValueError("Input continued beyond terminal frame")
        e.rollback(saved)
        saves = meteor.escapes(e, rows, t, work) if check_meteors else []
        checks = []
        # Reserve the end of a very long stock, then advance the
        # recorded tape just once. Candidate rollouts leave e unchanged.
        candidates = list(exchanges(t))
        cursor = 0
        for ex in candidates[-max(1, cap // 1100) :]:
            a = ex[0]
            e.advance(rows[cursor : a + 1])
            cursor = a + 1
            result = test(e, rows, t, ex, work)
            if result is not None:
                checks.append(result)
        e.rollback(saved)
        signal = judging.outline(e, t, None).get("telegraph")
        if signal:
            # Focus the sweep on the actual windup, without paying to
            # replay several stocks per defense.
            offset = signal["start"] - int(e.now.frame) - 1
            if offset > 0:
                e.advance(rows[:offset])
            signal["alternative"] = judging.probe_runoff(e, rows[max(offset, 0) :], signal, work)
        return dict(
            checks=checks, runoff=signal, meteor_saves=saves,
            frames=work.used, skipped=len(candidates) - len(checks)
        )
    finally:
        e.rollback(saved)


def adjust(result):
    """Use the paired test once per stock. No reward for repeating a trick."""
    bad = sum(29.0 if x["ko"] else 12.0 for x in result["checks"] if x["assisted"])
    good = max((8.0 if x["ko"] else 4.0 for x in result["checks"] if x["reach"]), default=0.0)
    if (result["runoff"] or {}).get("alternative"):
        bad += 32.0
    return good - min(58.0, bad)


def revisit(proof):
    """Choose the point just before the suspicious defense or commitment."""
    result = proof.get("resistance")
    if not result:
        return None
    if result.get("meteor_saves"):
        return result["meteor_saves"][0]["hit"]
    runoff = result.get("runoff")
    if runoff and runoff.get("alternative"):
        return runoff["start"] - 1
    issues = [x for x in result["checks"] if x["assisted"]]
    if not issues:
        return None
    return max(issues, key=lambda x: (x["ko"], x["damage"], x["toward"]))["first"]


def review(match, pads):
    with Engine(match, 2) as e:
        return check(e, pads, cap=500000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument("--anonymous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    games = {}
    if a.anonymous:
        import review as viewer

        anonymous, _ = viewer.queue(a.anonymous)
        for name, (digest, _) in anonymous.items():
            games[name] = viewer.inputs(a.anonymous, digest)
    for root in a.folders:
        info = json.loads((root / "config.json").read_text())
        games[root.name] = Match(**info["match"]), np.load(root / "inputs.npy", allow_pickle=False)
    out = {}
    for name, (match, tape) in games.items():
        proof = out[name] = review(match, tape)
        checks = proof["checks"]
        assisted = [x["hit"] for x in checks if x["assisted"]]
        reach = [x["hit"] for x in checks if x["reach"]]
        print(
            name,
            len(checks),
            proof["frames"],
            "assisted",
            assisted,
            "missed meteor saves",
            [x["at"] for x in proof["meteor_saves"]],
            "reached",
            reach,
            "runoff",
            proof["runoff"],
        )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
