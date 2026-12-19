"""Small timing counterfactuals with all other controller inputs locked."""

from dataclasses import dataclass, asdict
import numpy as np
from arena import blank
import events as ev
from finishes import test
from paths import add
from rank import Aim, approach


@dataclass(frozen=True)
class Change:
    side: int
    at: int
    offset: int
    parts: str


def pulses(tape, start, side=None, lo=0, hi=None):
    """Shift a discrete attack, jump, shield or C-stick tap by exactly one frame.
    Never splice states or move the other player's controller."""
    if hi is None:
        hi = len(tape)
    for j in range(2) if side is None else [side]:
        p = tape[:, j]
        for fields, kind in (
            (("buttons",), "button"),
            (("c_x", "c_y"), "c-stick"),
            (("buttons", "main_x", "main_y"), "directional"),
        ):
            used = np.logical_or.reduce(
                [p[f] != 0 for f in fields[: 1 if kind != "c-stick" else 2]]
            )
            if kind == "directional":
                used &= (p["main_x"] != 0) | (p["main_y"] != 0)
            for i in np.flatnonzero(used):
                if i < lo or i >= hi or i == 0 or i + 1 >= len(tape):
                    continue
                if used[i - 1] or used[i + 1]:
                    continue
                if kind != "c-stick" and not (
                    int(p["buttons"][i]) & (256 | 512 | 16 | 1024 | 2048)
                ):
                    continue
                for sign in [-1, 1]:
                    k = i + sign
                    if p["l"][k] or p["r"][k] or (kind == "directional" and p["buttons"][k]):
                        continue
                    q = tape.copy()
                    for f in fields:
                        q[f][[k, i], j] = p[f][[i, k]]
                    yield Change(j, int(start + i), sign, kind), q


def check_change(original, alternative, change):
    """Validate the claimed controller difference, including the neutral tail."""
    fields = {
        "button": ("buttons",),
        "directional": ("buttons", "main_x", "main_y"),
        "c-stick": ("c_x", "c_y"),
    }[change["parts"]]
    offset = change["offset"]
    i = change["at"] + 122
    j = change["side"]
    if j not in (0, 1) or abs(offset) != 1 or not 1 <= i < min(len(original), len(alternative)) - 1:
        raise ValueError("Invalid timing change")
    compare = blank(2, max(len(original), len(alternative)))
    compare[0, : len(original)] = original
    # Reuse the untouched original inputs after an earlier alternate KO.
    # When it ends later the simulator tests only neutral pads past the original.
    compare[1] = compare[0]
    compare[1, : len(alternative)] = alternative
    if np.array_equal(compare[0], compare[1]):
        raise ValueError("No controller change")
    for f in fields:
        pair = compare[f][0, :, j]
        pair[[i, i + offset]] = pair[[i + offset, i]]
    if not np.array_equal(compare[0], compare[1]):
        raise ValueError("Other controller changes outside the claimed tap")
    if len(alternative) - 123 != change["stock_loss"]:
        raise ValueError("Alternate endpoint does not match its stock loss")


def flips(e, end, span=78, extension=75):
    """Verify both outcomes with identical pads except for one input pulse.
    Neutral pads extend the tape for both forks past the displayed Game frame."""
    if min(end.end.p["stocks"]) or end.beat.kind != "KO":
        return []
    killer = int(np.argmax(end.end.p["stocks"]))
    collision = end.parent
    if collision is None:
        return []
    first = collision
    while first.parent and collision.frame - first.frame < span:
        first = first.parent
    if first.parent is None:
        return []
    first.restore(e, False)
    base = end.tape(first)
    hit = collision.frame - first.frame
    data = list(pulses(base, first.frame + 1, lo=max(0, hit - span), hi=hit))
    if not data:
        return []
    trials = blank(len(data), len(base) + extension)
    trials[:, : len(base)] = np.stack([row for change, row in data])
    o, c = e.run(trials)
    states = o.p.stocks
    # The game is decided on the first loss. The survivor can still cross a
    # blast line during the subsequent Game animation.
    first_loss = (states == 0).any(2).argmax(1)
    result_stocks = states[np.arange(len(data)), first_loss]
    alternate = (result_stocks[:, killer] == 0) & (result_stocks[:, 1 - killer] > 0)
    result = []
    for i in np.flatnonzero(alternate):
        at = int(np.flatnonzero(states[i, :, killer] == 0)[0])
        t = first.frame + at + 1
        victim = o.p[i, max(0, at - 1), killer]
        missed = np.isin(o.p.action_id[i, :at], [47, 183, 191, 247, 248]).any()
        if missed or victim.hitstun <= 0:
            continue
        if ev.measure(e.last, o[i, : at + 1]).miss.any():
            continue
        # The alternate must have a real hit, not a later self-destruct.
        dealt = np.diff(o.p.percent[i, : at + 1, killer])
        if not (dealt > 1.05).any():
            continue
        change, _ = data[i]
        launch = first.frame + 2 + int(np.flatnonzero(dealt > 1.05)[-1])
        if launch < change.at - 1:
            continue
        payload = np.concatenate((first.tape(), trials[i, : at + 1]))
        result.append(
            (
                dict(
                    **asdict(change),
                    stock_loss=t,
                    winner=1 - killer,
                    stun=int(victim.hitstun),
                    last_launch=launch,
                ),
                payload,
            )
        )
    result.sort(key=lambda r: (r[0]["stun"] <= 0, -r[0]["at"], r[0]["stock_loss"]))
    return result


def opposite(e, end, alternative, count=192):
    """Evaluate the opposite winner as a candidate in its own right.

    An input that saves a fighter in one fork can be a poor defense in
    the other. Rebuild the last collision from its shared parent so both
    outcomes can go through the same independent defense tests.
    """
    change, tape = alternative
    anchor = end.parent.parent
    if anchor is None or change["at"] + min(0, change["offset"]) <= anchor.frame:
        return
    rows = tape[anchor.frame + 123 :]
    t = change["last_launch"] - anchor.frame
    if not 0 < t < len(rows) - 1:
        return
    victim = 1 - change["winner"]
    anchor.restore(e)
    tr, c = e.run(rows[None, :t], stop=1)
    if int(c[0]) != t:
        return
    z = ev.measure(e.last, tr, c)
    clean, value, _ = approach(anchor, Aim(task="finish"), tr.p[:, -1], c, z)
    if not clean[0] or z.dmg[0, victim] <= 0:
        return
    hit = add(anchor, rows[:t], tr[0], z[0], grade=value[0])
    hit.restore(e)
    out, n = e.run(rows[None, t:], stop=1)
    if int(n[0]) != len(rows) - t:
        return
    result = ev.measure(e.last, out, n)[0]
    if (
        result.miss.any()
        or result.dmg.any()
        or result.clumsy.max() >= 10
        or not result.death_at[victim]
        or result.death_at[1 - victim]
        or out.p.action_id[0, -1, victim] > 3
        or not out.p.hitstun[0, -2, victim]
    ):
        return
    other = add(hit, rows[t:], out[0], result, kind="KO")
    # If this fork finishes sooner the original tail will be replaced by
    # neutral inputs. Only count the timing change if it still works.
    reverse = flips(e, other)
    if not reverse:
        return
    hit.restore(e)
    rng = np.random.default_rng([e.match.seed, hit.frame, change["at"], victim])
    _, obs, _, stats = test(e, rng, count, horizon=114)
    risk = (stats.death_at[:, victim] > 0) | (obs.p.action_id[:, -1, victim] <= 10)
    return other, victim, float(np.mean(risk)), reverse[0][0]


def pressure_points(e, node, d, o, c, z, limit=12):
    """Find two different threats from the *same* approach.

    Test one-frame changes before the first collision. A promising pair
    threatens opposite players, has enough launch speed to end a stock, and
    keeps the activity leading up to the attack. No late defensive changes
    are made to either prefix.
    """
    clean = (z.miss.sum(1) == 0) & (z.death_at.sum(1) == 0) & (z.clumsy.max(1) < 13) & (c < 90)
    p = o.p[:, -1]
    attacked = z.dmg > 5
    speed = np.hypot(p.speed_x_attack, p.speed_y_attack)
    strong = (speed > 3.5) & attacked
    clash = strong.any(1) & clean & ((z["flags"] & ev.ATTACK) > 0).all(1)
    ids = np.flatnonzero(clash)
    if not len(ids):
        return []
    approaches = []
    used = set()
    for i in ids[np.argsort(-(speed[ids].sum(1) + 0.6 * attacked[ids].sum(1) - 0.03 * c[ids]))]:
        t = int(c[i])
        key = (tuple(z.move[i]), tuple(o.p.action_id[i, t - 2]), t // 3)
        if key in used:
            continue
        used.add(key)
        base = d[i, : t + 2].copy()
        for change, alt in pulses(base, node.frame + 1, lo=max(0, t - 28), hi=t):
            approaches.append((i, change, alt))
        if len(used) >= limit:
            break
    if not approaches:
        return []
    trials = blank(len(approaches), max(len(k) for _, _, k in approaches))
    for i, (_, _, alt) in enumerate(approaches):
        trials[i, : len(alt)] = alt
    tr, n = e.run(trials, stop=1)
    stat = ev.measure(e.last, tr, n)
    f = tr.p[:, -1]
    energy = np.hypot(f.speed_x_attack, f.speed_y_attack)
    pairs = []
    for u, (i, change, alt) in enumerate(approaches):
        if stat.miss[u].any() or abs(int(c[i]) - int(n[u])) > 2:
            continue
        for j in (0, 1):
            if not strong[i, j] or stat.dmg[u, 1 - j] < 5 or energy[u, 1 - j] < 3.45:
                continue
            if stat.dmg[u, j] > 0 and attacked[i, 1 - j]:
                continue
            force = float(min(speed[i, j], energy[u, 1 - j]))
            # Prefer a collision over two separate approaches. Shorter is better.
            score = (
                force
                - 0.018 * int(c[i])
                + 0.3 * attacked[i, 1 - j]
                + 0.4 * (change.parts == "c-stick")
            )
            pairs.append((score, i, j, change, alt))
    return sorted(pairs, key=lambda row: -row[0])


def decide(e, rng, node, d, o, c, z, values, count=160, limit=4):
    """Search the shared suffix of two distinct last-stock results.

    Only one sampled pair of responses is used. It is applied identically
    after the attack in both branches. Reject pairs that require either
    player to miss a tech or rely on a later unrelated fall.
    """
    candidates = pressure_points(e, node, d, o, c, z)
    solutions = []
    cache = {}
    for _, i, dead, change, alt in candidates:
        if len(cache) >= limit and i not in cache:
            continue
        h = int(c[i])
        if i not in cache:
            line = add(node, d[i, :h], o[i, :h], z[i], grade=float(values[i]))
            line.restore(e)
            suffix, tr, _, report = test(e, rng, count, horizon=114, stop=False)
            cache[i] = (line, suffix, tr, report)
        line, suffix, tr, report = cache[i]
        winner = 1 - dead
        first = report.death_at[:, dead]
        other = report.death_at[:, winner]
        valid = (first > 0) & ((other == 0) | (first < other))
        indices = np.flatnonzero(valid)
        if not len(indices):
            continue
        times = first[indices]
        # The losing fighter is still in hitstun at the last visible frame.
        valid = tr.p.hitstun[indices, np.maximum(0, times - 2), dead] > 0
        indices = indices[valid][:96]
        if not len(indices):
            continue
        node.restore(e)
        forks = blank(len(indices), h + suffix.shape[1])
        forks[:, :h] = alt[:h]
        forks[:, h:] = suffix[indices]
        alt_result, steps = e.run(forks)
        report2 = ev.measure(e.last, alt_result, steps)
        t = report2.death_at[:, winner]
        y = report2.death_at[:, dead]
        accept = np.flatnonzero((t > 0) & ((y == 0) | (t < y)))
        if not len(accept):
            continue
        accept = accept[alt_result.p.hitstun[accept, np.maximum(0, t[accept] - 2), winner] > 0]
        if not len(accept):
            continue
        # Check both slices strictly through their respective first KOs.
        alt_stat = ev.measure(
            e.last, np.ascontiguousarray(alt_result[accept]), np.ascontiguousarray(t[accept])
        )
        node.restore(e)
        line.restore(e)
        keys = indices[accept]
        counts = np.ascontiguousarray(first[keys])
        base_stat = ev.measure(e.last, np.ascontiguousarray(tr[keys]), counts)
        ok = (~base_stat.miss.any(1)) & (~alt_stat.miss.any(1)) & (base_stat.dmg.sum(1) == 0)
        if not ok.any():
            continue
        pace = tr.p.hitstun[keys, counts - 2, dead].astype(float)
        pace += alt_result.p.hitstun[accept, t[accept] - 2, winner]
        pace -= base_stat.idle.sum(1) * 1.7 + base_stat.whiff.sum(1) * 3.1
        pace[~ok] = -np.inf
        k = int(pace.argmax())
        cut = int(counts[k])
        terminal = add(line, suffix[keys[k], :cut], tr[keys[k], :cut], base_stat[k], kind="KO")
        # The release tape ends at the first KO. Require the same result when
        # neutral pads replace all later inputs in the longer counterfactual.
        choices = flips(e, terminal)
        if not choices or choices[0][0]["stun"] <= 0:
            continue
        chance = float(np.mean(tr.p.action_id[:, -1, dead] <= 10))
        solutions.append((terminal, dead, chance))
        if len(solutions) >= 2:
            break
    node.restore(e)
    return solutions
