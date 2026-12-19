"""Judge a whole stock and identify where to spend another search pass.

Local scores shape branching. This second pass compares completed outcomes on
different clocks, without counting each extra action as progress.
"""

from collections import Counter
from dataclasses import dataclass
import events as ev
from paths import same_attack
import payoff


@dataclass(frozen=True)
class Review:
    value: float
    density: float
    longest: int
    walls: int
    max_gap: int
    worst: int
    lull: int
    finish: tuple
    special: tuple


def route(start, finish):
    nodes = []
    while finish is not start:
        if finish is None:
            raise ValueError("Expected a shared prefix")
        nodes.append(finish)
        finish = finish.parent
    return list(reversed(nodes))


def previous_finishes(parent):
    result = []
    b = parent.history
    for i, row in enumerate(b):
        if row.kind in ("KO", "double") and i > 0:
            result.append(b[i - 1].moves)
    return result


def review(scene, end):
    start = scene.start
    contacts = scene.hits(end)
    last = end.parent.beat
    seen = []
    chain = longest = wall = 0
    losses = []
    gaps = []
    specials = Counter()
    damage = 0.0
    converted = 0.0
    links = 0
    current = -1
    for i, b in enumerate(contacts):
        previous = contacts[i - 1] if i else start.beat
        if b.kind in ("respawn", "KO", "double", "move", "T-drop"):
            continue
        damage += sum(b.damage)
        active = b.flags[0] | b.flags[1]
        a = b.actor
        # Setup and payoff evaluated jointly. A slow exchange can be the
        # strongest part of a line if it forces an immediate reversal.
        duration = b.duration
        gaps.append(duration)
        iswall = bool(active & (ev.WALL | ev.CEIL))
        wall += int(iswall)
        change = a not in (-1, 2) and current not in (-1, 2, a)
        if a in (0, 1):
            if getattr(scene, "group_attacks", False) and same_attack(previous, b):
                # A later tick can reveal an escape window but is never
                # a fresh link, even if a different hitbox connected.
                if not b.flags[1 - a] & ev.TRUE:
                    chain = 1
            elif b.flags[1 - a] & ev.TRUE and current == a:
                chain += 1
                links += 1
                if (
                    previous.moves[a]
                    and previous.damage[1 - a] < 8
                    and previous.moves[a] != b.moves[a]
                ):
                    converted += 1.15
            else:
                chain = 1
            longest = max(longest, chain)
            current = a
        else:
            current = -1
            chain = 0
        for flag, tag in (
            (ev.WALL | ev.CEIL, "wall"),
            (ev.EC, "aerial"),
            (ev.SLIDE, "slide"),
            (ev.NIL, "nil"),
            (ev.PIVOT, "pivot"),
            (ev.PS, "parry"),
            (ev.MOON, "moon"),
            (ev.LEDGEDASH, "ledgedash"),
            (ev.CLANK, "clash"),
            (ev.METEOR, "meteor"),
        ):
            if active & flag:
                specials[tag] += 1
        if b.kind == "trade":
            specials["trade"] += 1
        if previous.kind in ("clash", "parry") and a >= 0 and duration < 42:
            converted += 2
        # Short, connected changes of initiative or direction are worth keeping.
        if change and duration < 38 and (iswall or active & (ev.SLIDE | ev.FLOOR | ev.EC)):
            converted += 1.5
        repeat = sum(
            1
            for k in range(2)
            if b.moves[k] and b.moves[k] == previous.moves[k] and b.boxes[k] == previous.boxes[k]
        )
        if getattr(scene, "group_attacks", False) and b.after_cancel:
            repeat = 0
        if a >= 0:
            seen.append((b.moves, b.boxes))
        excess = max(0, duration - 50)
        loss = 0.32 * excess + max(0, -b.grade) * 0.37 + 4 * repeat + 0.8 * max(0, b.lull - 12)
        if active & ev.FIRST and duration > 80:
            loss *= 0.22
        if b.kind == "trade" and specials["trade"] > 3:
            loss += 2
        losses.append((loss, i))
    total = max(1, end.frame - start.frame)
    density = 60 * damage / total
    variety = len(set(seen)) / max(1, len(seen))
    if getattr(scene, "judge_play", False):
        quality = payoff.results(contacts)
    else:
        quality = (end.score - start.score) / max(3, len(gaps))
    value = 1.3 * density + min(300, damage) * 0.073 + 4 * quality + 9 * variety
    value += 1.8 * max(0, longest - 2) + 0.48 * links + min(converted, 12) + 1.4 * len(specials)
    value -= 0.16 * sum(max(0, b - 52) for b in gaps)
    lull = max(
        (b.lull for b in contacts if b.kind in ("hit", "trade", "clash", "parry", "grab")),
        default=0,
    )
    value -= 0.5 * max(0, lull - 12)
    value -= 1.6 * max(0, specials["trade"] - 3) + 1.8 * max(
        0, wall - (8 if scene.theme == "tunnel" else 2)
    )
    if wall >= 2 and scene.theme == "tunnel":
        value += min(15, wall * 3)
    # Previous kills are remembered across stocks, including the move variant.
    previous = previous_finishes(start)
    if last.moves in previous:
        value -= 17
    else:
        # A single hit and a later trade can still be the very same kill.
        for i, b in enumerate(start.history):
            if i == 0 or b.kind not in ("KO", "double"):
                continue
            for j in range(2):
                if (
                    b.losses[1 - j]
                    and end.beat.losses[1 - j]
                    and last.moves[j]
                    and last.moves[j] == start.history[i - 1].moves[j]
                ):
                    value -= 13
    if scene.theme == "platform" and specials["slide"]:
        value += 2 * min(specials["slide"], 3)
    # A mirrored return to a previous trade is meaningful only on a payoff.
    if last.kind == "trade":
        prior = [b for b in start.history if b.kind == "trade"]
        if any(b.moves == last.moves and sum(b.x) * sum(last.x) < 0 for b in prior):
            value += 5
        if any(b.moves == last.moves[::-1] for b in prior):
            value += 6
    if scene.finale and specials["aerial"] >= 2 and any(b.kind == "break" for b in start.history):
        # The distinctive opening can return as a combo on the first
        # vulnerable frame. Only credit the callback once.
        if any(b.flags[0] & ev.FIRST for b in contacts):
            value += 7
            specials["reprise"] = 1
    if last.kind == "trade":
        value += 3
    if end.beat.kind == "double":
        if getattr(scene, "time_trades", False) and payoff.trade_delays(contacts):
            value -= 30  # Same theme adjustment as a regular KO.
        else:
            value += 200
    worst = max(losses, default=(0, 0))[1]
    return Review(
        float(value),
        float(density),
        longest,
        wall,
        max(gaps, default=0),
        worst,
        lull,
        last.moves,
        tuple(specials),
    )


def retain(reference, candidate, *, varied=False):
    if candidate.lull > max(24, reference.lull + 5):
        return False
    if not varied and reference.walls >= 4 and candidate.walls < 3:
        return False
    if reference.longest >= 6 and candidate.longest < reference.longest - 1:
        return False
    for protected in ("slide", "aerial", "moon"):
        if (
            protected in reference.special
            and protected not in candidate.special
            and candidate.value < reference.value + 8
        ):
            return False
    return True


def revise_from(scene, end, pass_number, archive, rng):
    """Choose a checkpoint just *before* a lull or a different promising sibling."""
    branches = route(scene.start, end)
    critique = review(scene, end)
    if pass_number % 3 == 1:
        # Alternatives survive even if they were never in the high-score beam.
        labels = (
            ("trade", "clash", "footwork", "combo")
            if scene.theme == "sync"
            else ("slide", "combo", "platform", "reversal", "recovery", "variety")
        )
        line = archive.pick(labels)
        if line and line.frame > scene.start.frame:
            return line
    at = critique.worst
    if scene.finale and pass_number % 2 == 0:
        at = max(0, len(branches) - 4)
    if scene.theme == "sync" and end.beat.kind != "double":
        useful = [
            i
            for i, k in enumerate(branches[:-1])
            if min(k.beat.percent) > 58 and min(k.beat.y) > -15
        ]
        if useful:
            at = useful[0] + 1
    nudge = int(rng.integers(0, 3)) if pass_number else 1
    index = max(0, at - 1 - nudge)
    return branches[index] if index > 0 else scene.start
