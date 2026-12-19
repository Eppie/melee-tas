"""Complete promising plans that were crowded out before a finished stock.

Spend a small part of the offline budget resurrecting a discarded line.
There is no scoring credit for being resurrected. The continuation faces
the normal stock selection, resistance probes and editorial tests.
"""

from copy import copy
from dataclasses import replace
import hashlib

import numpy as np
from archive import Archive


def priority(proof):
    replies = [x for x in proof["replies"] if not x["tick"]]
    if len(replies) < 2:
        return
    # A commitment with a tested alternative gets a chance to play out.
    # Other plans must earn it with a moving conversion, a counter that
    # punishes an actual threat, or a successful return against pressure.
    paired = (
        proof.get("pursuit")
        or proof.get("shield_choice")
        or proof.get("alternative")
        or proof.get("pose")
        or proof.get("hitboxes")
    )
    consequence = (
        proof.get("control")
        or proof.get("shield_shift")
        or proof.get("answered")
        or proof.get("delayed")
        or proof.get("offstage")
        or proof.get("drift")
        or proof.get("carry")
    )
    first = proof.get("contact", proof["from_frame"])
    age = first - proof["from_frame"]
    if proof.get("catch"):
        age = proof["catch"] - proof["from_frame"]
    delay = max(0, age - 42)
    links = returns = precise = drive = 0
    for r in replies:
        dt = r["frame"] - first
        first = r["frame"]
        delay += max(0, dt - 42)
        acted = r["travel"] > 10 or r["movement"]
        if r["true"] and acted and not r["trade"]:
            links += 1
        if r["escape"] and dt <= 56:
            returns += 1
        if r["movement"] and dt <= 42:
            precise += 1
        if r["chase"] and r["travel"] >= 12:
            drive += 1
    if not paired and not consequence and not (returns or links >= 2 or precise + drive >= 3):
        return
    value = (
        7.0 * bool(paired)
        + 2.5 * bool(consequence)
        + 2.8 * min(3, links)
        + 2.7 * min(2, returns)
        + 2.2 * min(2, precise)
        + 1.6 * min(2, drive)
        - 0.20 * delay
    )
    if value > 5.0:
        return round(value, 3)


def branchpoint(node, start, frame):
    while node is not start and node.frame > frame:
        node = node.parent
    return node if node.frame == frame and node.frame >= start.frame else None


def candidates(planner, scene, options, limit):
    if limit <= 0:
        return
    full = set()
    for _, node, *_ in options:
        while node and node is not scene.start:
            full.add(node)
            node = node.parent
    ordered = []
    for node, proof in planner.proofs.items():
        if node in full or "replies" not in proof or "origin" not in proof or "from_frame" not in proof:
            continue
        if node.frame != proof["through"] or node.beat.kind not in ("hit", "trade"):
            continue
        root = branchpoint(node, scene.start, proof["from_frame"])
        if not root:
            continue
        value = priority(proof)
        if value:
            # Only the priority of allocating more search time depends on
            # whether this game has already shown the same situation.
            used = planner.used[proof.get("solver", proof["origin"])]
            ordered.append((value / (1 + used * 0.38), node, proof, root))
    seen = set()
    for value, node, proof, root in sorted(ordered, key=lambda x: -x[0]):
        if root in seen:
            continue
        yield node, proof, round(value, 3)
        seen.add(root)
        if len(seen) >= limit:
            break


def redraft(options, best):
    """Find a conversion whose ending cost it the stock comparison."""

    def passages(row):
        return row[2].get("review", {}).get("passages", [])

    baseline = max((p["count"] for p in passages(best)), default=0)
    choices = []
    for item in options:
        if item is best:
            continue
        _, end, proof, scene = item
        for p in passages(item):
            if p["count"] <= baseline or p["remaining"] < 2:
                continue
            # The original ending has to have a problem we can still solve.
            issues = proof["review"]["issues"]
            later = [q["severity"] for q in issues if q["start"] >= p["through"]]
            if not later:
                continue
            branch = branchpoint(end, scene.start, p["through"])
            if branch is None or branch.beat.kind != "hit":
                continue
            merit = min(p["count"], 8) + 0.5 * min(p["moving"], 4) + min(3, max(later) / 5)
            detail = dict(
                origin="redraft",
                from_frame=p["start"],
                passage=p,
                original=end.frame,
                original_hash=hashlib.sha256(end.tape()).hexdigest(),
            )
            choices.append((branch, detail, round(merit, 3), scene))
    return max(choices, key=lambda item: item[2], default=None)


def rescue(e, options):
    """Let the opponent respond to a demonstrated save.

    Keep the setup that produced the meteor, including both players'
    inputs during hitlag. Stop at the first observed cancel so the
    attacker can react to it instead of pursuing a doomed trajectory.
    """
    import paths

    for _, end, proof, scene in sorted(options, key=lambda row: -row[0]):
        for saved in (proof.get("resistance") or {}).get("meteor_saves", []):
            contact = branchpoint(end, scene.start, saved["hit"])
            if not contact:
                continue
            # One input belongs to the victim. All later inputs for both
            # controllers, including the recovery route, are up for search.
            pads = end.tape(contact)[: saved["at"] - contact.frame].copy()
            for field, value in saved["press"].items():
                pads[field][-1, saved["player"]] = value
            branch = paths.attach(e, contact, pads)
            if branch.frame != saved["at"] or branch.end.p["action_id"][saved["player"]] != saved["action"]:
                raise RuntimeError("Could not reproduce the tested meteor cancel")
            note = dict(
                origin="meteor", from_frame=contact.frame, save=saved,
                original=end.frame, original_hash=hashlib.sha256(end.tape()).hexdigest(),
            )
            return branch, note, 0.0, scene


def attempts(planner, scene, options, limit, *, engine=None):
    from matches import priority_double, quality

    for node, proof, score in candidates(planner, scene, options, limit):
        yield node, proof, score, scene
    if engine is not None:
        escape = rescue(engine, options)
        if escape:
            yield escape
    # The ordinary retry can itself contain the best passage. Compare
    # all completed drafts, including retries, before any local edit.
    if not limit or "redraft" in planner.omit:
        return
    best = max(options, key=quality)
    if not priority_double(best[1], best[2]):
        extra = redraft(options, best)
        if extra:
            yield extra


def develop(d, scene, book, options, limit):
    planner = d.planner
    if d.e.scheduler:
        raise ValueError("Cannot retry unpublished branches after playback starts")
    trials = attempts(planner, scene, options, limit, engine=d.e)
    for i, (branch, proof, priority_, source) in enumerate(trials, 1):
        pad = branch.tape()
        # The archived controllers must reproduce every earlier decision.
        # Trying again means searching the continuation, never changing the
        # state at the end of the proposal.
        start = d.e.steps
        branch.verify(d.e.restart(pad))
        branch.snap = d.e.checkpoint()
        label = "redraft" if proof["origin"] == "redraft" else f"retry-{i}"
        d.log("Trying", proof["origin"], "from", proof["from_frame"], "through", branch.frame)
        note = dict(
            solver="retry",
            stock=scene.index + 1,
            draft=label,
            origin=proof["origin"],
            root=proof["from_frame"],
            through=branch.frame,
            priority=priority_,
            prefix=hashlib.sha256(pad).hexdigest(),
        )
        # Search from both players' actual states. After a reversal, let
        # the new leader close out the stock even if it changes the loser.
        if label == "redraft":
            note.update(
                passage=proof["passage"],
                original=proof["original"],
                original_hash=proof["original_hash"],
            )
            # Last, optional attempt. Keep the ordinary edit's proposal
            # stream and branch archive untouched if this ending loses.
            d = copy(d)
            d.rng = np.random.Generator(d.rng.bit_generator.jumped(43))
            book = Archive(d.e.match)
        target = 1 - branch.beat.actor if branch.beat.actor in (0, 1) else source.victim
        if proof["origin"] == "meteor":
            note.update(save=proof["save"], original=proof["original"], original_hash=proof["original_hash"])
        focus = replace(source, victim=target)
        ends = d.book(focus, book, branch)
        # A few auxiliary searches can branch earlier to test another KO.
        # Keep their result in the archive, but charge this trial only for
        # continuations that kept this branch intact.
        keep = [r for r in ends if branchpoint(r[1], focus.start, branch.frame) is branch]
        result = d.choose(focus, keep, book) if keep else None
        if result and branchpoint(result[1], focus.start, branch.frame) is branch:
            scored = d.draft(focus, result, label)
            options.append((*scored, focus))
            note.update(end=scored[1].frame, grade=round(float(scored[0]), 4))
        note.update(frames=d.e.steps - start, candidates=len(keep))
        planner.ledger.append(note)
