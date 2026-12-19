"""Review complete offline games and replay the weakest part from an earlier stock.

Only input prefixes cross a cut. Fork the book-keeping that affects selection,
let both controllers play out the rest of the match and compare two finished
games. All drafts keep their inputs and the time spent generating them counts.
"""

from dataclasses import dataclass
import copy
import hashlib
import json
import shutil
import numpy as np

import events
import recheck
from arena import blank, portable
from matches import robust


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def chapter(scene):
    """Use checks on the played inputs, without knowing the winner or the cast."""
    proof = scene["evidence"]
    review = proof["review"]
    finish = (review.get("ending") or {}).get("reasons", [])
    helped = sum(i["reason"] == "defense" for i in review["issues"])
    risk = int(not robust(proof))
    count = review["opportunities"]
    peak = review["longest"]
    saves = len(proof.get("comebacks", {}).get("counters", []))
    paired = sum(bool(r.get("paired")) for r in review["strengths"])
    alternate = bool(proof.get("timing_changes")) and not risk
    trade = bool(proof.get("simultaneous")) and not risk
    # Repeated ticks cannot increase the combo length. Extra attacks above
    # the cap and extra trials of the same idea have no marginal value.
    value = float(review["value"]) + float(review.get("learned", 0))
    value += 1.6 * min(max(0, peak - 3), 4) - 2.75 * max(0, 5 - count)
    value += 3 * bool(paired) + 3 * bool(saves) + 2 * bool(finish)
    value -= 5 * min(2, helped) + 10 * risk
    return dict(
        start=None,
        through=scene["frame"],
        value=round(value, 4),
        commands=count,
        longest=peak,
        saved=saves,
        paired=paired,
        helped=helped,
        loose=risk,
        trade=trade,
        alternate=alternate,
        ending=finish,
        reasons=[i["reason"] for i in review["issues"][:3]],
    )


def appraise(scenes):
    """Balance the whole game, the weakest two passages and the ending."""
    rows = [chapter(s) for s in scenes]
    if not rows:
        raise ValueError("Cannot compare empty games")
    for i, row in enumerate(rows):
        row["start"] = rows[i - 1]["through"] if i else -123
    values = sorted(r["value"] for r in rows)
    ending = rows[-1]
    weakest = sum(values[:2]) / min(2, len(values))
    mean = sum(values) / len(rows)
    overall = 0.50 * mean + 0.28 * weakest + 0.22 * ending["value"]
    overall += 3 * ending["alternate"] + 1.5 * bool(ending["ending"])
    return dict(
        stocks=rows,
        value=round(overall, 4),
        mean=round(mean, 4),
        low=round(weakest, 4),
        peak=max(r["longest"] for r in rows),
        finale=ending["alternate"],
        **{key: sum(r[key] for r in rows) for key in ("helped", "loose", "paired", "saved", "trade")},
    )


def target(report, tried):
    """Pick a problem accounting for the good play that a rewrite could lose."""
    options = []
    for i, r in enumerate(report["stocks"]):
        if r["start"] in tried:
            continue
        later = report["stocks"][i + 1 :]
        protected = sum(
            1.8
            + 4 * q["alternate"]
            + 2 * bool(q["paired"])
            + 2 * q["trade"]
            + 0.9 * max(0, q["longest"] - 5)
            + 0.13 * max(0.0, q["value"] - 10)
            for q in later
        )
        need = report["mean"] - r["value"] - protected
        need += 3 * r["loose"] + 3 * bool(r["helped"])
        if not later:
            need += 7 * (not r["ending"]) - 9 * r["alternate"]
        options.append((need, i))
    if options:
        return max(options)[1]


def objections(old, new, index):
    """Reject an improvement in average pace bought by a worse weak stock."""
    a, b = old["stocks"], new["stocks"]
    if a[:index] != b[:index] or len(b) <= index:
        raise ValueError("Wrong revision prefix")
    if old["finale"] and not new["finale"]:
        yield "lost_alternate_finish"
    for key in ("helped", "loose"):
        if new[key] > old[key]:
            yield "more_" + key
    for key in ("paired", "saved", "trade"):
        if old[key] and not new[key]:
            yield "lost_" + key
    if old["peak"] >= 6 and new["peak"] + 1 < old["peak"]:
        yield "lost_combo"
    if b[index]["value"] <= a[index]["value"]:
        yield "target"
    if new["low"] < old["low"]:
        yield "weakest"
    if new["value"] <= old["value"]:
        yield "overall"


@dataclass
class Edition:
    number: int
    director: object
    end: object
    sources: list
    points: list
    report: dict


def fork(d):
    """Freeze selection history only. Keep accounting over all attempts shared.

    A point is taken either before the opening or just after accepting a
    stock. The planner has no draft proofs or partially collected tree then.
    """
    if d.planner.proofs or d.tree and d.tree.ids:
        raise ValueError("Only fork at a stock boundary")
    other = copy.copy(d)
    other.receipts = d.receipts.copy()
    other.routes = d.routes.copy()
    other.examples = copy.copy(d.examples)
    other.examples.x = d.examples.x.copy()
    other.examples.y = d.examples.y.copy()
    p = other.planner = copy.copy(d.planner)
    p.variation = copy.deepcopy(d.planner.variation)
    p.used = d.planner.used.copy()
    p.picked = d.planner.picked.copy()
    p.continuations = d.planner.continuations.copy()
    p.proofs = {}
    p.plan_count = d.planner.plan_count.copy()
    p.cuts = set()
    p.goal = None
    if d.tree:
        other.tree = copy.copy(d.tree)
        other.tree.total = d.tree.total.copy()
        other.tree.clear()
    return other


def path(root, number):
    return root / "editions" / f"{number:02d}"


def play(d, root, number, parent=None, index=0):
    """Search a whole new suffix, including both players' respawns."""
    if d.e.scheduler:
        raise ValueError("Full-game revision requires an unpublished offline game")
    folder = path(root, number)
    folder.mkdir(parents=True)
    if parent:
        point, first = parent.points[index]
        d = fork(point)
        nodes = parent.points[:index]
        sources = parent.sources[:index]
        d.rng = np.random.default_rng([d.e.match.seed, 0xC07, number, index])
    else:
        first = None
        nodes, sources = [], []
    d.folder = folder
    if d.tree:
        d.tree.folder = folder / "branches"
        d.tree.folder.mkdir()
        d.tree.previous = d.e.steps
        if parent:
            d.tree.rng = np.random.default_rng([d.e.match.seed, 0x5E111, number, index])
    current = first
    if current:
        # Establish the exact boundary again on the main engine.
        current.verify(d.e.restart(current.tape()))
        current.snap = d.e.checkpoint()
    else:
        d.e.reset()
    for i in range(index, 2 * d.e.match.stocks - 1):
        nodes.append((fork(d), current))
        if current is None:
            current = d.opening()
        current = d.stock(current, i)
        sources.append(number)
        if not min(current.end.p["stocks"]):
            break
    else:
        raise RuntimeError("Incomplete revised game")
    tape = current.tape()
    if first:
        fixed = first.frame + 123
        if not np.array_equal(tape[:fixed], parent.end.tape()[:fixed]):
            raise RuntimeError("Changed a retained stock")
    if not np.array_equal(portable(tape.copy()), tape):
        raise RuntimeError("Ambiguous edited input")
    trace = d.e.restart(tape)
    current.verify(trace)
    if (
        len(trace) != len(tape)
        or np.count_nonzero(trace.p.stocks[-1]) != 1
        or events.trigger_audit(trace)["missing"]
        or not d.e.advance(blank(180)).done[-1]
    ):
        raise RuntimeError("Invalid complete game in revision")
    checks = recheck.audit(d.e, tape, d.planner.picked, d.receipts)
    np.save(folder / "inputs.npy", tape)
    write(
        folder / "review.json",
        dict(
            scenes=d.receipts,
            checked=checks,
            exchanges=d.planner.picked,
            sources=sources,
        ),
    )
    return Edition(number, d, current, sources, nodes, appraise(d.receipts))


def promote(best, root):
    """Assemble the ordinary output layout from the selected stock archives."""
    d = best.director
    (root / "archive").mkdir()
    if d.tree:
        (root / "branches").mkdir(exist_ok=True)
        d.tree.folder = root / "branches"
    for i, source in enumerate(best.sources, 1):
        folder = path(root, source)
        shutil.copytree(folder / "archive" / str(i), root / "archive" / str(i))
        shutil.copy2(folder / f"stock-{i}.npy", root)
        if d.tree:
            shutil.copy2(folder / "branches" / f"stock-{i}.npz", root / "branches")
    for key in ("outcomes.npz", "alternative.npy"):
        if (d.folder / key).is_file():
            shutil.copy2(d.folder / key, root)
    for f in root.glob("editions/*/conflict-*.npz"):
        shutil.copy2(f, root)
    d.folder = root
    p = d.planner
    write(root / "search-tree.json", dict(decisions=p.ledger, selected=p.picked, spent=dict(p.spent)))


def repairable(why, first, scenes):
    """A better middle may deserve another finish before being discarded."""
    # A change of winner on one sample is only possible at one stock each.
    # Keep all earlier inputs if the ending is the sole remaining objection.
    return (
        why == ["lost_alternate_finish"] and first < len(scenes) - 1 and scenes[-2]["stocks"] == [1, 1]
    )


def generate(d, root, passes):
    """Preserve rejected drafts and why each comparison went the way it did."""
    tried = set()
    best = None
    trials = []
    pending = None
    for num in range(passes + 1):
        repair = pending is not None
        if repair:
            source, original_target = pending
            index = len(source.report["stocks"]) - 1
            pending = None
        else:
            source = best
            index = original_target = target(best.report, tried) if best else 0
        if index is None:
            break
        initial = source.number if source else None
        against = best.number if best else None
        anchor = source.report["stocks"][index]["start"] if source else -123
        if best:
            if not repair:
                tried.add(anchor)
            d.log("Reopening stock", index + 1, "of version", initial, "after frame", anchor)
        start = d.e.steps
        left_edge = len(d.planner.ledger)
        candidate = play(d, root, num, source, index)
        why = list(objections(best.report, candidate.report, original_target)) if best else []
        if not why:
            best = candidate
        elif not repair and repairable(why, index, candidate.director.receipts):
            # This version remains rejected. The next trial must still beat
            # the retained game at its original cut, including the finale.
            pending = candidate, original_target
        change = dict(
            number=num,
            original=initial,
            stock=index + 1,
            cut=anchor,
            accepted=not why,
            objections=why,
            report=candidate.report,
            frames=d.e.steps - start,
            sources=candidate.sources,
            ledger=[left_edge, len(d.planner.ledger)],
            input_hash=hashlib.sha256((path(root, num) / "inputs.npy").read_bytes()).hexdigest(),
        )
        if repair:
            change["finish_repair"] = dict(against=against, stock=original_target + 1)
        trials.append(change)
        d.log("Game version", num, "value", candidate.report["value"], "keeping", best.number, why)
        summary = dict(selected=best.number, requested=passes, versions=trials)
        write(root / "editions.json", summary)
    promote(best, root)
    return best.director, best.end, summary
