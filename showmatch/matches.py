"""Multi-level search. All state selection, timing and editing happens here."""

from dataclasses import dataclass
import time
import numpy as np
from archive import Archive
from paths import add, root, Divergence
from rank import Aim, shortlist
from proposals import play
from intervals import staging, tdrop
from explore import pool
from finishes import synchronize_restored, good_ends, survival, challenge, Launches
import events as ev
import refine
from critic import review, retain, revise_from
from timing import flips, decide, opposite
from learning import Examples
from geometry import FOUNTAIN, layout
import taste
from broadcast import FallBack
import resistance
import payoff


@dataclass(frozen=True)
class Budget:
    width: int = 8
    batch: int = 1024
    finals: int = 3072
    variants: int = 2
    edits: int = 1
    opening: int = 1
    start_style: str = "auto"
    retry_plans: int = 0


@dataclass
class Scene:
    start: object
    index: int
    victim: int
    theme: str
    side: int
    target: int
    callback: bool = False
    group_attacks: bool = False
    judge_play: bool = False
    time_trades: bool = False

    @property
    def finale(self):
        return max(self.start.end.p["stocks"]) == 1

    def hits(self, node):
        return node.history[len(self.start.history) :]

    def aim(self, node, step):
        a, b = node.beat.percent
        want = self.victim
        if self.theme in ("sync", "finale"):
            if min(a, b) < self.target - 15:
                who = 0 if a < b else 1
                if abs(a - b) < 39 and node.beat.actor in (0, 1):
                    who = 1 - node.beat.actor
                return Aim(1 - who, "duel", self.side, 1.62, self.target)
            if self.theme == "sync":
                return Aim(-1, "trade", self.side, 1.6)
            return Aim(-1, "finish", self.side, 1.1)
        if self.theme == "tunnel":
            if step < 3:
                return Aim(1 - want, "coast", self.side, 2)
            walls = sum(bool((b.flags[0] | b.flags[1]) & (ev.WALL | ev.CEIL)) for b in self.hits(node))
            if walls < 4 and step < 9:
                return Aim(-1, "wall", self.side, 2)
            if step < 12 or min(node.beat.y) < -26:
                return Aim(-1, "climb", self.side, 1.6)
        if self.theme == "counter":
            if step < 3:
                return Aim(want, "rush", self.side, 1.3)
            if step < 8:
                return Aim(1 - want, "turn", self.side, 1.3)
        if self.theme == "platform" and step < 10:
            return Aim(-1 if step < 6 else 1 - want, "platform", self.side, 1.4)
        if self.theme == "pivot" and step <= 6:
            return Aim(1 - want, "pivot", self.side, 1.4)
        if node.beat.percent[want] < self.target - 26:
            return Aim(1 - want, "rush", self.side, 1.5)
        return Aim(1 - want, "finish", self.side, 1.4)


def plan(parent, index, rng, variant, history=()):
    stocks = parent.end.p["stocks"]
    respawn = parent.end.p["action_id"] <= 13
    if stocks[0] != stocks[1]:
        victim = int(np.argmax(stocks))
    elif respawn.sum() == 1:
        victim = int(np.argmin(respawn))
    else:
        victim = int(np.argmax(parent.end.p["percent"]))
    # Different drafts compete to supply what this particular game lacks.
    # Count actual results, including the offstage return and previous reversals.
    marks = [b.flags[0] | b.flags[1] for b in parent.history if b.kind in ("hit", "trade", "grab")]

    def count(flag):
        return sum(bool(f & flag) for f in marks)

    themes = {
        "pivot": 4 - 0.6 * count(ev.PIVOT | ev.MOON),
        "counter": 3.5 - 0.5 * count(ev.WALL | ev.CEIL | ev.METEOR),
        "platform": 4.2 - 0.85 * count(ev.SLIDE),
        "rush": 2.4,
    }
    if index and count(ev.WALL | ev.CEIL) < 2:
        themes["tunnel"] = 3.2
    for back, earlier in enumerate(reversed(history[-2:])):
        previous = earlier["scene"]
        if previous in themes:
            themes[previous] -= 2.0 / (back + 1)
    # Avoid prematching a winner. At a tie, sometimes pursue a second KO
    # with the wounded fighter who survived the previous encounter.
    if index and stocks[0] == stocks[1] and respawn.sum() == 1 and rng.random() < 0.32:
        victim = 1 - victim
    ordered = sorted(themes, key=lambda k: -themes[k] - rng.uniform(-0.9, 0.9))
    theme = ordered[variant % len(ordered)]
    if index == 0:
        theme = (
            "tunnel"
            if set(parent.beat.characters) != {14, 25} or variant % 3 == 0
            else "counter"
            if variant % 3 == 1
            else "platform"
        )
    if list(stocks) == [2, 2]:
        theme = "sync"
    if list(stocks) == [1, 1]:
        theme = "finale"
    direction = int(rng.choice([-1, 1]))
    if index == 0 and abs(parent.beat.x[1]) > 4:
        direction = int(np.sign(parent.beat.x[1]))
    elif theme == "tunnel":
        last = next(
            (b for b in reversed(parent.history) if min(b.y) < -20 and b.kind in ("hit", "trade")),
            None,
        )
        if last:
            direction = -1 if sum(last.x) > 0 else 1
    target = 121 if theme == "sync" else 112 if theme == "finale" else int(rng.integers(127, 155))
    callback = (
        layout(parent.end) == FOUNTAIN
        and theme == "finale"
        and variant % 2 == 0
        and any(b.kind == "break" for b in parent.history)
    )
    return Scene(parent, index, victim, theme, direction, target, callback)


def signature(node):
    return node.parent.beat.moves


def missed_save(proof):
    return bool((proof.get("resistance") or {}).get("meteor_saves"))


def robust(proof):
    return not (
        missed_save(proof)
        or proof.get("easy_escape")
        or proof.get("survivors")
        or proof.get("locked_attack", {}).get("escapes")
    )


def priority_double(ending, proof):
    """Priority needs a resistant trade with a quick buildup."""
    return (
        ending.beat.kind == "double"
        and not missed_save(proof)
        and not proof.get("easy_escape")
        and not proof.get("trade_delays")
    )


def quality(row):
    value, ending, proof = row[:3]
    return priority_double(ending, proof), robust(proof), value


def choose_score(scene, end, j, fraction):
    critique = review(scene, end)
    if end.beat.kind == "double":
        return critique.value
    value = critique.value
    if j != scene.victim and not scene.finale:
        value -= 30
    value -= 50 * (1 - fraction)
    if scene.theme == "sync":
        value -= 30
    if scene.index == 0:
        # A diving opener needs enough of a chase to make the reveal work.
        if len(scene.hits(end)) < 8:
            value -= 7 * (8 - len(scene.hits(end)))
        if end.parent.beat.percent[j] < 77:
            value -= 22
    value += 0.09 * min(scene.target, end.parent.beat.percent[j])
    if scene.finale:
        value += 0.18 * min(115, min(end.parent.beat.percent))
    if signature(end)[1 - j] in [44, 45, 46, 219, 220, 221, 222]:
        value -= 4
    return value


class Director:
    def __init__(
        self,
        e,
        rng,
        budget,
        folder=None,
        verbose=False,
        guide=None,
        preferences=None,
        planner=None,
        tree=None,
    ):
        self.e = e
        self.rng = rng
        self.budget = budget
        self.folder = folder
        self.verbose = verbose
        self.start = time.monotonic()
        self.receipts = []
        self.conflicts = []
        self.examples = Examples()
        self.guide = guide
        self.preferences = preferences
        self.routes = {}
        self.planner = planner
        self.e.launch_di = bool(getattr(planner, "launch_di", False))
        self.tree = tree

    def log(self, *msg):
        print(f"[{time.monotonic() - self.start:7.2f}s]", *msg, flush=True)

    def opening(self):
        from entrance import opening
        from arena import blank

        if self.planner:
            first = self.planner.opening(self)
            if first:
                return first
        if (
            self.budget.opening
            and self.e.match.stage == "FOUNTAIN_OF_DREAMS"
            and self.e.match.chars == (2, 18)
        ):
            style = self.budget.start_style
            if style == "auto":
                style = "aerial" if self.e.match.seed % 3 == 0 else "pressure"
                if self.planner and (
                    "opening" in self.planner.omit
                    or (self.planner.variation and self.planner.variation.open != "contest")
                ):
                    return root(self.e, blank(78))
            tape, shield, body = opening(self.e, self.rng, power=self.budget.opening, mode=style)
            self.log("Opening", style, "shield", shield, "damage", body)
        else:
            tape = blank(78 if self.planner else 111)
            self.log("Opening open")
        return root(self.e, tape)

    def restore_candidate(self, scene, node, *, proposed=None):
        """Discard one inconsistent speculative leaf. Never repair game state.

        If there is any doubt about an ancestor, the published prefix or
        the engine itself, stop. A surviving path must still replay from
        reset at every recorded endpoint before it can be shown.
        """
        e = self.e
        try:
            node.restore(e)
            return True
        except Divergence as err:
            observed = e.now.copy()
            rows = node.tape()
            trace = e.restart(rows)
            issue = dict(stock=scene.index + 1, frame=err.frame, anchor=err.anchor, fields=err.fields)
            detail = {}
            if proposed is not None and node.parent is not None:
                # An immediate probe still has the worker's frame-by-frame
                # output. A later beam expansion only has the endpoint.
                detail["proposed"] = proposed
                clean = trace[node.parent.frame + 123 :]
                issue["first_difference"] = None
                for worker, replay in zip(proposed, clean):
                    if worker.tobytes() != replay.tobytes():
                        issue["first_difference"] = int(replay.frame)
                        break
                if issue["first_difference"] is None and len(clean) != len(proposed):
                    issue["first_difference"] = node.parent.frame + min(len(clean), len(proposed)) + 1
            self.conflicts.append(issue)
            if self.folder:
                name = f"conflict-{len(self.conflicts)}.npz"
                issue["record"] = name
                np.savez_compressed(
                    self.folder / name, **e.match.archive_fields(), tape=rows, anchor=err.anchor,
                    expected=node.end, restored=observed, replayed=trace, **detail,
                )
            self.log("Restore conflict", issue)
            if (len(self.conflicts) > 1 or node.frame <= scene.start.frame
                    or not node.parent or len(trace) != len(rows)):
                raise
            if e.scheduler and node.parent.frame + 123 < e.scheduler.written:
                raise
            node.parent.verify(trace)
            # The disagreement is confined to this uncommitted edge. A
            # stale cache is no reason to admit it even if a retry agrees.
            node.snap = None
            return False

    def paired_launch(self, scene, book, line, proposed):
        """Return whether to admit this trade and any simultaneous KO it proves.

        A strong trade can be tested before the next round of the beam.
        Give it the same restore and prefix checks as a regular candidate
        before either archiving it or asking how both players might survive.
        """
        if min(line.end.p["stocks"]) < 2:
            return True, None
        if min(line.beat.percent) <= 80 and min(line.beat.y) >= -42:
            return True, None
        p = line.end.p
        force = np.hypot(p["speed_x_attack"], p["speed_y_attack"])
        if min(force) < 3.2 and min(line.beat.y) > -60:
            return True, None
        if not self.restore_candidate(scene, line, proposed=proposed):
            return False, None
        return True, synchronize_restored(
            self.e, self.rng, line, n=max(192, self.budget.batch // 2), archive=book
        )

    def book(self, scene, book, branch=None):
        e = self.e
        r = self.rng
        budget = self.budget
        width = budget.width
        theme = scene.theme
        prefix = scene.start
        terrain = layout(prefix.end).live_floors
        if self.planner:
            self.planner.begin(self, scene)
        if branch is not None and branch is not prefix:
            viable = [branch]
        else:
            viable = self.planner.staging(self, scene) if self.planner else []
            if not viable:
                viable = staging(
                    e, r, prefix, n=max(256, budget.batch), limit=width, callback=scene.callback
                )
        if not viable and prefix in self.routes and (branch is None or branch is prefix):
            viable = self.routes[prefix]
        if not viable:
            return []
        if scene.callback:
            for v in viable:
                if sum(bool(b.flags[1] & ev.EC) for b in scene.hits(v)) >= 3:
                    book.record("reprise", v, v.score)
        live = viable
        # Keep one generation of parents until their children have restored.
        # Clearing them at expansion forces each child to replay the stock.
        previous = []
        choices = []
        launches = Launches() if self.planner else None
        first = None
        if self.verbose:
            self.log("Searching", theme, scene.victim, scene.target, "starting", scene.start.frame)
        sync = theme == "sync"
        # The clock is contacts. A branch keeps its own timing and hitlag.
        limit = 34 if sync or scene.finale else 24
        desired = scene.victim
        deadline = 4 if theme in ("counter", "pivot", "rush", "platform") else 9
        past = len(scene.hits(branch)) if branch else 0
        for depth in range(past, max(limit, past + 7)):
            if e.scheduler and (needed := e.scheduler.preview_needed()):
                # The respawn or next exchange may already cover the requested
                # lookahead. Do not wait for the next KO in that case.
                for node in live:
                    if node.frame + 123 >= needed:
                        self.reserve(e.scheduler, node, preview=True)
                        break
            urgency = e.scheduler.pressure() if e.scheduler else 0
            if urgency:
                width = min(width, 5 if urgency == 1 else 3)
                live = live[:width]
                if choices and urgency > 1:
                    break
            candidates = []
            probes = sorted(
                [(probe, k) for k, v in enumerate(live) if (probe := refine.candidate(v)) is not None],
                reverse=True,
            )
            quota = 1 + min(2, budget.edits) + (1 + min(2, budget.edits) if theme == "platform" else 0)
            chosen = set(k for _, k in probes[:quota])
            ledge = self.planner.nearby(live) if self.planner else -1
            restored = []
            for k, node in enumerate(live):
                aim = scene.aim(node, depth)
                overtime = sync and scene.time_trades and payoff.trade_delays(scene.hits(node))
                if overtime:
                    # Keep fast simultaneous exits possible. Stop steering
                    # both players into more trades while a finish is available.
                    aim = Aim(-1, "finish", scene.side, 1.1)
                if not self.restore_candidate(scene, node):
                    continue
                restored.append(node)
                horizon = 86 if depth or prefix.frame > 0 else 98
                if self.planner and min(node.beat.y) < -8:
                    horizon = 110
                if node.beat.kind in ("parry", "grab", "clash"):
                    horizon = 53
                if node.beat.kind == "grab":
                    n = min(budget.batch, 160)
                else:
                    n = budget.batch
                meet = 0
                if node.beat.kind not in ("grab", "respawn"):
                    if sync and not overtime and min(node.beat.percent) > 69:
                        meet = 0.46
                    elif scene.finale and min(node.beat.percent) > 52:
                        meet = 0.3
                    elif aim.task in ("duel", "pivot"):
                        meet = 0.06
                if sync and meet >= 0.4:
                    horizon = 100
                    n *= 2
                policy = self.planner.model if self.planner else None
                if policy:
                    n = policy.size(node, n)
                if urgency:
                    n = min(n, 528 if urgency == 1 else 320)
                started = e.roll_ns
                d, o, c, scripts = play(
                    e, r, n, horizon, meet, chase=self.planner is not None, node=node, policy=policy
                )
                elapsed = e.roll_ns - started
                z = ev.measure(e.last, o, c, threads=e.threads)
                if node.beat.kind in ("hit", "trade"):
                    endpoints = good_ends(node, d, o, c, z)
                    for end, j, fraction in endpoints:
                        margin = (
                            self.planner.variation.margin
                            if self.planner and self.planner.variation
                            else 1
                        )
                        remaining = max(end.end.p["stocks"]) if not min(end.end.p["stocks"]) else 0
                        if not self.planner and remaining > margin:
                            continue
                        score = choose_score(scene, end, j, fraction)
                        # Keep a convincing early finish available. A preferred
                        # match length must never require the leader to lose.
                        score -= 14 * max(0, int(remaining) - margin)
                        book.record("finish", end, score, {"death_rate": fraction})
                        choices.append((score, end, j, fraction))
                        hp = node.beat.percent
                        if (
                            (j == desired or scene.finale)
                            and fraction > 0.82
                            and (not sync or overtime)
                            and depth >= deadline
                            and hp[j] >= scene.target - 14
                            and (not scene.finale or min(hp) > 65)
                        ):
                            if first is None:
                                first = depth
                selected, val, focus, ok = shortlist(
                    node,
                    aim,
                    o,
                    c,
                    z,
                    cap=min(24, width * 3 + 2),
                    adjust=self.planner.balance if self.planner else None,
                    details=True,
                )
                if launches and (max(node.beat.percent) > 52 or min(node.beat.y) < -15):
                    launches.collect(node, d, o, c, z, ok, val, depth)
                if self.tree:
                    group = self.tree.normal(
                        node, aim, z, c, scripts, ok, val, selected, depth, elapsed * 1e-9
                    )
                self.examples.observe(node, z, c, val, selected)
                if (
                    not urgency
                    and scene.finale
                    and min(node.beat.percent) > 55
                    and k < min(width, 3 + budget.edits)
                ):
                    count = min(512, 128 * (1 + budget.edits))
                    alternatives = decide(
                        e, r, node, d, o, c, z, val, count=count, limit=2 + budget.edits
                    )
                    for end, j, fraction in alternatives:
                        value = choose_score(scene, end, j, fraction)
                        book.record("contested", end, value)
                        choices.append((value, end, j, fraction))
                for i in selected:
                    line = add(node, d[i, : c[i]], o[i, : c[i]], z[i], grade=val[i])
                    if sync and line.beat.kind == "trade":
                        admitted, end = self.paired_launch(scene, book, line, o[i, : c[i]])
                        if not admitted:
                            continue
                        if end:
                            choices.append((choose_score(scene, end, -1, 1.0), end, -1, 1.0))
                            if first is None:
                                first = depth
                    book.add(line)
                    score = line.score + focus[i]
                    if self.tree:
                        self.tree.proposal(group, line, score, scripts[i])
                    candidates.append((score, line))
                if not urgency and k in chosen and aim.task not in ("wall", "below"):
                    base_step, base_line, base_roll = e.steps, e.attempts, e.roll_ns
                    begin = len(candidates)
                    sample = min(1536, max(256, budget.batch // 2))
                    leads = refine.slides(e, r, node, sample, rounds=2)
                    if not leads and (budget.edits or theme == "platform"):
                        leads = refine.slides(e, r, node, sample, extend=38, rounds=1)
                    for lead in leads[: 1 + min(budget.edits, 2) + int(theme == "platform")]:
                        extra = refine.convert(e, r, node, aim, lead, n=max(128, sample // 2))
                        for val, line in extra:
                            book.add(line)
                            candidates.append((val, line))
                    if self.tree:
                        group = self.tree.batch(
                            node,
                            "slide",
                            aim.task,
                            e.steps - base_step,
                            e.attempts - base_line,
                            depth,
                            len(candidates) - begin,
                            (e.roll_ns - base_roll) * 1e-9,
                        )
                        for grade, line in candidates[begin:]:
                            self.tree.proposal(group, line, grade)
                if self.planner and not urgency and k in (0, ledge):
                    node.restore(e)
                    for score, line in self.planner.extend(
                        self, scene, node, depth, d, o, c, z, first=k == 0, corner=k == ledge
                    ):
                        book.add(line)
                        candidates.append((score, line))
            if not candidates and (self.planner or terrain) and not any(
                row[3] >= 0.50 for row in choices
            ):
                # Long knockback on a large stage can leave *both*
                # players a full recovery away from the next contact.
                # Extend only a stranded frontier. Never turn a victim's
                # failure to use their recovery into a way out of the search.
                for node in restored[:2]:
                    self.reconnect(scene, book, node, depth, candidates, urgency)
                    if candidates:
                        break
            for node in previous:
                if node is not prefix:
                    node.snap = None
            previous = live
            if first is not None and depth >= first + (1 if sync else 2):
                break
            if not candidates:
                break
            if self.guide:
                candidates = self.guide.guide(candidates, theme)
            live = pool(candidates, width)
            if self.planner:
                if not urgency and hasattr(self.planner, "look_through"):
                    more = self.planner.look_through(self, scene, depth, restored, candidates, live)
                    for choice in more:
                        book.add(choice[1])
                        candidates.append(choice)
                    if more:
                        live = pool(candidates, width)
                live = self.planner.retain(scene, candidates, live, depth)
            if self.tree:
                self.tree.retain(live)
                self.tree.extra(self, scene, candidates, live, depth)
            if self.verbose:
                self.log(theme, depth, len(candidates), len(choices), live[0].beat.summary())
        for node in previous:
            if node is not prefix:
                node.snap = None
        if (
            launches
            and not any(j < 0 for _, _, j, _ in choices)
            and (sum(rate > 0.95 for _, _, _, rate in choices) < 3)
        ):
            for end, j, rate in launches.probe(self, scene):
                value = choose_score(scene, end, j, rate)
                margin = self.planner.variation.margin if self.planner.variation else 1
                if not min(end.end.p["stocks"]):
                    value -= 14 * max(0, int(max(end.end.p["stocks"])) - margin)
                book.record("launch", end, value, {"death_rate": rate})
                choices.append((value, end, j, rate))
        return choices

    def reconnect(self, scene, book, node, depth, candidates, urgency):
        e = self.e
        node.restore(e)
        size = 384 if urgency else min(2048, max(1152, self.budget.batch * 2))
        if not self.planner:
            size = min(size, max(192, self.budget.batch))
        before = e.roll_ns
        d, o, c, scripts = play(e, self.rng, size, 198, chase=True, node=node)
        z = ev.measure(e.last, o, c, threads=e.threads)
        aim = scene.aim(node, depth)
        selected, val, focus, ok = shortlist(
            node, aim, o, c, z, cap=12,
            adjust=self.planner.balance if self.planner else None, details=True
        )
        # Once a quick, clean challenge exists, don't trade it for an
        # extra second of separation just to reopen a better combo.
        if selected:
            cut = int(c[ok].min()) + 16
            quick = [i for i in selected if c[i] <= cut]
            selected = quick or [int(np.flatnonzero(ok & (c <= cut))[0])]
        if self.planner:
            self.planner.spent["recovery"] += int(c.sum())
        if self.tree:
            group = self.tree.normal(
                node, aim, z, c, scripts, ok, val, selected, depth, (e.roll_ns - before) * 1e-9
            )
        self.examples.observe(node, z, c, val, selected)
        for i in selected:
            line = add(node, d[i, : c[i]], o[i, : c[i]], z[i], grade=val[i])
            book.add(line)
            score = line.score + focus[i]
            if self.tree:
                self.tree.proposal(group, line, score, scripts[i])
            candidates.append((score, line))

    def choose(self, scene, ends, archive):
        # A dangerous launch needs to survive an independent attempt at escape.
        e = self.e
        done = set()
        if self.planner:
            ends = [
                (value + self.planner.credit(scene, line), line, j, rate)
                for value, line, j, rate in ends
            ]
        ranked = sorted(ends, key=lambda row: -row[0])
        if self.planner:
            extra = self.planner.counterfinish(self, scene, ranked, archive)
            if extra:
                value = choose_score(scene, extra, -1, 1.0) + self.planner.credit(scene, extra)
                # If both players can escape that very collision and
                # counterattack, reject a version where neither tries.
                initial = extra.parent.parent
                ranked = [row for row in ranked if row[1].parent is not initial]
                ranked = sorted([*ranked, (value, extra, -1, 1.0)], key=lambda row: -row[0])
        # Check single-frame alternatives *before* selecting a final kill.
        # The original line is never substituted with a simulation state.
        confirmed = {}
        if scene.finale:
            weighed = []
            tried = set()
            for ix, (base, line, j, rate) in enumerate(ranked):
                if ix < 64:
                    changes = flips(e, line)
                    if changes:
                        base += 55
                        confirmed[line] = changes[0][0]
                    # Evaluate both winners, including when the initial
                    # attack is too easy to survive to reach screening.
                    for change, tape in changes[:3]:
                        signature_key = tape.tobytes()
                        if signature_key in tried:
                            continue
                        tried.add(signature_key)
                        candidate = opposite(e, line, (change, tape))
                        if not candidate:
                            continue
                        other, dead, fraction, reverse = candidate
                        if fraction < 0.50:
                            continue
                        value = choose_score(scene, other, dead, fraction) + 55
                        if self.planner:
                            value += self.planner.credit(scene, other)
                        confirmed[other] = reverse
                        archive.record("opposite", other, value, reverse)
                        weighed.append((value, other, dead, fraction))
                        break
                weighed.append((base, line, j, rate))
            ranked = sorted(weighed, key=lambda row: -row[0])
        screened = []
        for value, line, j, rate in ranked:
            if j < 0:
                delay = scene.time_trades and payoff.trade_delays(scene.hits(line))
                if delay and any(x[2].get("trade_delays") for x in screened):
                    continue
                line.parent.restore(e)
                result = e.advance(line.pads)
                proof = dict(simultaneous=True, stun_at_exit=result.p.hitstun[-2].tolist())
                if delay:
                    proof["trade_delays"] = delay
                if not hasattr(self.planner, "simultaneous") or "challenge" in self.planner.omit:
                    if priority_double(line, proof):
                        return value, line, proof
                else:
                    value -= self.planner.simultaneous(self, line, proof)
                screened.append((value, line, proof))
                if len(screened) >= 4:
                    break
                if priority_double(line, proof) and len(screened) >= 2:
                    break
                continue
            if rate < 0.50:
                continue
            key = (line.parent.beat.frame, signature(line), j)
            if key in done:
                continue
            done.add(key)
            trial, kill = survival(
                e, self.rng, line.parent, j, self.budget.finals, archive=archive,
                active_recovery=bool(getattr(self.planner, "measured_recovery", False)),
            )
            if kill is None:
                continue
            if trial.survivors > 0:
                archive.record("escape-test", kill, value, dict(escapes=trial.survivors))
            penalty = 24 * min(1, trial.survivors / max(1, trial.tested) * 18) + 9 * (
                trial.survivors > 0
            )
            if scene.finale:
                if line in confirmed:
                    kill = line
                changes = flips(e, kill)
                if any(v["stun"] > 0 for v, _ in changes):
                    if line not in confirmed:
                        value += 55
                    archive.record("one-frame", kill, value, changes[0][0])
                else:
                    value = choose_score(scene, kill, j, rate)
                    if self.planner:
                        value += self.planner.credit(scene, kill)
            # The survivor needs a real return route too.
            if min(kill.end.p["stocks"]) > 0:
                routes = staging(e, self.rng, kill, n=256, limit=2)
                if not routes:
                    continue
                self.routes[kill] = routes
            evidence = vars(trial).copy()
            if line is kill:
                # The verified alternative pins the release inputs. Survival
                # tested the same collision but chose its own release.
                line.parent.restore(e)
                before = e.last.copy()
                release = e.advance(line.pads)
                evidence["stun_at_exit"] = int(release.p.hitstun[-2, j])
                evidence["free_frames"] = int(ev.measure(before, release).free[0, j])
            if line is kill and not evidence["stun_at_exit"]:
                continue
            evidence["locked_attack"] = challenge(e, self.rng, kill, j, self.budget.finals, archive)
            if evidence["locked_attack"]["escapes"]:
                penalty += 22
            if scene.finale and changes:
                evidence["timing_changes"] = [meta for meta, _ in changes]
            screened.append((value - penalty, kill, evidence))
            if robust(evidence) and trial.launched >= 0.985 * trial.tested:
                if not scene.finale or (changes and changes[0][0]["stun"]) or len(done) >= 6:
                    break
            if len(screened) >= 3 and any(robust(row[2]) for row in screened):
                break
            if len(done) >= 10:
                break
        if screened:
            return max(screened, key=quality)

    def draft(self, scene, result, number):
        score, line, proof = result
        if (
            line.beat.kind == "double"
            and hasattr(self.planner, "assess")
            and "swings" not in self.planner.omit
        ):
            import swings

            line = swings.double(self, scene, line, proof)
        if self.planner and "resistance" not in self.planner.omit:
            scene.start.restore(self.e)
            checks = resistance.check(
                self.e, line.tape(scene.start), check_meteors=hasattr(self.planner, "assess")
            )
            score += resistance.adjust(checks)
            proof["resistance"] = checks
            self.planner.spent["resistance"] += checks["frames"]
        if self.planner and hasattr(self.planner, "assess"):
            score += self.planner.assess(self, scene, line, proof, number)
        if self.tree:
            self.tree.draft(scene, line, score, number, robust(proof))
        vector = taste.describe(scene, line, proof)
        bump = self.preferences.score(vector) if self.preferences else 0.0
        if self.folder:
            folder = self.folder / "archive" / str(scene.index + 1)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                folder / f"draft-{number}.npz",
                **self.e.match.archive_fields(),
                begin=scene.start.frame,
                frame=line.frame,
                tape=line.tape(),
                features=taste.FEATURES,
                vector=vector,
                score=score,
                bias=bump,
            )
        if self.preferences:
            proof["taste_adjustment"] = bump
        return score + bump, line, proof

    def stock(self, parent, index):
        book = Archive(self.e.match)
        options = []
        stream = self.e.scheduler
        expired = False
        for variant in range(self.budget.variants + 5):
            scene = plan(parent, index, self.rng, variant, self.receipts)
            if self.planner and self.planner.variation:
                scene = self.planner.variation.adjust(scene, self.rng, variant)
            try:
                anchor = (
                    stream.anchor(parent, max(options, key=quality)[1])
                    if options and stream
                    else parent
                )
                if anchor is not parent and anchor.beat.kind in ("KO", "double", "T-drop"):
                    break
                ends = self.book(scene, book, anchor if anchor is not parent else None)
                result = self.choose(scene, ends, book)
            except FallBack:
                if not options:
                    raise
                expired = True
                break
            if result and stream and not stream.compatible(result[1].tape()):
                stream.prefix_drops += 1
                continue
            if result:
                try:
                    result = self.draft(scene, result, variant + 1)
                except FallBack:
                    if not options:
                        raise
                    expired = True
                    break
                options.append((*result, scene))
                if stream:
                    self.reserve(stream, max(options, key=quality)[1])
                    viable = [x for x in options if stream.compatible(x[1].tape())]
                    stream.prefix_drops += len(options) - len(viable)
                    options = viable
                self.log(
                    "Option",
                    variant + 1,
                    scene.theme,
                    round(result[0], 2),
                    result[1].beat.summary(),
                )
            if options and variant + 1 >= self.budget.variants:
                # Spend an additional draft on weak or escapable launches.
                if (
                    self.planner
                    and index == 0
                    and variant < self.budget.variants + 3
                    and all(self.planner.short_opening(k, x) for _, x, _, k in options)
                ):
                    continue
                if (
                    self.planner
                    and variant < self.budget.variants
                    and all(resistance.revisit(row[2]) is not None for row in options)
                ):
                    continue
                if variant < self.budget.variants + 1 and all(
                    not robust(trial) or (x < 21 and k.theme != "sync") for x, _, trial, k in options
                ):
                    continue
                if scene.finale and self.budget.edits and variant < self.budget.variants + 1:
                    if not any(robust(r[2]) and r[2].get("timing_changes") for r in options):
                        continue
                if (
                    scene.theme != "sync"
                    or any(x[1].beat.kind == "double" for x in options)
                    or variant >= self.budget.variants + 1
                ):
                    break
        if not options:
            raise RuntimeError(f"No playable continuation found from {parent.frame}")
        if self.budget.retry_plans or (not stream and any(missed_save(x[2]) for x in options)):
            import followup

            focus = max(options, key=quality)[3]
            followup.develop(self, focus, book, options, self.budget.retry_plans)
        value, end, proof, scene = max(options, key=quality)
        editor = self.planner if hasattr(self.planner, "revision") else None
        for attempt in range(0 if expired else self.budget.edits):
            target = resistance.revisit(proof) if not attempt else None
            try:
                branch = editor.revision(self, scene, end, proof) if editor else None
            except FallBack:
                break
            if branch is None and target is not None:
                # Re-open the defender's choice. A new launch alone
                # would preserve the move that set it up too easily.
                branch = end
                while branch is not parent and branch.frame > target:
                    branch = branch.parent
            elif branch is None:
                branch = revise_from(scene, end, attempt, book, self.rng)
            if stream and (branch.frame + 123 < stream.written or (
                editor and not stream.compatible(branch.tape())
            )):
                if editor:
                    editor.goal = None
                branch = stream.anchor(parent, end)
                if branch.beat.kind in ("KO", "double", "T-drop"):
                    break
            try:
                revised = self.book(scene, book, branch)
            except FallBack:
                break
            if end.beat.kind == "double" and not priority_double(end, proof):
                # Either player may force a credible single-stock ending.
                revised = [x for x in revised if x[1].beat.kind in ("KO", "double")]
            elif end.beat.kind == "double":
                revised = [x for x in revised if x[1].beat.kind == "double"]
            else:
                # Preserve who lost the stock and the current game's structure.
                revised = [
                    x
                    for x in revised
                    if np.array_equal(x[1].end.p["stocks"], end.end.p["stocks"])
                    or (scene.theme == "sync" and x[1].beat.kind == "double")
                ]
            try:
                replacement = self.choose(scene, revised, book)
            except FallBack:
                break
            if not replacement:
                continue
            if stream and not stream.compatible(replacement[1].tape()):
                stream.prefix_drops += 1
                continue
            try:
                score, new, test = self.draft(scene, replacement, f"edit-{attempt + 1}")
            except FallBack:
                break
            if robust(proof) and not robust(test):
                continue
            if proof.get("timing_changes") and not test.get("timing_changes") and robust(proof):
                continue
            if editor and not editor.preserve(proof, test):
                continue
            if quality((score, new, test)) > quality((value, end, proof)) and (
                new.beat.kind == "double"
                and end.beat.kind != "double"
                or retain(review(scene, end), review(scene, new), varied=self.planner is not None)
            ):
                self.log("Edit from", branch.frame, round(value, 1), "to", round(score, 1))
                if editor:
                    from editing import record_edit

                    change = record_edit(
                        end, new, goal=editor.goal, attempt=attempt + 1, branch=branch,
                        old_score=value, new_score=score,
                    )
                    test["edits"] = [*proof.get("edits", []), change]
                book.record("before-edit", end, value)
                value, end, proof = score, new, test
                if stream:
                    self.reserve(stream, end)
        if stream:
            stream.draft = None
        if scene.finale:
            variants = flips(self.e, end)
            if variants:
                proof["timing_changes"] = [a for a, _ in variants]
                if self.folder:
                    np.save(self.folder / "alternative.npy", variants[0][1])
                self.log("Alternate winner", variants[0][0])
        if (
            min(end.end.p["stocks"])
            and not (stream and stream.pressure())
            and end.beat.kind == "KO"
            and not any(b.kind == "T-drop" for b in parent.history)
        ):
            j = int(np.flatnonzero(parent.end.p["stocks"] == end.end.p["stocks"])[0])
            if end.end.p[j].on_ground:
                revised = tdrop(
                    self.e, self.rng, end, j, attempts=1, size=max(512, self.budget.batch * 2)
                )
                if revised and (not stream or stream.compatible(revised.tape())):
                    routes = staging(self.e, self.rng, revised, n=256, limit=2)
                    if routes:
                        check = challenge(
                            self.e, self.rng, revised.parent, 1 - j, self.budget.finals, book
                        )
                        if check["escapes"] > proof["locked_attack"]["escapes"]:
                            routes = []
                    if routes:
                        proof["locked_attack"] = check
                        end = revised
                        self.routes[end] = routes
        self.routes = {end: self.routes[end]} if end in self.routes else {}
        book.record("selected", end, value, proof)
        if self.folder:
            book.dump(self.folder / "archive" / f"{index + 1}")
            np.save(self.folder / f"stock-{index + 1}.npy", end.tape())
            self.examples.save(self.folder / "outcomes.npz", self.e.match.seed)
        finish = end.parent if end.beat.kind == "T-drop" else end
        note = review(scene, finish)
        if self.planner:
            proof["exchanges"] = self.planner.accept(self, scene, end)
        if self.tree:
            self.tree.finish(index, end, self.e.steps)
        self.receipts.append(
            dict(
                scene=scene.theme,
                score=value,
                frame=end.frame,
                stock_loss=finish.frame,
                launch=finish.parent.frame,
                moves=list(finish.parent.beat.moves),
                longest_lull=note.lull,
                combo=note.longest,
                stocks=end.end.p["stocks"].tolist(),
                evidence=proof,
            )
        )
        self.log(
            "Stock",
            index + 1,
            "accepted",
            end.end.p["stocks"].tolist(),
            "through",
            end.frame,
            "steps",
            self.e.steps,
        )
        if self.verbose:
            end.describe(parent)
        end.restore(self.e)
        return end

    def reserve(self, stream, option, *, preview=False):
        tape = option.tape()
        trial = self.e.restart(tape)
        if len(trial) != len(tape) or trial[-1].tobytes() != option.end.tobytes():
            raise RuntimeError("Draft diverged before admission to the playback buffer")
        option.verify(trial)
        if preview:
            stream.preview(tape, trial)
        else:
            stream.reserve(tape)

    def game(self, commit=None):
        current = self.opening()
        if self.e.scheduler and self.e.scheduler.viewer:
            self.e.scheduler.prime(current.tape())
        sent = None
        # With the fast budget, an already solved pressure sequence can
        # cover the rest of the first stock's search. Shorter openings and
        # larger searches keep the usual first-stock buffer.
        if (
            commit
            and current.frame + 123 >= 6 * 60
            and self.budget.variants == 1
            and self.budget.edits == 0
            and self.budget.width * self.budget.batch <= 6 * 640
            and self.e.threads >= 12
        ):
            commit(current.tape())
            sent = current
        for i in range(2 * self.e.match.stocks - 1):
            current = self.stock(current, i)
            if self.e.scheduler:
                self.e.scheduler.accept(current.tape(), final=not min(current.end.p["stocks"]))
            if commit:
                # No changes to a published prefix are permitted.
                commit(current.tape(sent))
                sent = current
            if not min(current.end.p["stocks"]):
                return current
        raise RuntimeError("Game failed to finish")
