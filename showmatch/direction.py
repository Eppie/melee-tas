"""Explore the consequences of different setups before ranking whole stocks."""

from collections import Counter
import hashlib
import time
import numpy as np

import after_throw
import challenges
import comebacks
import continuations
import duels
import editing
import events as ev
import extensions
import foresight
import finishes
import geometry
import initiative
import hitboxes
import interceptions
import orchestra
import partners
import paths
import posture
import reads
import sequences
import shield_shift
import specialties
import tech_chase
import tighten

EXPERIMENTS = (
    "capture",
    "previews",
    "swings",
    "continuations",
    "supplement",
    "extensions",
    "redraft",
    "shift",
    "tilt",
    "trade_timing",
    "roll",
    "choice",
    "outcomes",
    "payoffs",
    "pursuit",
    "avoid",
    "pose",
    "replies",
    "offstage",
    "hitboxes",
    "foresight",
    "challenge",
    "comeback",
    "review",
    "special",
    "delayed",
    "setup",
    "tighten",
    "read",
    "sequences",
)


class Planner(orchestra.Planner):
    measured_recovery = True
    launch_di = True
    same_attack = staticmethod(paths.same_attack)

    @staticmethod
    def distinct(beats):
        return len(editing.actions(beats))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.opportunities = Counter()
        self.plan_count = Counter()
        self.goal = None
        self.cuts = set()
        self.arrival = None
        self.lessons = None

    def opening(self, d):
        """Treat the opening as editable until the first stock works."""
        self.arrival = None
        path = super().opening(d)
        if path is None or path.frame > 135 or not self.picked or "review" in self.omit:
            return path
        # Keep a common prefix through the fly-in. Another draft can change
        # either port's opening without ever rewriting a published frame.
        rows = path.tape()
        if len(rows) <= 78:
            return path
        facts = self.picked.pop()
        self.used[facts["solver"]] -= 1
        self.arrival = (rows[78:], facts)
        return paths.root(d.e, rows[:78])

    def staging(self, d, scene):
        if scene.index or not self.arrival:
            return super().staging(d, scene)
        rows, facts = self.arrival
        self.arrival = None
        path = paths.follow(d.e, scene.start, rows)
        self.proofs[path] = facts
        return [path]

    def simultaneous(self, d, line, proof):
        """Let each fighter try to save their stock against the recorded trade."""
        e = d.e
        start = e.steps
        trials = min(d.budget.finals, 512 if self.fast else 1536)
        records = []
        # Isolate these samples from the main search RNG.
        for k in (0, 1):
            rng = np.random.default_rng([e.match.seed, line.parent.frame + 123, k, 901])
            records.append(finishes.challenge(e, rng, line, k, trials, mutual=True))
        self.spent["mutual"] += e.steps - start
        # A still-airborne survivor is uncertain. Withhold automatic
        # priority when many trials can still get back, without crediting
        # any of those trials as an actual return in the evidence.
        rates = [(r["escapes"] + r["unresolved"]) / r["tested"] for r in records]
        proof["mutual"] = records
        # A genuine gamble still makes sense, as can sacrificing a stock.
        # When either player could easily prevent the whole spectacle,
        # let a better single-stock passage win on its merits.
        common = min(rates) > 0.15 or max(rates) > 0.4
        proof["easy_escape"] = common
        return 65 * max(rates) + 35 * min(rates) + (175 if common else 0)

    def assess(self, d, scene, line, proof, number):
        bonus = 0.0
        if "challenge" not in self.omit:
            scene.start.restore(d.e)
            options = {
                "fast": (31000, 14),
                "broadcast": (57000, 19),
                "standard": (135000, 51),
                "studio": (330000, 108),
            }
            cap, width = options[self.mode]
            result = challenges.check(d.e, line.tape(scene.start), cap=cap, width=width)
            self.spent["challenge"] += result["frames"]
            proof["challenges"] = result
            bonus += challenges.adjust(result)
        if "comeback" not in self.omit:
            scene.start.restore(d.e)
            cap = {"fast": 7500, "broadcast": 12500, "standard": 36500, "studio": 81000}[self.mode]
            report = comebacks.check(d.e, line.tape(scene.start), cap=cap)
            self.spent["comeback"] += report["frames"]
            proof["comebacks"] = report
            bonus += comebacks.value(report)
        if "review" not in self.omit:
            scene.start.restore(d.e)
            report = editing.inspect(
                d.e, line.tape(scene.start), proof, scene=scene, plans=self.evidence(scene, line)
            )
            if "sequences" not in self.omit:
                repeated = sequences.review(scene, line)
                if repeated:
                    report["issues"].extend(repeated)
                    report["issues"].sort(key=lambda r: -r["severity"])
                    report["counts"]["repeat"] = report["counts"].get("repeat", 0) + len(repeated)
                    report["value"] -= min(23.0, 0.91 * sum(x["severity"] for x in repeated))
            if "payoffs" not in self.omit:
                a, b = report["outcomes"]["pursuit"], report["outcomes"]["choice"]
                report["value"] += min(15.0, a + b)
            proof["review"] = report
            bonus += report["value"]
            if self.lessons:
                report["learned"] = self.lessons.value(report["features"])
                bonus += report["learned"]
            self.ledger.append(
                dict(
                    stock=scene.index + 1,
                    draft=number,
                    solver="review",
                    root=scene.start.frame,
                    through=line.frame,
                    review=report,
                    adjustment=round(bonus, 3),
                    goal=self.goal,
                )
            )
        return bonus

    def revision(self, d, scene, end, proof):
        self.goal = None
        if "review" not in proof:
            return
        while data := editing.target(scene, end, proof, self.cuts):
            branch, self.goal = data
            self.cuts.add((branch.frame, self.goal["reason"]))
            stream = d.e.scheduler
            if (
                "tighten" not in self.omit
                and self.goal["reason"] not in ("escape", "finish")
                and (not stream or (not stream.pressure() and branch.frame + 123 >= stream.written))
            ):
                start = d.e.steps
                outcome = tighten.repair(d.e, d.rng, branch, end, self.goal, fast=self.fast)
                self.spent["tighten"] += d.e.steps - start
                if outcome:
                    path, change = outcome
                    self.goal["local"] = change
                    return path
            if self.goal["reason"] == "setup":
                # A local repair failed. Another issue may still have a
                # useful cut without sacrificing the original conversion.
                self.goal = None
                continue
            return branch

    def preserve(self, proof, replacement):
        if "review" not in proof:
            return True
        return editing.preserve(proof, replacement, self.goal)

    def accept(self, d, scene, end):
        self.cuts.clear()
        self.goal = None
        return super().accept(d, scene, end)

    def balance(self, node, o, c, z, val, focus):
        super().balance(node, o, c, z, val, focus)
        if "comeback" not in self.omit:
            comebacks.support(node, o, c, z, focus)
        if "sequences" not in self.omit:
            sequences.adjust(node, o, c, z, val)
        j = node.beat.actor
        if j in (0, 1) and node.beat.kind in ("hit", "grab"):
            k = 1 - j
            pressure = ((z["flags"][:, k] & ev.TRUE) != 0) & (z.dmg[:, k] > 0.1) & (z.dmg[:, j] == 0)
            # Carry the chase forward as long as the player keeps earning
            # the next hit. Age off the encouragement after four hits.
            chain = 0
            for beat in reversed(node.history[-5:]):
                if beat.actor != j or not beat.flags[k] & ev.TRUE:
                    break
                if beat.duration >= 10 and not beat.continuing:
                    chain += 1
            changing = (z.move[:, k] != node.beat.moves[j]) & (z.move[:, k] != 0)
            if node.beat.characters[j] == 10 and node.beat.moves[j] in partners.SPIN:
                changing &= ~np.isin(z.move[:, k], partners.SPIN)
            active = np.maximum(1.0, c - max(node.end.p["hitlag"]))
            lift = (
                z["flags"][:, j] & (ev.NIL | ev.EC | ev.SLIDE | ev.WAVE | ev.PIVOT | ev.LEDGEDASH)
            ) != 0
            pursuit = (z.stride[:, j] > 8.0) | lift
            drive = (1.25 + min(2, chain) * 0.78) * (1.0 if chain < 4 else 0.5)
            val += pressure * changing * pursuit * drive
            # A weak hit is an investment. Pay only an actual, different
            # follow-up, and only if it arrives before a free response.
            recent = 0 < node.beat.damage[k] < 8 and not node.beat.continuing
            partial = pressure & changing & (c <= 34)
            val += partial * (2.45 * recent + 1.3 * (chain > 0) + 0.45)
            val += partial * (z.stride[:, j] >= 6) * np.clip((34 - c) / 8, 0, 1.6)
            # Let a weaker launcher occupy a lane until we know its result.
            soft = (z.dmg[:, k] > 1.1) & (z.dmg[:, k] < 8.0)
            live = soft & changing & (o.p.hitstun[:, -1, k] >= 8) & (c <= 36) & (z.dmg[:, j] == 0)
            # Offset the damage score for a single decision. Let a light hit
            # compete with a launcher, then require a different conversion.
            focus += live * (2.45 + np.minimum(1.8, (8 - z.dmg[:, k]) * 0.34) + 0.55 * pursuit)
            focus -= 0.17 * np.maximum(c - 41, 0)
            val -= 0.125 * np.maximum(c - 47, 0)
            focus += pressure * changing * pursuit * np.maximum(0.0, 2.0 - 0.04 * c)
            total = z.dmg.sum(1)
            val += 0.175 * np.minimum(total, 18.0)
            # Leave room for a launch that actually opens up the stage.
            # Check the chase near mid-flight. Time spent apart by itself
            # never earns credit, and formation time still has its cost.
            at = np.arange(len(c))
            middle = np.minimum(c - 1, (c + int(max(node.end.p["hitlag"]))) // 2)
            mid = o.p[at, middle]
            gap = np.hypot(mid.pos_x[:, 0] - mid.pos_x[:, 1], mid.pos_y[:, 0] - mid.pos_y[:, 1])
            chase = (gap > 29) & (c < 55) & (((z.stride[:, ::-1] >= 10) & (z.dmg > 0)).any(1))
            val += chase * np.minimum(2.65, (gap - 25.0) * 0.16)
            escaped = (z["flags"] & (ev.WALL | ev.SLIDE | ev.METEOR | ev.LEDGE)) != 0
            val += 1.75 * (escaped & (z.dmg[:, ::-1] > 0)).any(1) * (c <= 51)
            val -= 0.116 * np.maximum(0.0, c - 39)
            # Short, mobile actions matter. Reduce a run of low-speed
            # taps even when technically no action was free in between.
            scale = np.minimum(1.75, z.stride.sum(1) / (active + 2.0))
            turns = np.minimum(1.5, 16.0 * z.steps.sum(1) / (active + 3.0))
            val += (total > 0) * (1.15 * (scale - 0.87) + 1.1 * (turns - 0.63))
            val -= pressure * (~pursuit) * (c >= 21) * 1.4
            val -= pressure * (~changing) * (c > 10) * (z.box[:, k] == node.beat.boxes[j]) * 3.35
            # Notice needless inward SDI before a draft is too expensive
            # to undo. Keep contested slides and trips back towards safety.
            if node.end.p[k].hitlag >= 3:
                fed = challenges.helping(node.end.p, o, c, z, k, geometry.layout(node.end).edge)
                val -= 9.0 * fed
        if self.goal and self.goal["cut"] <= node.frame < self.goal["hit"] + 35:
            reason = self.goal["reason"]
            # Only exploration sees the local repair request. A completed
            # replacement gets exactly the same test as the original draft.
            if reason in ("gap", "idle", "dropped"):
                focus += np.clip((33.0 - c) * 0.28, -6.0, 4.0) - 0.7 * z.idle.sum(1)
            if reason == "finish":
                # Reopen the previous threat as well as the launch.
                # Follow a real escape or search for a rapid counter.
                escape = (z["flags"] & (ev.WALL | ev.CEIL | ev.SLIDE | ev.METEOR | ev.TECH)) != 0
                follow = (escape & (z.stride[:, ::-1] > 9) & (z.dmg > 0)).any(1)
                counter = (escape & (z.dmg[:, ::-1] > 0)).any(1)
                focus += (4.7 * follow + 6.0 * counter) * (c < 58)
                if j in (0, 1):
                    focus += 3.3 * (z.dmg[:, j] > 0) * (z.stride[:, 1 - j] > 7) * (c < 40)
            if reason in ("repeat", "flat", "defense"):
                same = (z.move[:, ::-1] == node.beat.moves) & (z.move[:, ::-1] > 0)
                focus -= 4.4 * same.any(1)
                focus += np.minimum(4.0, 0.12 * z.stride.sum(1))
                if reason == "defense":
                    focus += 3.0 * ((z["flags"] & (ev.TECH | ev.SLIDE | ev.WALL | ev.METEOR)) != 0).any(
                        1
                    )

    def begin(self, d, scene):
        super().begin(d, scene)
        scene.group_attacks = True
        scene.time_trades = "trade_timing" not in self.omit
        scene.judge_play = "outcomes" not in self.omit
        self.plan_count.clear()
        self.short_tries = Counter()
        self.short_delay = 0
        self.extra_delay = self.extra_work = 0
        self.extra_count = Counter()
        self.extension_count = self.extension_delay = 0
        self.extra_cap = {"fast": 122000, "broadcast": 305000, "standard": 935000, "studio": 2430000}[
            self.mode
        ]
        self.plan_work = 0
        self.draft_start = d.e.steps
        self.long_work = 0
        self.preview_work = self.next_preview = 0
        self.plan_limit = {
            "fast": 340_000,
            "broadcast": 630_000,
            "standard": 3_300_000,
            "studio": 9_200_000,
        }[self.mode]
        self.preferred = d.rng.random()
        self.next_depth = int(d.rng.integers(0, 4 if scene.index else 2))

    def credit(self, scene, end):
        core = super().credit(scene, end)
        if "sequences" not in self.omit:
            core -= min(22.0, sum(i["severity"] for i in sequences.review(scene, end)))
        moves = [x for x in scene.hits(end) if x.motion and x.kind in editing.CONTACTS]
        grouped = editing.actions(moves)
        beats = [group[0] for group in grouped]
        if len(beats) < 2:
            return core
        if "sequences" not in self.omit:
            windows = [
                (p["from_frame"], p["through"])
                for p in self.evidence(scene, end)
                if "from_frame" in p and "through" in p
            ]
            # No compensation for skipped search steps when the stock is
            # already graded on the actions the players actually performed.
            core += sequences.completion(grouped, [] if scene.judge_play else windows)
        active = max(1, sum(min(94, b.duration) for b in moves))
        harm = sum(sum(b.damage) for b in moves)
        quick = sum(int(b.duration <= 29 and b.moves != a.moves) for a, b in zip(beats, beats[1:]))
        motion = sum(sum(b.motion[1]) for b in moves)
        distance = sum(sum(b.motion[0]) for b in moves)
        repeated = sum(
            b.duration > 10 and not b.after_cancel and (a.moves, a.boxes) == (b.moves, b.boxes)
            for a, b in zip(beats, beats[1:])
        )
        flow = 0.0
        for prior, b in zip(grouped, beats[1:]):
            a = prior[-1]
            j = b.actor
            if j in (0, 1) and j == a.actor and b.flags[1 - j] & ev.TRUE and b.moves != a.moves:
                light = 0 < sum(part.damage[1 - j] for part in prior) < 8.0
                flow += (1.0 + 3.0 * light) * (b.duration <= 40)
        lulls = sum(min(22, max(0, b.duration - 47)) for b in beats[1:])
        if scene.judge_play:
            # One slow approach can be worth it if the attacker commits to
            # the pursuit or the defender actually saves the stock. Extra
            # time before the next contest is otherwise costly, even in a
            # plan that later produces a very fast string.
            for prior, b in zip(grouped, beats[1:]):
                gap = b.frame - prior[-1].frame
                if gap <= 50 or not b.motion:
                    continue
                chased = b.actor in (0, 1) and b.motion[0][b.actor] >= 25
                saved = (b.flags[0] | b.flags[1]) & (ev.WALL | ev.CEIL | ev.METEOR | ev.SLIDE)
                core -= min(14, (0.23 if chased or saved else 0.54) * (gap - 50))
        return (
            core
            + min(flow, 13)
            - 0.295 * lulls
            + min(16.0, (harm * 60 / active - 17.0) * 2.6)
            + min(12.0, (distance / active - 0.87) * 31.0)
            + min(9.0, (motion * 60 / active - 3.0) * 7.0)
            + min(10.0, (quick / len(beats) - 0.32) * 42.0)
            - 5.0 * repeated
        )

    def select(self, d, scene, node, depth, batch):
        if "foresight" in self.omit or depth < self.next_depth:
            return
        if self.plan_limit - self.plan_work < 90_000 or node.frame < -39:
            return
        if self.fast and self.plan_count.total() >= 4:
            return
        p = d.e.last.p[0]
        if min(p.pos_y) < -48 or max(p.percent) > 178 or max(p.hitstun) > 56:
            return
        stage = geometry.layout(node.end)
        if min(abs(p.pos_x)) > stage.edge + 6:
            return
        z = batch[3]
        m = batch[2]
        # Explore a different resolution even when the earlier draft
        # found passes through the same area. Observe the actual batch.
        present = {r["solver"] for r in self.evidence(scene, node)}
        solved = present.intersection(
            ("avoid", "guard", "capture", "read", "offstage", *specialties.ORDERS)
        )
        if len(solved) >= (2 if self.fast else 3):
            return
        hits = ((m >= 4) & (m <= 65) & (z.dmg.max(1) > 3)).sum()
        offered = {}
        if (
            abs(np.diff(p.pos_y)[0]) < 37
            and min(abs(p.pos_x)) < stage.edge - 2
            and (p.on_ground.any() or min(p.speed_y_self) < -0.4)
        ):
            catch = (z["flags"] & ev.GRAB) != 0
            tech = (z["flags"] & (ev.TECH | ev.SLIDE)) != 0
            offered["capture"] = 1.0 + 0.28 * bool(catch.any()) + 0.48 * self.preferred
            # Explore this moment if the batch actually contains a
            # catch on a tech or slide-off, before the window closes.
            if (catch & tech).any():
                offered["capture"] += 0.60
        if hits >= 10:
            offered["avoid"] = 1.0 + 0.45 * (1.0 - self.preferred)
        if hits >= 6 and "setup" not in solved:
            offered["setup"] = 1.05 + 0.22 * (self.preferred > 0.42)
        opportunities = specialties.choose(d.e, specialties.profiles(d.e))
        exposure = min(p.pos_y) < -6 or max(abs(p.pos_x)) > stage.edge + 3
        if exposure:
            offered.clear()
        if hits >= 12 and np.count_nonzero(p.hitstun) == 1 and max(p.hitstun) >= 9:
            opportunity = ((z.stride.max(1) > 15) & (z.dmg.max(1) > 1)).sum()
            if opportunity >= 4:
                offered["read"] = 1.36 + 0.3 * (max(p.hitstun) > 21)
        if opportunities and not solved.intersection(specialties.ORDERS[:-1]):
            offered["special"] = 1.41 + 0.28 * bool((batch[1].h.kind[:, -1] == 2).any())
        priorities = []
        for kind, w in offered.items():
            if kind in solved or (kind == "avoid" and "guard" in solved):
                continue
            if kind in self.omit or self.plan_count[kind] >= (2 if self.fast else 4):
                continue
            prior = self.used[kind] + (self.used["guard"] if kind == "avoid" else 0)
            if kind == "special":
                prior = sum(self.used[name] for name in specialties.ORDERS[:-1]) * 0.55
            if self.variation:
                w += 0.24 * self.variation.freshness(kind)
            w -= 0.38 * prior + 0.4 * self.plan_count[kind]
            if w > 0.0:
                priorities.append((w + d.rng.uniform(-0.24, 0.24), kind))
        if priorities:
            return max(priorities)[1]

    def extend_combo(self, d, scene, node, depth, batch):
        """Spend a separate allowance on a few early launches, if they can continue."""
        if (
            depth < self.extension_delay
            or self.extension_count
            >= {"fast": 1, "broadcast": 2, "standard": 4, "studio": 7}[self.mode]
            or self.omit.intersection({"extensions", "setup", "foresight"})
            or node.beat.kind != "hit"
            or node.beat.actor not in (0, 1)
            or (d.e.scheduler and d.e.scheduler.pressure())
        ):
            return []
        see = extensions.seeds(d.e, batch, 4 if self.fast else 7)
        if not see:
            return []
        # A separate RNG means an unsuccessful try cannot perturb the
        # ordinary search. Do not crowd out a new interaction or a recovery.
        self.extension_count += 1
        self.extension_delay = depth + 2
        try:
            return self.plans(d, scene, node, depth, batch, "extensions", seeds=see)
        finally:
            node.restore(d.e)

    def supplement(self, d, node, depth, batch, primary):
        """Look for a particular consequence without taking ordinary proposal slots.

        The search through the standard choices has already finished. Use
        a different random stream, limit and retry clock for the extra work.
        """
        if (
            node.frame < -39
            or self.omit.intersection({"foresight", "supplement"})
            or depth < self.extra_delay
            or self.extra_work + 60000 > self.extra_cap
            or self.extra_count.total() >= (4 if self.fast else 9)
        ):
            return
        if d.e.scheduler and d.e.scheduler.pressure():
            return
        _, t, m, z = batch
        actors = d.e.last.p[0]
        if min(actors.pos_y) < -35 or max(actors.hitstun) > 50 or max(actors.percent) > 180:
            return

        def ready(job, parent=None):
            return (
                job not in self.omit
                and parent not in self.omit
                and self.extra_count[job] < (2 if self.fast else 3)
            )

        if ready("roll", "read") and tech_chase.targets(batch, 1):
            return "roll"
        contact = (t.h.kind[:, -1].sum(1) == 1) & (m >= 4) & (m <= 57)
        if contact.sum() < 6:
            return
        if ready("offstage") and max(abs(actors.pos_x)) > duels.edge(d.e) - 46:
            if interceptions.launches(duels.edge(d.e), batch) is not None:
                return "offstage"
        if (
            ready("delayed", "special")
            and (primary == "special" or (t.h.kind[:, -1] == 2).any())
            and specialties.can_delay(d.e)
        ):
            return "delayed"
        candidates = []
        if ready("hitboxes", "setup"):
            candidates.append("hitboxes")
        if ready("pose", "avoid") and primary != "avoid":
            candidates.append("pose")
        if candidates:
            return min(
                candidates, key=lambda k: (self.extra_count[k], (k == "pose") ^ (self.preferred < 0.5))
            )

    def alternatives(self, e, rng, batch, kind, work, width):
        """Develop the best counter from several near misses, using the same total allowance."""
        if kind == "roll":
            return tech_chase.seek(e, rng, batch, work, fast=self.fast, width=width)
        if kind == "offstage":
            return interceptions.seek(duels.edge(e), batch, width)
        if kind == "delayed":
            return specialties.late(e, rng, work, batch, specialties.profiles(e), fast=self.fast)
        search = posture.seek if kind == "pose" else hitboxes.seek
        found = search(e, batch, work, width=4 if self.fast else 7, fast=self.fast)
        if kind == "pose":
            found = self.guards(e, batch, work, found)
        if "replies" in self.omit:
            return found[:width]
        added = foresight.first_reply(e, rng, found, work, fast=self.fast, width=width) if found else []
        work.note("reply", kind=kind, cost=work.used, starts=len(found), found=len(added))
        return added

    def guards(self, e, batch, work, found):
        if "tilt" in self.omit:
            return found
        before = work.used
        opportunity = shield_shift.angle(e, batch, work, fast=self.fast)
        work.note("tilt", cost=work.used - before, found=bool(opportunity))
        return [opportunity, *found] if opportunity is not None else found

    def look_through(self, d, scene, depth, parents, candidates, live):
        """Give a dropped contest one chance to convert before cutting it."""
        if (
            not parents
            or depth < self.short_delay
            or self.omit.intersection({"continuations", "foresight"})
        ):
            return []
        if d.e.scheduler and d.e.scheduler.pressure():
            return []
        limit = {"fast": 1, "broadcast": 3, "standard": 5, "studio": 7}[self.mode]
        if self.short_tries.total() >= limit:
            return []
        opportunity = continuations.select(candidates, parents, live, self.short_tries, self.omit)
        if opportunity is None:
            return []
        node = opportunity.parent
        self.short_tries[opportunity.beat.kind] += 1
        self.short_delay = depth + 2
        node.restore(d.e)
        return self.plans(d, scene, node, depth, None, "continuation", opportunity=opportunity)

    def plans(self, d, scene, node, depth, batch, kind, *, opportunity=None, seeds=None):
        e = d.e
        before = e.attempts
        roll = e.roll_ns
        begin = time.monotonic()
        cap = min(
            self.plan_limit - self.plan_work,
            277_000 if self.fast else 1_180_000 if self.mode == "standard" else 2_400_000,
        )
        width = {"fast": 3, "broadcast": 4, "standard": 6, "studio": 9}[self.mode]
        levels = {"fast": 4, "broadcast": 5, "standard": 7, "studio": 9}[self.mode]
        rng = d.rng
        extra = kind in ("hitboxes", "offstage", "pose", "delayed", "roll")
        if extra:
            cap = min(self.extra_cap - self.extra_work, 165000 if self.fast else 510000)
            width = min(width, 5)
            levels = min(levels, 4 if self.fast else 6)
            rng = np.random.Generator(d.rng.bit_generator.jumped(11))
        if opportunity is not None:
            cap = {"fast": 82000, "broadcast": 125000, "standard": 335000, "studio": 570000}[self.mode]
            width = min(width, 4 if self.fast else 5)
            levels = min(levels, 3 if self.fast else 5)
            # A failed trial must leave the ordinary proposals untouched.
            rng = np.random.Generator(d.rng.bit_generator.jumped(19))
        if seeds is not None:
            cap = {"fast": 86000, "broadcast": 145000, "standard": 410000, "studio": 773000}[self.mode]
            levels = 5 if self.fast else 8
            width = min(width, 7)
            rng = np.random.Generator(d.rng.bit_generator.jumped(23))
        work = duels.Budget(e, cap)
        if seeds is not None:
            starts = seeds
        elif opportunity is not None:
            starts = continuations.pursue(
                e,
                rng,
                opportunity.pads,
                opportunity.beat.kind,
                work,
                fast=self.fast,
                counter="capture" not in self.omit,
                shift="shift" not in self.omit,
            )
        elif kind == "read":
            starts = reads.launch(e, d.rng, batch, work, width=width, fast=self.fast)
        elif kind == "special":
            starts = specialties.starts(e, rng, work, batch, width=width, fast=self.fast)
        elif extra:
            starts = self.alternatives(e, rng, batch, kind, work, width)
        elif kind == "setup":
            found = specialties.select(e, batch, specialties.profiles(e), width * 2, generic=True)
            starts = initiative.spread(
                [q for q in found if q.family == "setup"],
                width,
                lambda q: (q.actor, q.evidence["starter"]),
            )
        elif kind == "capture":
            starts = initiative.grab(
                e,
                d.rng,
                work,
                width=width,
                batch=batch,
                fast=self.fast,
                choice="choice" not in self.omit,
            )
        elif kind == "avoid":
            starts = initiative.deny(e, d.rng, batch, work, width=width, fast=self.fast)
            starts = self.guards(e, batch, work, starts)[:width]
            if "capture" not in self.omit:
                answers = initiative.after_block(
                    e, d.rng, starts, work, fast=self.fast, shift="shift" not in self.omit
                )
                if answers:
                    starts = [answers[0], *starts[: width - 1]]
            if "pose" not in self.omit:
                mark = work.used
                poses = posture.seek(e, batch, work, width=1 if self.fast else 2, fast=self.fast)
                work.note("pose", cost=work.used - mark, found=len(poses))
                # Retain at least the first ordinary evasion or counter-grab.
                starts = (starts[:1] + poses + starts[1:])[:width]
        else:
            raise ValueError(kind)
        initial_cost = work.used
        if kind in ("capture", "avoid", "continuation") and not self.omit.intersection(
            {"pursuit", "read"}
        ):
            starts = after_throw.develop(e, rng, starts, work, fast=self.fast, width=width)
        pursuit = work.used - initial_cost
        log = []
        routes = foresight.follow(
            e, rng, starts, work, fast=self.fast, width=width, layers=levels, log=log
        )
        if extra:
            self.extra_work += work.used
            self.extra_count[kind] += 1
            self.extra_delay = depth + (3 if routes else 1)
        elif opportunity is None and seeds is None:
            self.plan_work += work.used
            self.plan_count[kind] += 1
            self.next_depth = depth + (int(d.rng.integers(3, 7)) if routes else 1)
        self.spent[kind] += work.used
        self.opportunities[kind] += len(starts)
        record = dict(
            stock=scene.index + 1,
            root=node.frame,
            solver=kind,
            depth=depth,
            frames=work.used,
            seconds=round(time.monotonic() - begin, 6),
            found=len(routes),
            starts=len(starts),
            probes=work.log,
            hitbox_pairs=sum("stronger" in a.evidence for a in starts),
            delayed=sum("delayed" in a.evidence for a in starts),
            tilt_choices=sum(
                "tilt" in a.evidence or "tilt" in a.evidence.get("shield", {}) for a in starts
            ),
            pose_choices=sum("pose" in a.evidence for a in starts),
            shield_choices=sum("shield_choice" in a.evidence for a in starts),
            shifted=sum("action" in a.evidence.get("shield_shift", {}) for a in starts),
            after_throw=dict(frames=pursuit, paired=sum("pursuit" in a.evidence for a in starts)),
            stages=log,
            proposed=[],
        )
        if opportunity is not None:
            record["unfinished"] = opportunity.beat.kind
            record["until"] = opportunity.frame
        self.ledger.append(record)
        if d.tree:
            group = d.tree.batch(
                node,
                kind,
                scene.theme,
                work.used,
                e.attempts - before,
                depth,
                len(routes),
                (e.roll_ns - roll) * 1.0e-9,
            )
        pool = []
        for route in routes:
            if len(pool) >= 2:
                break
            if opportunity is not None:
                if not np.array_equal(route.rows[: len(opportunity.pads)], opportunity.pads):
                    raise ValueError("Lost the shortlisted contact")
                route.proof["continued"] = dict(
                    kind=opportunity.beat.kind,
                    frame=opportunity.frame,
                    inputs=hashlib.sha256(opportunity.pads).hexdigest(),
                )
            line = paths.follow(e, node, route.rows)
            beats = line.history[len(node.history) :]
            if (
                line.beat.kind not in ("hit", "trade")
                or line.frame != route.proof["last"]
                or any(any(b.losses) for b in beats)
                or max(b.duration for b in beats) > 98
            ):
                continue
            facts = route.proof
            independent = len(editing.actions(beats))
            gain = 4.5 + 1.65 * independent + 0.43 * route.value
            # A proposal has skipped several beam depths. Compare it
            # against a quick, progressing exchange over that time.
            delay = max(0, len(route.rows) - 32 * independent)
            gain -= 0.18 * delay + 4.2 * max(0, facts["turns"] - 2)
            # Require an earned landing or a fast change of initiative.
            # A tech towards open ground can be worth chasing even
            # when neither decision meets the short time threshold.
            answered = bool(
                {
                    "pursuit",
                    "shield_choice",
                    "hitboxes",
                    "drift",
                    "carry",
                    "offstage",
                    "pose",
                    "delayed",
                    "tilt",
                }.intersection(facts)
                or "miss_until" in facts.get("shield_shift", {})
                or facts["origin"] == "read"
            )
            if facts["extensions"] == 0 and not (facts["quick"] or answered):
                continue
            span = len(route.rows)
            speed = sum(sum(b.motion[0]) for b in beats if b.motion) / span
            motion = sum(sum(b.motion[1]) for b in beats if b.motion) / span
            damage = sum(sum(b.damage) for b in beats) / span
            speedy = independent * 33 >= span and damage >= 0.27
            active = (speed >= 0.8 and motion >= 0.039) or speed >= 1.18
            if not (
                speedy
                or active
                or route.reason in ("reflection", "partner")
                or (answered and damage >= 0.22 and speed >= 0.70)
            ):
                continue
            if (
                route.reason == "setup"
                and not {"hitboxes", "drift", "carry"}.intersection(facts)
                and not ((speedy or active) and facts["longest"] >= 2 and facts["quick"] >= 1)
            ):
                continue
            gain += (
                4.0 * min(1.5, speed) + 3.0 * min(1.35, motion * 16.0) + 4.0 * min(1.25, damage * 3.0)
            )
            # A long plan may get a single protected lane, but it must
            # not consume every slot by skipping several beam depths.
            longest_gap = max(b.duration for b in beats)
            gain = min(34, gain)
            gain -= 0.42 * max(0, longest_gap - 43) + 0.06 * delay
            gain += min(9, 2.7 * facts["longest"] + 1.85 * facts["relays"])
            # A third hit requires the initiator to act again. Let a fast
            # chase compete with short strings even if the setup did no damage.
            paid = sum(
                1
                for r in facts["replies"]
                if not r["tick"]
                and r["true"]
                and not r["trade"]
                and (r["chase"] or r["movement"] or r["travel"] >= 8)
            )
            gain += min(8.0, 2.7 * paid + 1.75 * min(paid, facts["quick"]))
            if gain < 9:
                continue
            if self.variation:
                gain -= self.variation.penalty(line.history)
            # Compare different amounts of *completed* play rather than
            # counting minor variations and each tick of a single attack.
            line.score = node.score + gain
            self.proofs[line] = dict(
                solver=route.reason, from_frame=node.frame, through=line.frame, **facts
            )
            record["proposed"].append(line.frame)
            record.setdefault("alternatives", []).append(
                dict(
                    through=line.frame,
                    choice=facts.get("shield_choice", {}).get("frame"),
                    shift=facts.get("shield_shift", {}).get("miss_until"),
                    tilt=facts.get("shield", facts).get("tilt", {}).get("frame"),
                    pose=facts.get("pose", {}).get("start"),
                    delayed=facts.get("delayed", {}).get("first"),
                    hitboxes=facts.get("hitboxes", {}).get("frame"),
                    offstage=facts.get("offstage", {}).get("hit"),
                    tech_roll=facts.get("tech_roll", {}).get("frame"),
                    drift=facts.get("drift", {}).get("frame"),
                    carry=len(facts.get("carry", {}).get("catches", [])),
                    pursuit=facts.get("pursuit", {}).get("contact"),
                    actions=independent,
                    origin=facts["origin"],
                )
            )
            if d.tree:
                d.tree.proposal(group, line, line.score)
            pool.append((line.score, line))
        self.long_work += work.used
        return pool

    def previews(self, d, scene, node, depth, batch):
        """Get ordinary follow-ups into contention before longer searches."""
        import ahead

        e = d.e
        if (
            not self.fast
            or e.scheduler is None
            or depth < self.next_preview
            or self.preview_work >= 150_000
            or node.frame < -39
            or "previews" in self.omit
        ):
            return
        started, ns, samples = e.steps, e.roll_ns, e.attempts
        offers = []
        for reply in ahead.preview(d, scene, node, depth, batch, self.balance):
            offers.append(reply)
            yield reply
        used = e.steps - started
        self.preview_work += used
        self.spent["previews"] += used
        self.next_preview = depth + (3 if offers else 1)
        if used:
            self.ledger.append(
                dict(
                    stock=scene.index + 1,
                    root=node.frame,
                    solver="previews",
                    depth=depth,
                    frames=used,
                    proposed=[line.frame for _, line in offers],
                    prefixes=[hashlib.sha256(line.tape()).hexdigest() for _, line in offers],
                )
            )
            if d.tree:
                group = d.tree.batch(
                    node,
                    "previews",
                    scene.theme,
                    used,
                    e.attempts - samples,
                    depth,
                    len(offers),
                    (e.roll_ns - ns) * 1e-9,
                )
                for score, line in offers:
                    d.tree.proposal(group, line, score)

    def room(self, e):
        """Leave time to get ordinary continuations into contention.

        In a timed draft, earn one frame of longer search per six
        other frames. Let a job that has started finish within its
        normal cap and account for the excess before the next one.
        """
        if not self.fast or e.scheduler is None:
            return True
        normal = e.steps - self.draft_start - self.long_work
        return normal >= 6 * (self.long_work + 40_000)

    def extend(self, d, scene, node, depth, pads, t, m, z, *, first=True, corner=False):
        batch = (pads, t, m, z)
        # Expose a finished continuation before the next optional job can
        # run out of time. The caller still checks and ranks every offer.
        if first:
            yield from self.previews(d, scene, node, depth, batch)
        if first and self.room(d.e):
            kind = self.select(d, scene, node, depth, batch)
            if kind:
                yield from self.plans(d, scene, node, depth, batch, kind)
                node.restore(d.e)
            other = self.supplement(d, node, depth, batch, kind) if self.room(d.e) else None
            if other:
                yield from self.plans(d, scene, node, depth, batch, other)
                node.restore(d.e)
            if self.room(d.e):
                yield from self.extend_combo(d, scene, node, depth, batch)
        yield from super().extend(d, scene, node, depth, *batch, first=first, corner=corner)
