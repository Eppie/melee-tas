"""Optional longer-range exchange search for the singles stock director.

The ordinary contact beam remains available. Extensions compete with it at
real contact boundaries, and are forgotten if the stock they led to lost.
"""

from collections import Counter
import json
import time
import numpy as np

import contests
import counters
import cliffwork
import crossings
import decisions
import duels
import feints
import kicks
import events
import paths
import platforms
import scrambles
import strings
import variety
import volleys
import walls
import gauntlet
import terrain
import geometry
import pursuit
import boundaries
import arrivals
import respawn


class Planner:
    measured_recovery = False

    def __init__(self, mode, *, model=None, omit=(), patterns=None):
        self.mode = mode
        self.omit = frozenset(omit)
        self.fast = mode in ("fast", "broadcast")
        self.model = model
        self.patterns = patterns
        self.variation = None
        self.used = Counter()
        self.proofs = {}
        self.spent = Counter()
        self.ledger = []
        self.picked = []
        self.continuations = {}

    def opening(self, d):
        if "opening" in self.omit or d.budget.start_style != "auto" or not d.budget.opening:
            return None
        style = self.variation.open if self.variation else "contest"
        if style == "free":
            return None
        if (
            style == "contest"
            and d.e.match.chars == (2, 18)
            and d.e.match.stage == "FOUNTAIN_OF_DREAMS"
        ):
            # Let the director seek its shield-break or aerial pressure line.
            return None
        if (
            style == "contest"
            and set(d.e.match.chars) == {14, 25}
            and d.e.match.stage == "POKEMON_STADIUM"
        ):
            first = self.platform_start(d)
            if first is not None:
                return first
        before = d.e.steps
        picked = arrivals.opening(d.e, d.rng, self.variation, fast=self.fast, omit=self.omit)
        self.spent["opening"] += d.e.steps - before
        if not picked:
            return None
        first = paths.root(d.e, picked.rows)
        facts = dict(solver=picked.reason, through=first.frame, **picked.proof)
        self.picked.append(facts)
        self.used[picked.reason] += 1
        d.log("Arrival", facts)
        return first

    def platform_start(self, d):
        start = d.e.steps
        # Solve the approach from the countdown, then insist on a payoff.
        choices = contests.opening(d.e, d.rng, n=1536 if self.fast else 4096)
        choices = [c for c in choices if c.reason not in self.omit]
        d.e.reset()
        # Let each real defense and approach compete for a reply before
        # variations on the single highest scoring contact fill the beam.
        diverse = {}
        for route in choices:
            key = (route.reason, route.proof.get("incoming"))
            diverse.setdefault(key, route)
        first = list(diverse.values())
        choices = first + [o for o in choices if all(o is not item for item in first)]
        resolved = contests.convert(
            d.e, d.rng, choices, n=256 if self.fast else 640, width=6 if self.fast else 12
        )
        self.spent["opening"] += d.e.steps - start
        if not resolved:
            return None
        # Prefer an aggressive approach when equally well converted.
        quick = []
        for route in resolved:
            t = d.e.restart(route.rows)
            y = d.e.match.chars.index(14)
            g = 1 - y
            p = t.p[:, g]
            horizontal = (
                (p.action_id[1:] == 43)
                & np.isin(p.action_id[:-1], [27, 28, 236])
                & (np.abs(route.rows.main_x[1:, g]) == 80)
                & (route.rows.main_y[1:, g] == 0)
            )
            edge = (p.action_id[:-1] == 43) & (p.action_id[1:] == 29)
            if edge.any():
                route.value += 2.2
                route.proof["slip"] = int(t.frame[1:][edge][0])
            if horizontal.any():
                route.value += 1.1
                route.proof["horizontal"] = int(t.frame[1:][horizontal][0])
            a = t.p[-1, y]
            # A late aerial can land, slide off or cover an immediate
            # counter. Look ahead before favoring higher initial damage.
            low = a.pos_y < 8 and a.speed_y_self < 0
            if low:
                route.value += 1.85
            if route.proof["reply"] != 65:
                route.value += 1.0
            if events.trigger_audit(t)["missing"]:
                route.value = -np.inf
            route.value += float(d.rng.uniform(0, 3.7))
            if self.variation and self.variation.prior:
                from variety import contacts

                route.value -= 2.7 * self.variation.opener_cost(
                    contacts(paths.root(d.e, route.rows).history)
                )
            if low and len(route.rows) < 153 and p.pos_y[-1] < 9 and np.isfinite(route.value):
                quick.append(route)
        # Try different continuations in the countdown. A response can
        # also arise naturally much later in the game.
        split = None
        if "split" not in self.omit and quick and d.rng.random() < 0.52:
            before = d.e.steps
            for route in sorted(quick, key=lambda r: -r.value)[: (2 if self.fast else 4)]:
                d.e.restart(route.rows)
                opts = kicks.split(
                    d.e, d.rng, cap=230_000 if self.fast else 480_000, n=768 if self.fast else 2048
                )
                if opts:
                    follow = max(
                        opts, key=lambda o: o.value + 1.7 * (o.proof["reply"] != route.proof["reply"])
                    )
                    if len(follow.rows) < 73:
                        split = route, follow
                        break
            self.spent["split"] += d.e.steps - before
        best = max(resolved, key=lambda opt: opt.value)
        if split:
            best = split[0]
        if not np.isfinite(best.value):
            return None
        first = paths.root(d.e, best.rows)
        facts = dict(solver=best.reason, **best.proof)
        self.picked.append(facts)
        self.used[best.reason] += 1
        d.log("Countdown", facts)
        if split:
            answer = split[1]
            facts = dict(solver="split", from_frame=first.frame, **answer.proof)
            first = paths.follow(d.e, first, answer.rows)
            facts["through"] = first.frame
            self.picked.append(facts)
            self.used["split"] += 1
            d.log("Double kick", facts)
        return first

    def begin(self, d, scene):
        self.tried = Counter()
        self.work = 0
        self.corner_work = 0
        # A transformation can begin many decisions into a stock. Reserve
        # a bounded search for that short window even after spending the
        # ordinary technique budget. This still goes through the live clock.
        self.terrain_left = 420_000 if self.fast else 2_300_000
        self.limit = 1_500_000 if self.fast else 9_000_000 if self.mode == "standard" else 35_000_000
        self.started = time.monotonic()
        self.reached = Counter()

    def staging(self, d, scene):
        """Use the fighters' shared protection to contest space."""
        if scene.start.beat.kind != "double":
            return []
        routes = []
        if geometry.layout(scene.start.end).platform_ends and (
            not self.variation or self.variation.contest_platform
        ):
            routes = self.platform_return(d, scene)
        if (
            not self.variation
            or (not routes and self.variation.return_style == "duel")
            or "respawn" in self.omit
        ):
            return routes
        scene.start.restore(d.e)
        before = d.e.steps
        lines, ns = d.e.attempts, d.e.roll_ns
        options = respawn.approach(
            d.e,
            d.rng,
            style=self.variation.return_style,
            n=640 if self.fast else 1152,
            width=5,
            cap=235000 if self.fast else 420000,
        )
        spent = d.e.steps - before
        self.spent["respawn"] += spent
        self.ledger.append(
            dict(
                stock=scene.index + 1,
                root=scene.start.frame,
                solver="respawn",
                frames=spent,
                found=len(options),
            )
        )
        if d.tree:
            batch = d.tree.batch(
                scene.start,
                "respawn",
                scene.theme,
                spent,
                d.e.attempts - lines,
                0,
                len(options),
                (d.e.roll_ns - ns) * 1e-9,
            )
        live = []
        for option in options:
            entry = paths.follow(d.e, scene.start, option.rows)
            if entry.beat.kind not in ("hit", "trade"):
                continue
            if entry.frame != option.proof["hit"] or tuple(option.proof["moves"]) != entry.beat.moves:
                continue
            self.proofs[entry] = dict(
                solver="respawn", from_frame=scene.start.frame, through=entry.frame, **option.proof
            )
            entry.score += min(10.0, option.value * 0.33)
            if d.tree:
                d.tree.proposal(batch, entry, entry.score)
            live.append(entry)
        # Compete with ordinary first-frame contacts. A long platform
        # exchange can lose as soon as its pursuit goes nowhere.
        return routes + live[:2] if routes else live

    def platform_return(self, d, scene):
        """Try a lip contest before reverting to normal movement."""
        if (
            "platform" in self.omit
            or scene.start.beat.kind != "double"
            or any(len(f.get("cycles", [])) >= 3 for f in self.picked)
            or self.continuations.get(scene.start, 0) >= 2
        ):
            return []
        self.continuations[scene.start] = self.continuations.get(scene.start, 0) + 1
        scene.start.restore(d.e)
        before = d.e.steps
        base_lines, base_roll = d.e.attempts, d.e.roll_ns
        routes = crossings.contested_platform(
            d.e,
            d.rng,
            n=864 if self.fast else 2048,
            max_steps=1_350_000 if self.fast else 6_000_000,
            width=4 if self.fast else 8,
            cycles=384 if self.fast else 896,
        )
        spent = d.e.steps - before
        self.spent["platform"] += spent
        self.ledger.append(
            dict(
                stock=scene.index + 1,
                root=scene.start.frame,
                solver="platform",
                frames=spent,
                found=len(routes),
            )
        )
        if d.tree:
            batch = d.tree.batch(
                scene.start,
                "platform",
                scene.theme,
                spent,
                d.e.attempts - base_lines,
                0,
                len(routes),
                (d.e.roll_ns - base_roll) * 1e-9,
            )
        viable = []
        used = set()
        for option in routes:
            key = (len(option.proof["cycles"]), tuple(option.proof["response"]))
            if key in used:
                continue
            used.add(key)
            next_path = paths.follow(d.e, scene.start, option.rows)
            if (
                next_path.beat.kind not in ("hit", "trade")
                or next_path.frame != option.proof["exit_hit"]
            ):
                continue
            facts = dict(
                solver="platform", from_frame=scene.start.frame, through=next_path.frame, **option.proof
            )
            self.proofs[next_path] = facts
            next_path.score += min(8, option.proof["chased"] * 0.23) + min(4, key[0])
            if d.tree:
                d.tree.proposal(batch, next_path, next_path.score)
            viable.append(next_path)
        return viable[:4]

    def balance(self, node, o, c, z, val, focus):
        """Give an earned chase room to beat an assisted stationary hit."""
        if self.variation:
            self.variation.discourage_repeat(node, z, val)
        # Prices apply to the actual beam candidates. Measure displacement
        # between the release from the *last* hit and the incoming attack.
        rows = np.arange(len(c))
        at = np.maximum(0, c - 2)
        # An earned follow-up should stay urgent during its approach.
        # Compare distance and footwork with the active time they cost.
        # Capping prevents long run-ups or repeated turns farming credit.
        drive = z.stride.sum(1)
        changes = z.steps.sum(1)
        active = np.maximum(1.0, c - max(node.end.p["hitlag"]))
        reach = np.minimum(drive / (active + 2.0), 1.75)
        turns = np.minimum(17.0 * changes / (active + 3.0), 1.65)
        moving = (drive > 4) | (z.takeoff.sum(1) > 0)
        real = (z.dmg.sum(1) > 0) | ((z["flags"] & (events.PS | events.CLANK | events.GRAB)) != 0).any(
            1
        )
        # A wide chase should look different from two aerials traded
        # standing over the same spot. Check mobility on both controllers.
        val += real * (4.2 * (reach - 0.82) + 1.85 * (turns - 0.6) * moving)
        partner = np.minimum(z.stride[:, 0], z.stride[:, 1])
        val += real * np.minimum(2.5, partner * 0.18)
        val -= np.minimum(5, np.maximum(c - 47, 0) * 0.11) * (drive < 0.98 * active)
        val -= 0.14 * np.maximum(0, z.still.sum(1) - 9) + 0.026 * z.floor_move.sum(1)
        val += (real & (c <= 24)) * np.minimum(3.0, (25 - c) * 0.16)
        # Speed has a different effect in a run of quick, changing hits
        # than in an isolated trade or many ticks of one move. Count
        # independent decisions instead of paying for raw hit count.
        if node.beat.kind in ("hit", "trade", "grab", "parry", "clash"):
            fresh = np.zeros(len(c), bool)
            for j in (0, 1):
                moves = z.move[:, 1 - j]
                jab = (moves == 44) | (moves == 45) | (moves == 46)
                prev = node.history[-7:]
                repeats = sum(44 <= b.moves[j] <= 46 for b in prev)
                total = sum(44 <= b.moves[j] <= 46 for b in node.history)
                # Two taps of a jab may lead into a chase. Six taps in
                # place should never displace the chase from the beam.
                val -= jab * (0.7 + min(5, total * 0.8) + 1.5 * repeats)
                jab_string = jab & (repeats >= 2)
                val -= jab_string * 14.0
                fresh |= (z.dmg[:, 1 - j] > 0) & (moves != node.beat.moves[j]) & (~jab | (repeats < 2))
            defense = (
                (
                    z["flags"]
                    & (
                        events.EC
                        | events.WALL
                        | events.CEIL
                        | events.METEOR
                        | events.SLIDE
                        | events.PS
                        | events.LEDGE
                    )
                )
                != 0
            ).any(1)
            true = ((z["flags"] & events.TRUE) != 0).any(1)
            quick = np.minimum(1.0, np.maximum(0.0, (42.0 - c) / 16.0))
            # Prioritize the second and third different follow-up.
            rapid = 0
            for a, b in zip(node.history[-2::-1], node.history[::-1]):
                if b.duration > 33 or b.kind not in ("hit", "trade", "parry", "clash", "grab"):
                    break
                if b.moves != a.moves:
                    rapid += 1
                if rapid == 2:
                    break
            active_link = real & (fresh | defense) & (moving | true | defense)
            val += active_link * quick * (6.4 + rapid * 1.25 + 2.0 * true)
            val += fresh * true * (2.2 + 1.35 * moving)
            val -= np.clip((c - 42) * 0.136, 0.0, 5.5) * (~defense)
            history = [
                b for b in node.history[-4:] if b.motion and b.kind in ("hit", "trade", "grab", "parry")
            ]
            behind = sum(b.duration - sum(b.motion[0]) for b in history)
            ground = sum(max(0, sum(b.motion[3]) - 9) for b in history)
            # Reopen the stage after close quarters, especially if both
            # have been using grounded attacks for several exchanges.
            if behind > 24 or ground > 32:
                bias = min(1.25, 0.25 + 0.009 * max(0, behind) + 0.014 * ground)
                val += bias * (2.1 * (reach - 0.95) + np.minimum(2.4, drive * 0.048)) * real
                val -= bias * 0.076 * z.floor_move.sum(1)
        for g in range(2):
            land = z.jump_land[:, g]
            action = (z.dmg[:, 1 - g] > 0) | (
                (z["flags"][:, 1 - g] & (events.PS | events.GRAB | events.CLANK)) != 0
            )
            p = o.p[:, -1, g]
            # Keep an aerial converting just above a landing even when
            # the late hit is weaker. Remove the temporary preference
            # from its score once we see the actual follow-up.
            feet = geometry.below(o[:, -1], p.pos_x, p.pos_y, allow=3, stage=geometry.layout(node.end))
            low = (p.pos_y - feet < 5) & (p.pos_y - feet > -3) & (p.speed_y_self < -0.3)
            close = (
                (abs(p.pos_x) < geometry.layout(node.end).edge + 1)
                & low
                & (p.action_id >= 65)
                & (p.action_id <= 69)
            )
            focus += 3.2 * action * close
            val += np.where(action & (land > 2.0) & (c < 63), 3.8 + 1.1 * (c <= 35), 0.0)
            val += np.where(action & (land > 2.0) & (z.stride[:, g] > 16), 2.5, 0.0)
        # Once a below-stage rally is established, protect the counter
        # that reaches a new part of the stage. Do not pay for taking a
        # less defensible route into a wall, or for simply neglecting to tech.
        recent = 0
        for b in reversed(node.history[-6:]):
            if any(b.losses):
                break
            recent += bool((b.flags[0] | b.flags[1]) & (events.WALL | events.CEIL))
        if recent >= 2:
            stage = geometry.layout(node.end)
            xy = o.p[:, -1]
            returns = (abs(xy.pos_x) < stage.edge - 4) & (xy.pos_y >= -0.3)
            onstage = returns.sum(1)
            rise = xy.pos_y.min(1) - min(node.beat.y)
            width = np.abs(xy.pos_x.mean(1)) - abs(sum(node.beat.x) * 0.5)
            # Keep the exit from the scramble on a short clock.
            recover = ((z["flags"] & events.LEDGE) != 0).any(1)
            escape = (
                1.35 * onstage
                + 0.105 * np.clip(rise, -8, 20)
                + 0.111 * np.clip(-width, -6, 24)
                + 1.55 * recover
            )
            focus += real * escape * (c < 59) * min(1.7, 0.42 * recent)
        # A reversal of an aerial or a blocked approach should go somewhere.
        if node.beat.kind in ("clash", "parry"):
            val += (z.dmg.sum(1) > 0) * np.clip((39 - c) * 0.13, -2.0, 3.0)
        for j in (0, 1):
            k = 1 - j
            start = node.end.p[j]
            if not start.hitlag and not start.hitstun:
                continue
            x0 = start.pos_x
            a0 = node.end.p[k].pos_x
            sign = np.sign(a0 - x0)
            closing = sign * (o.p.pos_x[rows, at, j] - x0)
            moved = np.abs(o.p.pos_x[rows, at, k] - a0)
            hurt = z.dmg[:, j] > 0
            defense = (
                z["flags"][:, j] & (events.TECH | events.METEOR | events.WALL | events.SLIDE)
            ) != 0
            early = o.p.pos_x[rows, np.minimum(at, max(0, int(start.hitlag) - 1)), j]
            fed = ((early - x0) * sign > 6) & (closing > 5) & (moved < 5) & (abs(x0) < 70) & ~defense
            val -= hurt * fed * 6.0
            val += hurt * (closing < -5) * np.minimum(moved * 0.17, 3.1)
            val += (z.dmg[:, k] > 0) * defense * 1.2
            trapped = bool(node.beat.actor == k and node.beat.duration > 14)
            if trapped:
                still = (moved < 4) & (z.stride[:, k] < 6) & (c > 18)
                val -= hurt * still * (2.8 + 2.2 * (z.floor_move[:, k] > 10))
                val += hurt * (moved > 8) * np.minimum(z.stride[:, k] * 0.06, 2.0)
        # Armor is only a promise until Yoshi makes something of the hit.
        for j in (0, 1):
            if node.beat.characters[j] == 14:
                p = o.p[:, -1, j]
                armor = (z.dmg[:, j] > 0) & np.isin(p.action_id, [27, 28]) & (p.hitstun == 0)
                focus += 1.5 * armor

    def candidates(self, d, scene, node, depth, pads, t, m, z):
        if node.frame < -39:
            return []
        floor = (
            self.terrain_left >= 16000
            and self.tried["terrain"] < 3
            and not self.reached["terrain"]
            and "terrain" not in self.omit
            and terrain.interior(d.e)
        )
        if self.work >= self.limit:
            return (
                ["terrain"]
                if floor and not any(x["solver"] == "terrain" for x in self.evidence(scene, node))
                else []
            )
        p = d.e.last.p[0]
        near = decisions.opportunities(d.e)
        offered = []
        chars = d.e.match.chars
        has_yoshi = 14 in chars
        pair = set(chars) == {14, 25}
        y = chars.index(14) if has_yoshi else 0
        lips = platforms.entry_ports(d.e.now)
        if floor:
            offered.append("terrain")
        if (
            pair
            and not self.used["escape"]
            and self.tried["escape"] < 2
            and (
                (p[y].pos_y < -32 and p[y].jumps_left and p[1 - y].pos_y > -4)
                or (
                    abs(p[y].pos_x) > duels.edge(d.e) - 8
                    and p[y].on_ground
                    and -28 < p[1 - y].pos_y < 0
                    and not p[1 - y].on_ground
                )
            )
        ):
            offered.append("escape")
        lineage = {x["solver"] for x in self.evidence(scene, node)}
        damage = z.dmg
        g = 1 - y
        if (
            pair
            and not self.used["split"]
            and self.tried["split"] < 2
            and max(abs(p.pos_x)) < 75
            and -2 < min(p.pos_y)
            and max(p.pos_y) < 34
            and max(p.percent) < 102
            and p[y].hitstun < 5
            and (p[y].on_ground or p[y].speed_y_self < 0)
            and ((t.h.action[:, -1, y] == 65).any() or p[g].hitstun)
        ):
            offered.append("split")
        if (
            not self.used["depth"]
            and self.tried["depth"] < 2
            and min(abs(p.pos_x)) < 79
            and min(p.pos_y) > -5
            and max(p.pos_y) < 41
            and max(p.percent) > 45
            and abs(p[y].pos_x - p[g].pos_x) < 35
            and (damage > 0).any(1).sum() > 18
            and min(p.hitstun) < 7
            and (scene.index > 0 or depth > 4)
        ):
            offered.append("depth")
        if (
            not self.used["platform"]
            and self.tried["platform"] < 3
            and (
                lips
                or (
                    geometry.layout(d.e.now).platform_ends
                    and ((z["flags"] & events.SLIP) != 0).any()
                    and platforms.glimpses(t, m, z, limit=1)
                )
            )
        ):
            offered.append("platform")
        # A shield hit or armor without a follow-up must not hijack a stock.
        recent = any(node.frame - int(r.get("parry", -1000)) < 100 for r in self.picked)
        if (
            has_yoshi
            and self.used["parry"] < 3
            and not recent
            and not self.tried["parry"]
            and (z.dmg[:, y] > 0).sum() >= 4
            and p[y].pos_y > -8
            and depth <= 10
        ):
            offered.append("parry")
        potential = (t.h.kind[:, -1, y] == 1) & (t.p.hitstun[:, -1, y] > 0) & (m > 6) & (m < 46)
        if (
            has_yoshi
            and self.used["armor"] < 2
            and self.tried["armor"] < 2
            and potential.sum() >= 4
            and p[y].pos_y > -18
            and (p[y].jumps_left or p[y].on_ground)
            and (p[y].percent < 85 or p[g].percent > 90)
        ):
            offered.append("armor")
        if (
            has_yoshi
            and not self.used["drill"]
            and self.tried["drill"] < 2
            and p[y].pos_y > -4
            and p[g].percent < 95
            and abs(p[g].pos_x) < 76
            and (damage[:, g] > 0).sum() >= 6
            and depth < 10
        ):
            offered.append("drill")
        if (
            self.tried["string"] < 3
            and min(p.pos_y) > -3
            and max(abs(p.pos_x)) < 83
            and max(p.percent) < 140
            and min(p.percent) < 95
            and ((m <= 43) & (damage.max(1) > 2)).sum() >= 3
        ):
            offered.append("string")
        if (
            has_yoshi
            and not self.used["egg"]
            and self.tried["egg"] < 2
            and max(abs(p.pos_x)) < 85
            and p[y].pos_y >= -3
            and p[g].pos_y >= -3
            and (
                abs(p[g].pos_x - p[y].pos_x) > 17
                or ((p[g].hitstun > 9 or p[y].hitstun > 9) and depth >= 2)
            )
            and scene.index >= 1
            and not (self.fast and self.work >= 1_000_000)
        ):
            offered.append("egg")
        # Search from a moving interaction. Avoid unopposed long set-ups.
        if (
            "evasion" in near
            and self.used["evasion"] == 0
            and self.tried["evasion"] < 2
            and not scene.finale
            and depth >= 1
            and min(p.percent) > 8
            and max(p.percent) < 130
        ):
            offered.append("evasion")
        both = (z.attack_at > 0).all(1)
        if (
            self.tried["overlap"] < 2
            and self.used["overlap"] < 2
            and both.sum() > 5
            and (not pair or depth > 2)
            and not scene.theme == "sync"
        ):
            offered.append("overlap")
        if (
            self.tried["shield"] < 2
            and self.used["shield"] < 2
            and not any(b.kind == "parry" for b in node.history[-7:])
            and (
                (p.on_ground > 0).any()
                and (z.dmg.sum(1) > 0).sum() > 15
                and depth >= (4 if pair else 0)
                and max(p.percent) > 10
                or (not pair and (t.h.kind[:, -1] == 2).sum() >= 4)
            )
        ):
            offered.append("shield")
        if (
            self.tried["chase"] < 3
            and self.used["chase"] < 2
            and depth > 1
            and node.beat.kind == "hit"
            and (p.hitlag > 1).any()
            and ((p.hitstun >= 16) & (p.hitstun < 75) & (p.percent >= 47)).any()
            and min(p.pos_y) > -7
            and abs(p.pos_x[0] - p.pos_x[1]) < 43
        ):
            offered.append("chase")
        # Always give some experiments to as-yet unexplained motion.
        # Rotate the position by seed, preserving the contact budget.
        turn = (d.e.match.seed + scene.index * 3) % 5
        if (
            self.tried["boundary"] < (2 if self.fast else 4)
            and (depth + turn) % (4 if self.fast else 3) == 0
            and (z.attack_at > 0).any()
            and not self.used["boundary"] >= 3
        ):
            offered.insert(0, "boundary")
        kinds = [
            name
            for name in offered
            if name not in lineage and not self.reached[name] and name not in self.omit
        ]
        if self.model:
            kinds = self.model.order(node, kinds)
        return kinds

    def nearby(self, live):
        """Fund one real ledge contest even when the highest-ranked
        immediate hit is back in the middle of the stage."""
        if (
            self.used["corner"] >= 2
            or self.reached["corner"]
            or self.tried["corner"] >= (3 if self.fast else 6)
        ):
            return -1
        candidates = []
        for k, option in enumerate(live):
            p = option.end.p.view(np.recarray)
            edge = geometry.layout(option.end).edge if self.measured_recovery else 78.0
            if (
                not cliffwork.exposed(p, edge)
                or max(p.percent) < 16
                or option.frame < 0
                or (min(p.pos_y) > -2 and min(abs(p.pos_x)) < edge - 19)
            ):
                continue
            merit = (
                4 * (min(p.pos_y) < 0)
                + 2 * (min(p.speed_y_attack) < -0.3)
                + (1.0 * np.sum(p.jumps_left))
                - 0.03 * abs(min(p.pos_y) + 15)
                - 0.27 * k
            )
            if min(p.pos_y) < -52:
                merit -= 4
            candidates.append((merit, k))
        return max(candidates, default=(0, -1))[1]

    def solve(self, kind, d, scene, node, pads, t, m, z, cap):
        e = d.e
        rng = d.rng
        if kind == "boundary":
            work = duels.Budget(e, min(cap, 74000 if self.fast else 250000))
            return boundaries.inspect(
                e,
                rng,
                work,
                (pads, t, m, z),
                patterns=self.patterns,
                width=4 if self.fast else 10,
                count=40 if self.fast else 110,
            )
        if kind == "chase":
            work = duels.Budget(e, min(cap, 88000 if self.fast else 290000))
            routes = pursuit.chase(e, rng, work, n=820 if self.fast else 3072)
            return [opt for opt in routes if "comparison" in opt.proof and opt.proof["escape"] >= -3]
        if kind in ("shield", "overlap"):
            work = duels.Budget(e, min(cap, 138000 if self.fast else 360000))
            fn = counters.shield if kind == "shield" else counters.overlap
            return fn(
                e,
                rng,
                work,
                (pads, t, m, z),
                width=3 if self.fast else 6,
                count=208 if self.fast else 512,
            )
        if kind == "terrain":
            work = duels.Budget(e, min(cap, 420_000 if self.fast else 2_300_000))
            return terrain.search(
                e,
                rng,
                work,
                n=924 if self.fast else 2032,
                width=5 if self.fast else 11,
                geometry=e.scheduler is None,
            )
        if kind == "escape":
            work = duels.Budget(e, min(cap, 540_000 if self.fast else 4_200_000))
            return gauntlet.search(e, rng, work, n=844 if self.fast else 1784)
        if kind == "split":
            return kicks.split(
                e,
                rng,
                batch=(pads, t, m),
                cap=min(cap, 225_000 if self.fast else 500_000),
                n=768 if self.fast else 2048,
            )
        if kind == "string":
            return strings.grow(
                e,
                rng,
                batch=(pads, t, m, z),
                n=320 if self.fast else 640,
                width=4 if self.fast else 7,
                layers=4 if self.fast else 5,
                cap=min(cap, 165000 if self.fast else 650000),
            )
        if kind == "depth":
            work = duels.Budget(e, min(cap, 375_000 if self.fast else 1_200_000))
            live = e.scheduler is not None
            opts = feints.search(
                e,
                rng,
                work,
                batch=(pads, t, m),
                n=640 if self.fast else 1536,
                rounds=1 if self.fast else 3,
                geometry=not live,
            )
            finalists = []
            for opt in opts[: (2 if self.fast else 5)]:
                probe = feints.tighten(e, opt, work, columns=6 if self.fast else 14, geometry=not live)
                if probe:
                    finalists.append(probe)
                elif opt.proof.get("capsules", {}).get("depth") and len(opt.proof["changes"]) <= 2:
                    finalists.append(opt)
            return sorted(finalists, key=lambda r: -r.value)
        if kind == "corner":
            work = duels.Budget(e, cap)
            return cliffwork.skirmish(
                e,
                rng,
                work,
                batch=(pads, t, m, z),
                n=480 if self.fast else 1232,
                width=4 if self.fast else 7,
                links=6 if self.fast else 8,
                measured=self.measured_recovery,
            )
        if kind == "platform":
            work = duels.Budget(e, min(cap, 215_000 if self.fast else 1_100_000))
            return platforms.branch(e, rng, work, (pads, t, m, z), fast=self.fast)
        if kind == "parry":
            response = contests.parries(e, pads, t, m, limit=64 if self.fast else 192)
            return contests.convert(e, rng, response, n=192 if self.fast else 384, width=4)
        if kind == "armor":
            response = scrambles.armor(e, rng, pads, t, m, limit=64 if self.fast else 174)
            return contests.convert(e, rng, response, n=192 if self.fast else 384, width=5)
        if kind == "drill":
            return scrambles.drill(
                e, rng, n=448 if self.fast else 1280, width=3 if self.fast else 6, cap=min(600_000, cap)
            )
        if kind == "egg":
            if self.fast:
                work = duels.Budget(e, min(cap, 450_000))
                routes = volleys.volley(e, rng, n=672, width=4, cap=work.cap)
                volleys.refine(e, rng, routes, work, fast=True)
            else:
                allowance = min(cap, 2_450_000 if self.mode == "standard" else 6_500_000)
                routes = volleys.exchange(e, rng, duels.Budget(e, allowance), n=1792, width=9)
            return [
                opt
                for opt in routes
                if len(opt.proof["bounces"]) >= 2 and opt.proof["active"] and opt.proof["range"] < 23
            ]
        if kind == "evasion":
            work = duels.Budget(e, cap)
            opts = duels.slide_options(
                e,
                rng,
                work,
                prefix_limit=4 if self.fast else 7,
                batches=2 if self.fast else 4,
                n=512 if self.fast else 1792,
            )
            results = []
            for opt in opts:
                info = opt.info
                if info["held"] < 5 or len(opt.pads) > 155:
                    continue
                if len(results) >= 3:
                    break
                facts = dict(info)
                # Sampling the decision matrix costs more than finding
                # the two neighboring failures. Do it only for finalists.
                if not results:
                    facts["cross"] = decisions.cross_exam(e, opt.pads, info, work, rng)
                results.append(contests.Route(opt.pads, opt.score, kind, facts))
            return results
        return []

    def extend(self, d, scene, node, depth, pads, t, m, z, *, first=True, corner=False):
        kinds = self.candidates(d, scene, node, depth, pads, t, m, z) if first else []
        if corner and "corner" not in self.omit and (
            self.measured_recovery or set(d.e.match.chars) == {14, 25}
        ):
            kinds.insert(0, "corner")
        for kind in kinds:
            cap = self.limit - self.work
            if kind == "corner":
                cap = (1_050_000 if self.fast else 4_000_000) - self.corner_work
            elif kind == "terrain":
                cap = self.terrain_left
            if cap <= 0:
                continue
            node.restore(d.e)
            before = d.e.steps
            lines, ns = d.e.attempts, d.e.roll_ns
            start = time.monotonic()
            routes = self.solve(kind, d, scene, node, pads, t, m, z, cap)
            used = d.e.steps - before
            self.tried[kind] += 1
            self.spent[kind] += used
            if kind == "corner":
                self.corner_work += used
            elif kind == "terrain":
                self.terrain_left -= used
            else:
                self.work += used
            record = dict(
                stock=scene.index + 1,
                root=node.frame,
                solver=kind,
                depth=depth,
                frames=used,
                seconds=round(time.monotonic() - start, 6),
                found=len(routes),
            )
            self.ledger.append(record)
            if d.tree:
                batch = d.tree.batch(
                    node,
                    kind,
                    scene.theme,
                    used,
                    d.e.attempts - lines,
                    depth,
                    len(routes),
                    (d.e.roll_ns - ns) * 1e-9,
                )
            # Close the branch at a measured contact. No unobserved
            # state or input from the parent survives an incompatible edit.
            for route in routes[:2]:
                node.restore(d.e)
                line = paths.follow(d.e, node, route.rows)
                if line.beat.kind not in ("hit", "trade", "grab", "parry"):
                    continue
                if (line.end.p["stocks"] != node.end.p["stocks"]).any():
                    continue
                beats = line.history[len(node.history) :]
                longest = max(b.duration for b in beats)
                if (
                    longest > 100
                    and kind not in ("escape", "terrain")
                    and not (
                        kind == "egg"
                        and max(np.diff([node.frame, *route.proof["bounces"], line.frame])) < 78
                    )
                ):
                    continue
                # Compare at like progress. Several short, purposeful
                # contacts are worth more than a single delayed swing.
                # Count a sequence of hits from one continuous attack once.
                # All damage still contributes to the value of the exchange.
                links = len(variety.contacts(b for b in beats if b.kind != "clash"))
                bonus = 0.0
                if kind == "boundary":
                    bonus += 4.5 * route.proof["isolated"] + 2 * ("winner" in route.proof["signal"])
                if kind == "chase":
                    effort = route.proof["comparison"]
                    bonus += 6 + 4 * bool(effort["beats"]) + min(4.0, 0.14 * route.proof["travel"])
                if kind == "platform":
                    bonus += min(7, route.proof["chased"] * 0.22) + min(
                        8, 2 * len(route.proof["cycles"])
                    )
                if "graze" in route.proof:
                    # The collision held the counter just long enough.
                    # Compare to the hit it avoided with unchanged attacks.
                    graze = route.proof["graze"]
                    links += 1
                    longest = max(graze["frame"] - node.frame, line.frame - graze["frame"])
                    bonus += min(5.0, graze["hitstun"] * 0.11) + 4.5 * route.proof["controls"]["one_unit"]
                if kind == "shield" and "return_hit" in route.proof:
                    links += 1
                    longest = max(
                        np.diff(
                            [node.frame, route.proof["shield"], route.proof["return_hit"], line.frame]
                        )
                    )
                if kind == "egg":
                    links += len(route.proof["bounces"])
                    bonus += min(5, len(route.proof["bounces"]) * 1.25)
                    longest = max(np.diff([node.frame, *route.proof["bounces"], line.frame]))
                if kind == "escape":
                    bonus += 8 + 8 * route.proof["beaten"] / route.proof["viable"]
                    longest = max(
                        np.diff([node.frame, route.proof["attack"], route.proof["ledge"], line.frame])
                    )
                if kind == "terrain":
                    if route.proof["type"] == "cloud":
                        control = route.proof.get("without") or {}
                        # The recovery avoided a hit which the same pursuit
                        # would have landed against a nearby defensive input.
                        if control.get("hit_by_opponent") is not None:
                            bonus += 6.0
                        longest = max(
                            route.proof["event"] - node.frame, line.frame - route.proof["event"]
                        )
                    else:
                        bonus += 8.0 if route.proof["type"] == "buried" else 3.0
                        longest = min(longest, 72)
                if kind == "drill":
                    links = min(4, links)
                    bonus += 0.16 * min(abs(route.proof["travel"][0]), 20)
                if kind == "corner":
                    bonus += 8 + 2 * min(3, len(route.proof["removal"]))
                    links = min(6, links)
                if kind == "depth":
                    bonus += 5 + 3 * route.proof.get("capsules", {}).get("depth", False)
                if kind == "string":
                    # Compare confirmed accelerated attacks with ordinary
                    # quick hits, including the value of covering ground.
                    bonus += min(route.value * 0.78 + route.proof["rapid"] * 3.0, 40.0)
                gain = (
                    4.0 * links
                    + 0.19 * sum(sum(b.damage) for b in beats)
                    - 0.073 * len(route.rows)
                    - 0.17 * max(longest - 56, 0)
                    + bonus
                )
                evidence = dict(solver=kind, from_frame=node.frame, through=line.frame, **route.proof)
                self.proofs[line] = evidence
                self.reached[kind] += 1
                record.setdefault("proposed", []).append(line.frame)
                line.score = node.score + gain + (10 if not self.used[kind] else 4)
                if d.tree:
                    d.tree.proposal(batch, line, line.score + 4.0)
                if d.verbose:
                    d.log("Extended", kind, node.frame, "to", line.frame, "grade", round(line.score, 2))
                yield line.score + 4.0, line

    def retain(self, scene, candidates, live, depth):
        """Reserve independent escape and chase paths. Short-lived lanes
        protect different converted moves until they meet a real reply.
        The pool still owns at least half the beam."""
        if len(live) < 3:
            return live
        protected = set(live[: (len(live) + 1) // 2])

        def keep(best):
            if best is None:
                return
            line = best[1]
            if line in live:
                protected.add(line)
                return
            for i in reversed(range(len(live))):
                if live[i] not in protected:
                    live[i] = line
                    protected.add(line)
                    return

        lanes = {}
        center = None
        below = None
        for score, line in candidates:
            b = line.beat
            if self.safe(line):
                # An alternative has to be able to win a real exchange
                # before it can replace an attractive but fatal dive.
                safety = score + 0.06 * min(48, 80 - max(map(abs, b.x))) + min(2, min(b.y) * 0.1)
                if center is None or center[0] < safety:
                    center = (safety, line)
            if min(b.y) < 12 and min(map(abs, b.x)) > 62 and max(map(abs, b.x)) < 114:
                active = (b.flags[0] | b.flags[1]) & (events.WALL | events.CEIL | events.METEOR)
                deep = (
                    score
                    + 9 * bool(active)
                    + min(3, -min(b.y) * 0.15)
                    + 1.3 * sum(line.end.p["jumps_left"])
                )
                if min(b.y) < -45 and not active:
                    deep -= 13
                if below is None or below[0] < deep:
                    below = (deep, line)
        if center and not any(self.safe(node) for node in protected):
            keep(center)
        for score, line in candidates:
            p = line
            for age in range(9 if self.proofs else 0):
                if not p or p is scene.start:
                    break
                if p in self.proofs:
                    info = self.proofs[p]
                    name = info["solver"]
                    if (not self.used[name] or name == "string") and age < (
                        4 if name in ("armor", "parry", "string") else 9
                    ):
                        if name not in lanes or lanes[name][0] < score:
                            lanes[name] = (score, line)
                    break
                p = p.parent
        if (
            below
            and scene.theme in ("tunnel", "counter", "finale")
            and not any(min(p.beat.y) < -9 and min(map(abs, p.beat.x)) > 60 for p in protected)
        ):
            keep(below)
        for k, v in sorted(lanes.items(), key=lambda item: -item[1][0]):
            keep(v)
        return live

    @staticmethod
    def safe(node):
        b = node.beat
        return max(map(abs, b.x)) < 80 and min(b.y) > -3 and max(b.y) < 57

    def evidence(self, scene, end):
        known = []
        while end is not None and end is not scene.start:
            if end in self.proofs:
                known.append(self.proofs[end])
            end = end.parent
        return list(reversed(known))

    def counterfinish(self, d, scene, ranked, archive):
        if (
            "wall" in self.omit
            or set(d.e.match.chars) != {14, 25}
            or scene.theme != "sync"
            or not ranked
        ):
            return None
        work = duels.Budget(d.e, 1_200_000 if self.fast else 6_000_000)
        ns = d.e.roll_ns
        answer = walls.improve(
            d.e, d.rng, [x[1] for x in ranked], work, fast=self.fast, archive=archive
        )
        self.spent["wall"] += work.used
        self.ledger.append(
            dict(
                stock=scene.index + 1,
                root=scene.start.frame,
                solver="wall",
                frames=work.used,
                found=int(bool(answer)),
                stages=work.log,
            )
        )
        if d.tree:
            batch = d.tree.batch(
                scene.start,
                "wall",
                scene.theme,
                work.used,
                d.e.attempts - work.lines,
                0,
                int(bool(answer)),
                (d.e.roll_ns - ns) * 1e-9,
            )
            if answer:
                d.tree.proposal(batch, answer[0], answer[0].score)
        if answer:
            end, hit, details = answer
            self.proofs[hit] = dict(
                solver="wall", from_frame=hit.parent.frame, through=hit.frame, **details
            )
            return end
        return None

    def credit(self, scene, end):
        unusual = {entry["solver"] for entry in self.evidence(scene, end)}
        value = sum(
            (5.0 + 4.0 * (self.variation.freshness(name) if self.variation else 1.0))
            / (1 + self.used[name])
            for name in unusual
        )
        if self.variation:
            value -= self.variation.penalty(end.history)
        beats = [
            b
            for b in scene.hits(end)
            if b.motion and b.kind in ("hit", "trade", "grab", "parry", "clash") and b.duration < 120
        ]
        if not beats:
            return value
        span = sum(b.duration for b in beats)
        stride = sum(sum(b.motion[0]) for b in beats)
        steps = sum(sum(b.motion[1]) for b in beats)
        static = sum(max(0, sum(b.motion[2]) - 15) for b in beats)
        value += min(43, 61 * (stride / span - 0.53)) + min(23, 362 * steps / span)
        value += min(24, 12 * len(beats) * 60 / span) - 0.14 * static
        # An isolated burst cannot excuse the rest of a slow stock.
        linked = rapid = best_run = 0
        independent = 0
        for a, b in zip(beats, beats[1:]):
            if self.same_attack(a, b):
                continue
            if any(44 <= m <= 46 for m in b.moves):
                rapid = 0
                continue
            independent += 1
            if b.moves != a.moves and b.duration <= 30:
                linked += 1
                rapid += 1
                best_run = max(best_run, rapid)
            else:
                rapid = 0
        value += min(25, linked * 3.5) + min(12, best_run * 3.0)
        value += min(20.0, 32.0 * (independent * 60.0 / span - 1.1))
        value -= 0.26 * sum(max(0, b.duration - 58) for b in beats)
        walls = 0
        for old, b in zip(beats, beats[1:]):
            if (
                len(b.motion) > 5
                and b.actor in (0, 1)
                and (b.motion[5][b.actor] > 2.4 and b.duration < 64)
            ):
                value += 2.5
            # A hard launch, paid off by a counter, a continued chase
            # past the lip, or a return to the main floor.
            for j in range(2):
                if not b.flags[j] & (events.WALL | events.CEIL | events.METEOR):
                    continue
                if b.actor in (j, 2) or min(b.y) > -4 or b.flags[j] & events.LEDGE:
                    walls += 1
            if old.actor in (0, 1) and b.actor >= 0 and b.duration < 48 and b.motion[0][old.actor] > 11:
                value += 1.1
        prior = sum(
            bool((b.flags[0] | b.flags[1]) & (events.WALL | events.CEIL)) for b in scene.start.history
        )
        # An exit or a reversal pays once per stock. Each additional
        # bounce used to buy another bonus, even for the same sequence.
        value += min(11, 6 * walls) / (1 + max(0, prior - 2) * 0.34)
        if not scene.index:
            value -= 4.0 * max(0, 13 - self.distinct(beats))
        elif scene.start.beat.kind != "double":
            # Count real choices instead of drill ticks. An instant
            # invincible revenge shot is seldom an interesting stock.
            value -= 5.0 * max(0, 6 - self.distinct(beats))
        return value

    @staticmethod
    def same_attack(a, b):
        return b.moves == a.moves and b.duration <= 10

    @staticmethod
    def distinct(beats):
        # Eleven ticks of a single drill cannot replace eleven decisions.
        return sum(
            i == 0 or b.duration > 9 or b.moves != beats[i - 1].moves for i, b in enumerate(beats)
        )

    def short_opening(self, scene, line):
        b = [k for k in scene.hits(line) if k.kind in ("hit", "trade", "parry", "clash", "grab")]
        pct = line.parent.beat.percent
        return self.distinct(b) < 11 or sum(pct) < 160 or min(pct) < 25

    def accept(self, d, scene, end):
        if self.variation:
            self.variation.accept(scene, end)
        facts = self.evidence(scene, end)
        self.proofs.clear()
        self.picked.extend(facts)
        self.used.update(entry["solver"] for entry in facts)
        if facts:
            d.log("Converted", [(x["solver"], x["through"]) for x in facts])
        if d.folder:
            (d.folder / "search-tree.json").write_text(
                json.dumps(
                    dict(decisions=self.ledger, selected=self.picked, spent=dict(self.spent)),
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
        return facts
