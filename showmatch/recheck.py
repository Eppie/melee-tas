"""Replay the supporting evidence on the exact controller rows in the final game."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from arena import Engine, Match
import after_throw
import challenges
import delayed
import comebacks
import events as ev
import initiative
import hitboxes
import interceptions
import geometry
import partners
import posture
import reads
import reversal_timing
import specialties
import talents


def demand(ok, name, frame):
    if not ok:
        raise ValueError(f"Unconfirmed {name} on frame {frame}")


def witness(e, rows, info):
    """The untouched opponent must still connect when the evasion is removed."""
    origin = info["origin"]
    j = info["player"] if origin == "reflection" else info["defender"]
    end = info["contact"]
    first = int(e.now.frame) + 1
    source = rows[: end - first + 1]
    original = initiative.restore(source, first, j, info["control"])
    demand(
        (source[:, j] != original[:, j]).any() and np.array_equal(source[:, 1 - j], original[:, 1 - j]),
        "single-port change",
        end,
    )
    pair = np.stack([source, original])
    t, m = e.run(pair, stop=1)
    z = ev.measure(e.last, t, m)
    demand(int(m[0]) == int(m[1]) == len(source), "incoming attack timing", end)
    demand(not z.dmg[0].any() and not (z["flags"][0, j] & ev.GRAB), "evasion", end)
    if "tilt" in info:
        import shield_shift

        aim = shield_shift.aimed(source, original, t, j)
        demand(origin == "guard" and aim and aim == info["tilt"], "aimed shield", end)
    if "interruption" in info:
        tag = {"parry": ev.PS, "clash": ev.CLANK}.get(info["interruption"], 0)
        demand(
            len(info["control"]) == 1
            and z["flags"][0, j] & tag
            and t.h.kind[1, -1, j] == 1
            and t.h.source[1, -1, j] == 1 - j
            and z.dmg[1, 1 - j] == 0,
            "interrupted attack",
            end,
        )
    if "pose" in info:
        pose = posture.classify(e, source, original, j)
        demand(origin == "avoid" and pose and pose == info["pose"], "pose dodge", end)
        reply = info["replies"][0]
        demand(
            reply["actor"] == j and not reply["trade"] and 0 < reply["frame"] - end <= 36,
            "counter after evasion",
            end,
        )
    if origin == "reflection":
        tag = specialties.item(e, original, j)
        demand(tag == dict(kind=info["kind"], spawn=info["spawn"]), "original shot", end)
        _, _, item = e.run(pair[:1], follow=(info["kind"], info["spawn"]))
        at = info["ownership"] - first
        demand(
            item.exists[0, at]
            and item.owner[0, at] == j
            and ((item.owner[0, :at] == 1 - j) & (item.exists[0, :at] != 0)).any(),
            "reflection",
            end,
        )
    else:
        demand(bool(z["flags"][0, j] & ev.PS) == (origin == "guard"), "block type", end)
        if info["grab"]:
            demand(z["flags"][1, j] & ev.GRAB, "original grab", end)
        else:
            demand(
                abs(float(z.dmg[1, j]) - info["damage"]) < 0.02
                and int(z.move[1, j]) == info["avoided"],
                "original incoming hit",
                end,
            )


def check(e, rows, t, proof):
    first = int(e.now.frame) + 1
    name = proof["origin"]
    contact = proof["contact"]
    i = contact - first
    demand(
        len(t) == len(rows) and int(t.frame[-1]) == proof["last"] == proof["through"],
        "continuation",
        contact,
    )
    demand(0 <= i < len(t), "contact timing", contact)
    if "continued" in proof:
        prior = proof["continued"]
        boundary = prior["frame"] - first + 1
        event = {"grab": ev.GRAB, "clash": ev.CLANK, "parry": ev.PS}.get(prior["kind"], 0)
        demand(
            0 < boundary <= i + 1
            and hashlib.sha256(rows[:boundary]).hexdigest() == prior["inputs"]
            and (ev.measure(e.last, t[:boundary])["flags"][0] & event).any(),
            "shortlisted inputs",
            prior["frame"],
        )
    if name in ("avoid", "guard", "reflection"):
        witness(e, rows, proof)
    if name == "read":
        demand(reads.verify(e, rows[: i + 1], proof), "crossed pursuits", contact)
    if name == "capture":
        if "shield" in proof:
            witness(e, rows, proof["shield"])
        j = proof["holder"]
        a = proof["catch"] - first
        demand(int(t.p.action_id[a, 1 - j]) in (223, 226, 275), "catch", proof["catch"])
        if "shield_choice" in proof:
            import shield_read

            x = proof["shield_choice"]
            actual = shield_read.check(e, rows[: a + 1], j, x["frame"], x["strike"], x["answer"])
            demand(actual == x and x["catch"] == proof["catch"], "shield or counter", proof["catch"])
        demand(
            int(t.p.action_id[i, j]) == proof["throw"]
            and t.p.hitstun[i, 1 - j] > 0
            and 239 <= t.p.action_id[i - 1, 1 - j] <= 243,
            "release",
            contact,
        )
        if "pursuit" in proof:
            demand(after_throw.verify(e, rows, proof), "a pursuit after throw DI", contact)
        if "shield_shift" in proof:
            tag = proof["shield_shift"]
            if "action" in tag:
                import shield_shift

                until = shield_shift.check(e, rows, proof)
                demand(
                    until is not None and until == tag.get("miss_until") and not tag["catch_without"],
                    "shield grab would miss",
                    proof["catch"],
                )
            at = proof["shield"]["contact"] - first + 1
            other = initiative.restore(rows[: a + 1], first, j, tag["control"])
            x, m = e.run(np.stack([other]))
            lag = int(t.p.hitlag[at - 1, j])
            shift = t.p.pos_x[at + lag - 1, j] - x.p.pos_x[0, at + lag - 1, j]
            z = ev.measure(e.last, x, m)
            demand(
                abs(shift - tag["distance"]) < 0.02
                and bool(z["flags"][0, 1 - j] & ev.GRAB) == tag["catch_without"],
                "shield DI",
                contact,
            )
    if name in specialties.ORDERS and name != "reflection":
        j = proof["player"]
        k = 1 - j
        demand(t.h.kind[i, k], "starter", contact)
        if name != "shot":
            demand(
                t.h.kind[i, k] == 1 and t.h.source[i, k] == j and t.h.action[i, k] == proof["starter"],
                "starter credit",
                contact,
            )
        if name == "flight":
            jump = specialties.extra_jump(
                talents.read(e.now.p[j].char_id), e.now.p[j], t.p[None, : i + 1, j], np.array([i + 1])
            )[0]
            demand(jump >= 0 and first + jump == proof.get("jump", first + jump), "extra jump", contact)
        if name == "returning":
            flags = ev.measure(e.last, t[: i + 1])["flags"][0, j]
            demand(
                specialties.recovery(geometry.layout(e.now), e.now.p[j], t.p[i, j], flags),
                "recovery",
                contact,
            )
        if name == "shot":
            tag = specialties.item(e, rows[: i + 1], k)
            demand(tag == dict(kind=proof["kind"], spawn=proof["spawn"]), "item", contact)
            if "delayed" in proof:
                history = delayed.observe(e, rows[: i + 1], k, tag)
                demand(history and history == proof["delayed"], "projectile through contact", contact)
        if name == "interrupt":
            jump = proof["replies"][0]["jump_cancel"] - first
            actions = t.p.action_id[:, j]
            demand(
                jump > i
                and actions[jump - 1] in specialties.switches(e.now.p[j].char_id)
                and actions[jump] in (24, 27, 28),
                "jump cancel",
                contact,
            )
        if name == "partner":
            _, _, f = e.run(rows[None, : i + 1], partners=True)
            demand(
                f.present[0, i, j]
                and f.hitlag[0, i, j]
                and f.action_id[0, i, j] == proof["follower"]
                and t.p.action_id[i, j] == proof["leader"] != proof["follower"]
                and t.h.action[i, k] == proof["follower"],
                "partner contact",
                contact,
            )
        if name == "horizontal":
            tick = int(specialties.flat_ground(rows[None, : i + 1, j], t.p[None, : i + 1, j])[0])
            demand(tick > 0 and first + tick == proof["landing"], "horizontal landing", contact)
        if name == "transit":
            demand(
                specialties.passage(talents.read(e.now.p[j].char_id), t.p[None, : i + 1, j])[0],
                "protected displacement",
                contact,
            )
        if name == "hover":
            demand(
                np.isin(t.p.action_id[: i + 1, j], talents.read(e.now.p[j].char_id)["hover"]).any(),
                "hover",
                contact,
            )
    count = 0
    members = None
    if any("member" in m for m in proof["replies"]):
        _, _, f = e.run(rows[None], partners=True)
        members = partners.owners(t.h, t.p, f[0])
    for mark in proof["replies"]:
        k = 1 - mark["actor"]
        a = mark["frame"] - first
        demand(
            i < a < len(t)
            and t.h.kind[a, k] != 0
            and (t.h.kind[a, k] == 2 or t.h.action[a, k] == mark["move"]),
            "reply",
            mark["frame"],
        )
        if "member" in mark:
            demand(members[a, k] == mark["member"], "partner switch", mark["frame"])
        if mark["item"]:
            demand(specialties.item(e, rows[: a + 1], k), "projectile credit", mark["frame"])
        count += int(not mark["tick"])
        i = a
    demand(count == proof["actions"] and count >= 2, "distinct follow-ups", contact)
    if name == "setup":
        if "carry" in proof:
            import extensions

            detail = extensions.pursuit(e, t, proof) if "extending" in proof else None
            demand(
                detail and detail == proof["carry"] and "drift" not in proof, "moving combo", contact
            )
        elif "extending" in proof or "drift" in proof:
            import extensions

            detail = extensions.probe(e, rows, t, proof) if "extending" in proof else None
            demand(detail and detail == proof.get("drift"), "single-frame pursuit", contact)
        elif "pursue" in proof or "offstage" in proof:
            chase = interceptions.check(t, geometry.layout(e.now).edge, proof)
            demand(chase and chase == proof.get("offstage"), "offstage pursuit", contact)
        elif "stronger" in proof or "hitboxes" in proof:
            comparison = hitboxes.compare(e, rows, proof)
            demand(comparison and comparison == proof.get("hitboxes"), "weaker hitbox", contact)
        else:
            demand(proof["longest"] >= 2, "setup conversion", contact)


def retained(tape, scenes):
    """A later edit can supersede an earlier one. Report only surviving copies."""
    result = []
    for scene in scenes:
        for edit in scene["evidence"].get("edits", []):
            local = edit.get("local")
            if not local:
                continue
            at = local["through"] + 123
            count = local["continued"]
            intact = bool(
                count
                and 0 <= at - count < at <= len(tape)
                and hashlib.sha256(tape[at - count : at]).hexdigest() == local["shared"]
            )
            result.append(
                dict(
                    through=local["through"],
                    earlier=local["earlier"],
                    preserved=local["preserved"] if intact else 0,
                    continued=count if intact else 0,
                )
            )
    return result


def audit(e, tape, exchanges, scenes, *, observations=("drift", "counter_taps")):
    """Verify every decision and record optional observations after play.

    Archived editions must repeat the same scans to reproduce the saved
    work counter. The scans never select a draft or replace a proof.
    """
    saved = e.checkpoint()
    start = e.steps
    routes = []
    sides = decisions = reads = saves = 0
    try:
        # Advance the common game just once, visiting each proof's root.
        jobs = []
        for p in exchanges:
            if (
                p.get("origin") in ("capture", "avoid", "guard", "read", *specialties.ORDERS)
                and "replies" in p
            ):
                jobs.append((p["from_frame"], "plan", p))
        for scene in scenes:
            removed = scene["evidence"].get("omitted_swings")
            if removed:
                demand(
                    removed["hit"] == scene["launch"] and removed["through"] == scene["stock_loss"],
                    "aerial leading to the trade",
                    scene["launch"],
                )
                jobs.append((removed["start"], "approach", removed))
            for row in scene["evidence"].get("comebacks", {}).get("counters", []):
                jobs.append((row["start"], "save", row))
            for row in scene["evidence"].get("challenges", {}).get("checks", []):
                decisions += 1
                if row.get("reply"):
                    jobs.append((row["start"], "decision", row))
        e.reset()
        cursor = 0
        for at, kind, p in sorted(jobs, key=lambda x: x[0]):
            base = at + 123
            e.advance(tape[cursor:base])
            cursor = base
            through = p["through"] + 123
            rows = tape[base:through]
            if kind == "plan":
                t, m = e.run(rows[None])
                check(e, rows, t[0, : m[0]], p)
                routes.append(
                    dict(
                        solver=p["origin"],
                        start=at,
                        contact=p["contact"],
                        through=p["through"],
                        followups=p["actions"],
                        throw_read=p.get("pursuit", {}).get("contact"),
                    )
                )
            elif kind == "approach":
                import swings

                demand(swings.verify(e, rows, p), "omitted aerial", p["hit"])
            elif kind == "save":
                demand(comebacks.verify(e, rows, p), "counter after a lethal launch", p["reply"])
                saves += 1
            else:
                demand(challenges.verify(e, rows, p), "alternate responses", p["hit"])
                sides += 1
                reads += int(p["switch"])
        e.reset()
        pairs = partners.contacts(e, tape)
        import extensions

        scans = {"drift": extensions.scan, "counter_taps": reversal_timing.scan}
        recorded = {key: scan(e, tape) for key, scan in scans.items() if key in observations}
        return dict(
            **recorded,
            plans=routes,
            decisions=decisions,
            paired=sides,
            crossed=reads,
            comebacks=saves,
            frames=e.steps - start,
            partners=pairs,
            local_edits=retained(tape, scenes),
        )
    finally:
        e.rollback(saved)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    a = p.parse_args()
    for folder in a.folders:
        meta = json.loads((folder / "receipt.json").read_text())
        tape = np.load(folder / "inputs.npy", allow_pickle=False)
        with Engine(Match(**meta["match"]), 2) as e:
            checked = audit(e, tape, meta["exchanges"], meta["scenes"])
        for key in ("drift", "counter_taps"):
            if key in meta.get("checked", {}):
                demand(meta["checked"][key] == checked[key], key + " evidence", -123)
        for pair in checked["partners"]:
            pair["hits"] = len(pair["hits"])
        print(folder.name, len(checked.pop("plans")), checked)


if __name__ == "__main__":
    main()
