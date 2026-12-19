"""Replay from reset, export inputs in controller order, optionally verify in Dolphin."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import audit
import numpy as np
import peppi_py
from replay import slp_writer as slp
from arena import HERE, sim, blank, check_tape

UTIL = HERE.parent / "viewer"


def players_for(match):
    n=len(match.chars)
    from roster import SHORT as names
    return [
        slp.PlayerSpec(c, k, ("TAS " if n == 2 else "") + names.get(c, str(c))
                       + (f" P{i + 1}" if match.chars.count(c) > 1 else ""),
                       match.stocks)
        for i, (c, k) in enumerate(zip(match.chars, match.colors, strict=True))
    ]


def write(match, rows, out, *, timer_enabled=True, no_contest=False):
    """Re-create every frame from the match seed. Only write through the last KO."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    check_tape(rows, 2)
    n = len(match.chars)
    sides = match.teams or tuple(range(n))
    players = players_for(match)
    with sim.EnvBatch(
        1, length=2, num_players=n, action_format="raw", record_pre_frames=True,
        ucf_cardinals_1_0_enabled=False
    ) as game:
        game.configure_matches([match.config()])
        game.reset_all()
        w = slp.SlpWriter(
            sim.Stage[match.stage].value,
            players,
            random_seed=int(game.current_frame[0]["frame_pre_random_seed"]),
            stadium_transformations=match.stadium_transformations,
            teams=match.teams, friendly_fire=match.friendly_fire, timer_enabled=timer_enabled,
        )
        # Both replay hooks already follow ports. Observations group allies first.
        order = np.argsort(game.current_frame[0]["slots"]["source_player"][:n])
        if np.array_equal(order, np.arange(n)):
            order = slice(n)
        stars = (match.stocks,) * n
        eliminated = {}
        stockout = False
        done = False
        last = -123
        neutral = blank(1)[0]
        for i in range(-1, len(rows) + 180):
            if i >= len(rows) and not stockout:
                break
            if i >= 0:
                game.current_action_frame["players"][0] = rows[i] if i < len(rows) else neutral
                reset, term = game.step_and_reset()
                if reset[0]:
                    raise RuntimeError("Match unexpectedly reset")
                done = bool(term["done"][0])
            z = game.current_frame[0]
            if z["frame_id"] != i - 122:
                raise RuntimeError("Discontinuous frames")
            if not stockout:
                last = i - 122
                slots = z["slots"][order]
                w.write_frame(
                    frame=last,
                    random_seed=int(z["frame_pre_random_seed"]),
                    pre_frame=game.replay_pre_frames[0],
                    post_frame=game.replay_post_frames[0],
                    post_slots=slots,
                    followers=z["followers"][order],
                    items=z["items"],
                    fod_platforms=z["stage"]["fod_platforms"],
                    stadium=z["stage"],
                )
                stars = tuple(map(int, slots["stocks"]))
                for port, stocks in enumerate(stars):
                    if not stocks:
                        eliminated.setdefault(port, last)
                stockout = len({side for side, count in zip(sides, stars) if count}) <= 1
            if done:
                break
        if done != stockout:
            raise RuntimeError("Invalid finish")
        preview = slp.END_NO_CONTEST if no_contest or n > 2 or not timer_enabled else slp.END_TIME
        # Slippi ranks ports individually, including eliminated teammates.
        # The last team with stocks decides the game separately.
        ordered = sorted(range(n), key=lambda j: (-stars[j], -eliminated.get(j, last + 1)))
        placements = [ordered.index(j) for j in range(n)]
        if n == 2 and not match.teams and 0 < stars[0] == stars[1] < match.stocks:
            # fn_801656A8 and fn_80165D60 break tied scores by KOs, then
            # fewer falls, then port. Equal live stocks imply equal falls.
            from capsules import singles_kos
            p1, p2 = singles_kos(game)
            if p2 > p1:
                placements = [1, 0]
        finish = slp.END_RESOLVED if match.teams else slp.END_GAME
        w.save(
            str(out),
            method=finish if done else preview,
            placements=placements,
        )
    g = peppi_py.read_slippi(str(out))
    if (
        tuple(p.leader.post.stocks.drop_null()[-1].as_py() for p in g.frames.ports) != stars
        or g.frames.id[-1].as_py() != last
    ):
        raise RuntimeError("Replay failed readback")
    return last, stars


def check_inputs(match, tape, replay, *, timer_enabled=True):
    g = peppi_py.read_slippi(str(replay))
    if (g.start.random_seed != match.seed or len(g.frames.ports) != len(match.chars)
            or int(g.start.stage) != sim.Stage[match.stage].value):
        raise ValueError("Wrong game")
    if bool(g.start.bitfield[0] & 2) != timer_enabled:
        raise ValueError("Wrong timer setting")
    for j,player in enumerate(g.start.players):
        if (int(player.character)!=slp.INTERNAL_TO_EXTERNAL_CHARACTER[int(match.chars[j])]
             or int(player.costume)!=match.colors[j] or int(player.stocks)!=match.stocks):
            raise ValueError(f"Wrong player settings at port {j+1}")
    teams = tuple(p.team.color for p in g.start.players) if g.start.is_teams else None
    if teams != match.teams or (teams and bool(g.start.bitfield[1] & 1) != match.friendly_fire):
        raise ValueError("Wrong teams or friendly fire setting")
    if match.stage == "POKEMON_STADIUM" and g.start.is_frozen_ps != (not match.stadium_transformations):
        raise ValueError("Wrong Stadium mode")
    ids = np.asarray(g.frames.id)
    np.testing.assert_array_equal(ids, np.arange(-123, len(tape) - 122))
    for j, port in enumerate(g.frames.ports):
        pre = port.leader.pre
        active = np.asarray(pre.state.is_valid())[1:]
        if not active.all():
            # An eliminated player has no controller packets beyond the
            # final death animation. Never ignore a missing live input.
            stocks = port.leader.post.stocks
            np.testing.assert_array_equal(active, np.asarray(stocks.is_valid())[1:])
            reappears = (active[1:] & ~active[:-1]).any()
            if not active.any() or reappears or stocks.drop_null()[-1].as_py() != 0:
                raise ValueError(f"Missing live controller input for P{j + 1}")
        p = tape[active, j]
        for col, key, ratio in (
            (pre.buttons_physical, "buttons", 1),
            (pre.raw_analog_x, "main_x", 1),
            (pre.raw_analog_y, "main_y", 1),
            (pre.triggers_physical.l, "l", 140),
            (pre.triggers_physical.r, "r", 140),
        ):
            np.testing.assert_array_equal(np.rint(np.asarray(col)[1:][active] * ratio), p[key])
        for stick, keys in ((pre.joystick, ["main_x", "main_y"]), (pre.cstick, ["c_x", "c_y"])):
            xy = np.column_stack([p[k] for k in keys]).astype(float)
            radius = np.linalg.norm(xy, axis=1)[:, None]
            if radius.max() >= 80.5:
                raise ValueError("Stick outside the controller gate")
            mapped = np.where(radius > 80, np.trunc(80 * xy / np.maximum(1, radius)), xy)
            mapped[np.abs(mapped) < 23] = 0
            actual = np.column_stack([np.asarray(a)[1:][active] for a in (stick.x, stick.y)])
            np.testing.assert_allclose(actual, mapped / 80, atol=1e-6)
    return g


def _dynamic_object_address(post, word):
    # ftPikachu_MotionVars.speciallw (also Pichu) holds the Thunder
    # Item_GObj*. Egg, Kirby star and enemy capture states hold GObjs too.
    # Limit the exception to aligned MEM1 references in those actions.
    state = np.asarray(post.state.fill_null(0))
    character = np.asarray(post.character.fill_null(0))
    thunder = np.isin(character, (sim.Character.PIKACHU, sim.Character.PICHU)) & (
        (state >= 359) & (state <= 366)
    )
    capture = np.isin(state, (277, 290, 291, 292, 332, 333, 334))
    return (thunder | capture) & (word > 0x80000000) & (word < 0x81800000) & (word % 4 == 0)


def compare_states(simulation, native):
    """Check gameplay, separating held renders and native object addresses."""
    a,b=[peppi_py.read_slippi(str(file)) for file in (simulation,native)]
    if not a.frames.id.equals(b.frames.id):
        raise ValueError("Native replay changed the frame clock")
    # A later change in facing can mask an earlier change in position if
    # we stop at the first unequal column. Compare in frame order on failure.
    differences = []
    visibility_differences = 0
    object_addresses = 0

    def same(left, right, label):
        if left.equals(right):
            return
        lhs, rhs = left.to_pylist(), right.to_pylist()
        sample = next((i for i, (x, y) in enumerate(zip(lhs, rhs)) if x != y), None)
        if sample is None:
            raise ValueError(f"Differing lengths or types for {label}")
        differences.append((sample, label))

    def fighter(p,q,label):
        nonlocal visibility_differences, object_addresses
        for key in ("direction", "state", "character", "percent", "stocks", "jumps",
                    "shield", "hitlag", "airborne", "hurtbox_state", "ground",
                    "l_cancel", "last_attack_landed", "combo_count", "last_hit_by",
                    "state_age", "animation_index"):
            same(getattr(p, key), getattr(q, key), f"{label} {key}")
        for key in ("knockback_x", "knockback_y", "self_x_air", "self_x_ground", "self_y"):
            same(getattr(p.velocities, key), getattr(q.velocities, key), f"{label} {key}")
        for i in range(4):
            same(p.state_flags[i], q.state_flags[i], f"{label} flags {i + 1}")
        # Slippi records the preceding render. A queued second input
        # can keep the previous bit for one more frame. A sustained error
        # or a change in the opposite direction is a camera mismatch.
        flags = np.asarray(p.state_flags[4].fill_null(0))
        delta = flags ^ np.asarray(q.state_flags[4].fill_null(0))
        held = (delta & 0x80) != 0
        delayed = np.zeros_like(held)
        delayed[1:] = ~held[:-1] & (((flags[1:] ^ flags[:-1]) & 0x80) != 0)
        visibility_differences += int(np.count_nonzero(held))
        mismatch = np.flatnonzero(((delta & 0x7F) != 0) | (held & ~delayed))
        if len(mismatch):
            differences.append((int(mismatch[0]), f"{label} flags 5"))

        # Peppi represents the action word as a float. Compare its bits
        # so signed zero, packed timers and NaN payloads remain distinct.
        actual = np.asarray(p.misc_as.fill_null(0)).view(np.uint32)
        expected = np.asarray(q.misc_as.fill_null(0)).view(np.uint32)
        stun = (np.asarray(p.state_flags[3].fill_null(0)) & 2) != 0
        address = (actual == 0) & ~stun & _dynamic_object_address(q, expected)
        object_addresses += int(np.count_nonzero(address))
        mismatch = np.flatnonzero((actual != expected) & ~address)
        if len(mismatch):
            first = int(mismatch[0])
            field = "hitstun" if stun[first] else "misc_as"
            differences.append((first, f"{label} {field}"))
        for axis in ("x","y"):
            same(getattr(p.position,axis),getattr(q.position,axis),f"{label} {axis}")
    followers=0
    for j,(p,q) in enumerate(zip(a.frames.ports,b.frames.ports,strict=True)):
        fighter(p.leader.post,q.leader.post,f"P{j+1}")
        if (p.follower is None)!=(q.follower is None):
            raise ValueError(f"P{j+1} follower changed")
        if p.follower is not None:
            fighter(p.follower.post,q.follower.post,f"P{j+1} follower")
            followers+=1
    p,q=a.frames.items,b.frames.items
    for key in ("id","owner","state","type","damage","timer","direction"):
        same(getattr(p,key),getattr(q,key),"item "+key)
    for key in ("position","velocity"):
        for axis in ("x","y"):
            same(getattr(getattr(p,key),axis),getattr(getattr(q,key),axis),
                 "item "+key+" "+axis)
    for key in ("type","event"):
        same(getattr(a.frames.stadium_transformation,key),
             getattr(b.frames.stadium_transformation,key),"Stadium "+key)
    if differences:
        sample, label = min(differences)
        raise ValueError(f"{label} differs at frame {a.frames.id[sample].as_py()}")
    if (a.end is None or b.end is None or a.end.method!=b.end.method or
        a.end.players!=b.end.players):
        raise ValueError("Dolphin outcome differs from simulated outcome")
    return dict(frames=len(a.frames.id),fighters=len(a.frames.ports),followers=followers,
                visibility_differences=visibility_differences, object_addresses=object_addresses,
                item_updates=len(p.id.flatten()),
                stadium_updates=len(a.frames.stadium_transformation.event.flatten()),
                result=[int(player.placement) for player in b.end.players] if b.end.players else None)


def native(match, rows, out, verify=False, *, timer_enabled=True, no_contest=False):
    """Use the local headless player to record native playback."""
    return _capture(match, rows, out, verify, timer_enabled, no_contest, clean)


def failed_tech_control(match, rows, out, frame):
    """Verify a deliberately failed alternative to a clean demonstration.

    Require the predicted failed landing at this exact frame. This is only
    for an unfinished input experiment and cannot export a complete match.
    """
    if len(match.chars) != 2:
        raise ValueError("Expected a two-player control")

    def check(stats):
        if stats["miss_tech"] != [frame] or min(stats["stocks"]) == 0:
            raise ValueError(f"Expected only the failed landing on {frame} in an unfinished game")
        _check_execution(stats, [frame])

    return _capture(match, rows, out, True, True, True, check)


def _capture(match, rows, out, verify, timer_enabled, no_contest, check):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(prefix=".showmatch-", dir=out.parent) as temp:
        temp = Path(temp)

        def run(*args):
            subprocess.run(["python3", "-B", *map(str, args)], cwd=UTIL, check=True)

        raw = temp / "inputs.slp"
        last, stocks = write(match, rows, raw, timer_enabled=timer_enabled, no_contest=no_contest)
        run("capture.py", raw, temp / "record", -123, last, 0, 0, 1)
        candidate = temp / "native.slp"
        run("master.py", raw, temp / "record", candidate)
        check_inputs(match, rows[: last + 123], candidate, timer_enabled=timer_enabled)
        if len(match.chars)==2:
            print("Replay states matched",compare_states(raw,candidate))
            check(audit.report(candidate))
        if verify:
            for mode in (0, 1):
                dest = temp / f"play{mode}"
                run("capture.py", candidate, dest, -123, last, 0, mode, 1)
                run("compare_native.py", candidate, dest)
        os.link(candidate, out)
    return last, stocks


def clean(stats):
    _check_execution(stats, [])


def _check_execution(stats, expected_tech_misses):
    failures = {
        k: stats[k] for k in ["miss_lcancel", "rapid", "halo_wait"] if stats[k]
    }
    if stats["miss_tech"] != expected_tech_misses:
        failures["miss_tech"] = stats["miss_tech"]
    if failures:
        raise ValueError(f"Unclean sequence at export: {failures}")


def confirm_alternative(match, tape, folder, change, verify):
    """Keep only the main .slp. Save the second input tape and proof for analysis."""
    from timing import check_change

    alternative = np.load(folder / "alternative.npy", allow_pickle=False)
    check_change(tape, alternative, change)
    if verify:
        with TemporaryDirectory(prefix="showmatch-alternative-") as temp:
            output = Path(temp) / "verification.slp"
            last, stocks = native(match, alternative, output)
            stats = audit.report(output)
            if change["stock_loss"] != last or stocks[change["winner"]] != 1 or min(stocks) != 0:
                raise ValueError("Dolphin did not reproduce the alternate finish")
            return dict(
                verified="Dolphin",
                frames=stats["frames"],
                stocks=stats["stocks"],
                lcancel=stats["lcancel"],
                miss_lcancel=stats["miss_lcancel"],
                miss_tech=stats["miss_tech"],
                input_hash=audit.digest(folder / "alternative.npy"),
            )
    return dict(verified="simulator", input_hash=audit.digest(folder / "alternative.npy"))
