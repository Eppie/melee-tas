"""Shared, observable comparison metrics for generated and reference Slippi files."""

import hashlib
from pathlib import Path
import numpy as np
import peppi_py


def digest(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cancel_runs(frames, action, hitlag, hp, landing, grounded):
    """Identify full edge-to-edge aerial cycles from recorded states alone.

    An aerial must start on the frame after slipping off, connect during
    hitlag, land for exactly one frame and slip off again. Chain only if the
    following attack begins on the first frame after that same slip.
    """
    runs = []
    for j in [0, 1]:
        end = None
        for k in np.flatnonzero(landing[:, j]) + 1:
            a = int(action[k, j]) - 5
            start = k
            while start > 0 and action[start - 1, j] == a:
                start -= 1
            if start < 2 or start == k or action[start - 1, j] != 29:
                continue
            # A slip can start during jump squat or another grounded
            # action. Read collision status instead of listing animations.
            if not grounded[start-2,j] or grounded[start-1,j]:
                continue
            contact = np.flatnonzero((hitlag[start:k, j] > 0) & (hitlag[start:k, 1 - j] > 0))
            if not len(contact):
                continue
            t = int(contact[0] + start)
            if hp[t, 1 - j] > hp[t - 1, 1 - j]:
                target = "body"
            elif action[t, 1 - j] in (181, 205):
                target = "shield"
            else:
                continue
            if end != start - 1 or runs[-1]["target"] != target:
                runs.append(dict(player=j, target=target, hits=[], moves=[], landings=[]))
            runs[-1]["hits"].append(int(frames[t]))
            runs[-1]["moves"].append(a)
            runs[-1]["landings"].append(int(frames[k]))
            end = k + 1
    return runs


def run_links(frames, action, relative_speed):
    sticky = []
    boost = []
    charlie = []
    for j in range(2):
        a = action[:, j]
        previous = None
        for i in np.flatnonzero((a[:-1] == 20) & (a[1:] == 21) & (relative_speed[1:, j] < 0)) + 1:
            sticky.append(int(frames[i]))
            if i + 1 == len(a) or a[i + 1] != 19:
                continue
            boost.append(int(frames[i + 1]))
            if previous is not None:
                states = a[previous:i]
                changes = states[np.r_[True, states[:-1] != states[1:]]]
                if changes.tolist() == [19, 18, 20] and np.count_nonzero(states == 18) == 1:
                    charlie.append(int(frames[i + 1]))
            previous = i + 1
    return sorted(sticky), sorted(boost), sorted(charlie)


def stadium_events(g):
    """Frame, controller phase and target terrain in Slippi's 0x41 stream."""
    stage = g.frames.stadium_transformation
    if stage is None:
        return []
    return [
        (frame, phase, terrain)
        for frame, phases, types in zip(
            g.frames.id.to_pylist(), stage.event.to_pylist(), stage.type.to_pylist(), strict=True
        )
        for phase, terrain in zip(phases, types, strict=True)
    ]


def collision_damage(trace, pending=()):
    """Split new body hits from releases and delayed damage on each leader.

    A partner hit can set kind without changing the leader's percent.
    Self damage and offscreen ticks can do the reverse. A paid phantom
    can increase percent while neither player has an active hitbox.
    """
    prior = trace.p.action_id[:-1]
    change = np.diff(trace.p.percent, axis=0)
    gained = change > 0.001
    body = gained & np.isin(trace.h.kind[1:], (1, 2))
    # Mirror the throw fallback in stats.h. Other residual increases
    # without a recorded collision do not count as trades.
    held = ((prior >= 239) & (prior <= 243)) | (prior == 275)
    release = gained & (trace.p.hitstun[1:] > 0) & (held | (change > 1.01))
    credited = body | release
    for mark in pending:
        if mark["status"] != "paid":
            continue
        k = mark["resolved"] - int(trace.frame[0]) - 1
        if not 0 <= k < len(credited):
            continue
        j = mark["victim"]
        if trace.frame[k + 1] != mark["resolved"] or not np.isclose(
            change[k, j], mark["credited"], atol=1e-4, rtol=0
        ):
            raise ValueError("Delayed damage and trace do not match")
        credited[k, j] = True
    return body, credited


def trade_reactions(players, action, character):
    """Conservative fallback for a standalone Slippi file with no collision trace."""
    stunned = np.zeros_like(action, dtype=bool)
    for j, p in enumerate(players):
        flags = p.state_flags
        if flags is not None and len(flags) >= 4 and flags[3] is not None:
            stunned[:, j] = (np.asarray(flags[3].fill_null(0), dtype=np.uint8) & 2) != 0
    # Frozen victims and armored Yoshi can both take damage without stun.
    damaged = ((action >= 75) & (action <= 91)) | np.isin(action, (325, 326))
    return stunned | damaged | ((character == 14) & np.isin(action, (27, 28)))


def report(replay, *, trace=None, pending=()):
    g = peppi_py.read_slippi(str(replay))
    frames = np.asarray(g.frames.id)
    p = [port.leader.post for port in g.frames.ports]
    if len(p) != 2:
        raise ValueError("Expected two singles players")

    def col(key):
        return np.column_stack([np.asarray(getattr(slot, key)) for slot in p])

    action = col("state")
    hp = col("percent")
    stocks = col("stocks").astype(int)
    # Controllers can affect play at -39. The state on -40 is the baseline
    # for the first tick, including contacts before Slippi frame zero.
    valid = frames >= -40
    changes = np.diff(hp[valid], axis=0)
    damage = np.maximum(changes, 0).sum(0)
    rate = float(damage.sum() * 60 / max(1, len(changes)))
    together = (changes > 0.001).all(1)
    clock = frames[valid][1:]
    if trace is not None:
        if not (
            np.array_equal(trace.frame, frames[1:])
            and np.array_equal(trace.p.action_id, action[1:])
            and np.array_equal(trace.p.percent, hp[1:])
        ):
            raise ValueError("The collision trace is from a different replay")
        body, credited = collision_damage(trace, pending)
        used = trace.frame[:-1] >= -40
        np.testing.assert_array_equal(trace.frame[1:][used], clock)
        traded = body[used].all(1)
        impact_frames = clock[credited[used].any(1)]
        applied = np.where(credited[used], changes, 0).sum(axis=0)
        extra = {
            "trade_source": "simulated_hits",
            "impact_damage": applied.astype(float).round(2).tolist(),
            "impact_events": len(impact_frames),
        }
    else:
        receiving = trade_reactions(p, action, col("character"))
        traded = together & receiving[valid][1:].all(1)
        impact_frames = clock[(changes > 0.001).any(1)]
        extra = {"trade_source": "replay_reactions"}
    losses = stocks[1:] < stocks[:-1]
    ko = frames[1:][losses.any(1)]
    doubles = frames[1:][losses.all(1)]
    previous = action[:-2]
    now = action[1:-1]
    after = action[2:]

    def starts(a):
        return np.isin(action[1:], a) & (action[1:] != action[:-1])

    def dates(test):
        return frames[1 : len(test) + 1][np.any(test, 1)].astype(int).tolist()

    wall = np.isin(action[1:], [202, 203, 204]) & ~np.isin(action[:-1], [202, 203, 204])
    single = (previous != now) & (after == 29)
    landing = single & (now >= 70) & (now <= 74)
    slide = single & (now >= 199) & (now <= 201)
    pivot = (previous == 20) & (now == 18) & (after != 18)
    immediate = pivot & (((after >= 44) & (after <= 64)) | (after == 212) | (after >= 341))
    nil = (action[:-1] >= 25) & (action[:-1] <= 34) & (action[1:] == 14)
    relative = np.column_stack([np.asarray(slot.velocities.self_x_ground) for slot in p]) * col(
        "direction"
    )
    sticky, boost, charlie = run_links(frames, action, relative)
    ppc = cancel_runs(frames, action, col("hitlag"), hp, landing, col("airborne")==0)
    tdrop = []
    for t, j in zip(*np.where(starts([251]))):
        i = t + 1
        if (
            i >= 3
            and action[i - 3, j] in (245, 246)
            and action[i - 2, j] == 18
            and action[i - 1, j] == 20
            and 252 in action[i : i + 22, j]
        ):
            tdrop.append(int(frames[i]))
    grabs = starts([223, 226, 275])
    ps = starts([181]) & (np.diff(col("shield"), axis=0) > -0.75)
    lcancel = col("l_cancel")
    k = np.flatnonzero((changes > 0.001).any(1))
    attacks = frames[valid][k + 1]
    missed = dates(starts([183, 191, 247, 248]))
    clanks = dates(starts([237]))
    shields = dates(starts([181]))
    parry=dates(starts([345]) & (col("character")[1:]==14) &
                (col("hitlag")[1:,::-1]>col("hitlag")[:-1,::-1]))
    armor=dates((np.diff(hp,axis=0)>.001) & np.isin(action[1:],[27,28]) &
                (col("character")[1:]==14))
    jumps = dates(starts([203]))
    impact = sorted(
        set(
            impact_frames.tolist()
            + clanks
            + shields
            + parry
            + dates(grabs)
            + dates(starts([205]))
            + ko.tolist()
            + [-40]
        )
    )
    gaps = [(u, v) for u, v in zip(impact, impact[1:]) if v - u > 65 and u not in ko]
    return dict(
        frames=len(frames),
        stadium_events=stadium_events(g) if int(g.start.stage) == 3 else [],
        playable_ticks=len(changes),
        seconds=round(len(changes) / 60, 3),
        damage=damage.astype(float).round(1).tolist(),
        rate=round(rate, 3),
        stocks=stocks[-1].tolist(),
        damage_events=len(attacks),
        simultaneous_damage=clock[together].tolist(),
        trades=clock[traded].tolist(),
        **extra,
        ko=ko.tolist(),
        double=doubles.tolist(),
        ppc=ppc,
        tdrop=tdrop,
        sticky=sticky,
        boost_run=boost,
        charlie=charlie,
        wall=dates(wall),
        wall_jump=jumps,
        aerial_cancel=dates(landing),
        tech_slide=dates(slide),
        pivots=dates(pivot),
        pivot_attack=dates(immediate),
        nil=dates(nil),
        clank=clanks,
        shield=shields,
        powershield=dates(ps),
        parry=parry,
        armor=armor,
        shield_break=dates(starts([205])),
        miss_tech=missed,
        lcancel=(lcancel == 1).sum(0).tolist(),
        miss_lcancel=frames[(lcancel == 2).any(1)].tolist(),
        rapid=dates(starts([47])),
        halo_wait=int(np.count_nonzero(action == 13)),
        gaps=gaps,
    )


def brief(r):
    return {
        k: [len(r["hits"]) for r in v]
        if k == "ppc"
        else len(v)
        if isinstance(v, list)
        and k
        not in ["damage", "impact_damage", "stocks", "ko", "double", "gaps", "miss_tech", "miss_lcancel", "lcancel"]
        else v
        for k, v in r.items()
    }


if __name__ == "__main__":
    import sys

    for f in sys.argv[1:]:
        print(Path(f).name, brief(report(f)))
