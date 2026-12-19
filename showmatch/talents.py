"""Characterization experiments made from a fresh match with real inputs.

Run ./run talents.py --write to refresh the small search prior. A result is
one measured opportunity, never a claim about a character's maximum or a
promise that the option will still work from another position.
"""

import argparse
import functools
import json
import numpy as np

from arena import Engine, HERE, Match, blank
from capsules import reach
import roster

TABLE = HERE / "talents.json"
SPECIALS = {"neutral": (0, 0), "side": (80, 0), "up": (0, 80), "down": (0, -80)}


def state_path(a):
    return [int(v) for v in a[np.r_[True, a[1:] != a[:-1]]]]


def first(mask):
    return int(mask.argmax()) if mask.any() else None


def shot(e, step):
    # One action can create multiple objects. Trace the moving object
    # instead of mistaking a gun, held sword, or sign for its projectile.
    e.main.observe()
    items = e.main.current_frame[0]["items"]
    for item in items[items["exists"] != 0]:
        if item["owner"] != 0:
            continue
        sx, sy = float(item["vel_x"]), float(item["vel_y"])
        if abs(sx) + abs(sy) > 0.48:
            return dict(tick=step, kind=int(item["type"]), vx=round(sx, 2), vy=round(sy, 2))


def special(e, mode, *, length=69):
    snap = e.checkpoint()
    p = e.now.p[0]
    x, y = SPECIALS[mode]
    face = 1 if p.facing else -1
    raw = blank(length)
    raw.buttons[0, 0] = 512
    raw.main_x[0, 0] = face * x
    raw.main_y[0, 0] = y
    # Vary only steering. Check peak displacement and whether movement
    # occurs during an invulnerable/absent segment of the animation.
    pads = np.repeat(raw[None], length + 3, axis=0).view(np.recarray)
    i = np.arange(1, length)
    pads.buttons[i, i, 0] = 1024
    pads.main_x[-3:, 1:, 0] = np.array([80, -80, 0])[:, None]
    pads.main_y[-1, 1:, 0] = 80
    t, _ = e.run(pads)
    f = t.p[:, :, 0]
    a = f.action_id[0]
    if a[0] < 341:
        return
    finished = (a < 341) | (f.char_id[0] != p.char_id)
    limit = first(finished)
    duration = limit or length
    states = a[:duration]
    onset = (f.action_id[i, i] == 24) | (
        (f.jumps_left[i, i] < f.jumps_left[0, i]) & (f.action_id[i, i] != a[i])
    )
    cancel = first(onset & (i < duration) & (i < 24))
    if cancel is not None:
        cancel += 1
    proj = attack = None
    try:
        for tick in range(min(58, duration)):
            e.advance(raw[tick : tick + 1])
            if attack is None:
                boxes = reach(e, 0)
                if len(boxes):
                    attack = dict(
                        tick=tick,
                        reach=round(
                            float(np.max(abs(boxes[:, 0] - e.now.p[0].pos_x) + boxes[:, 3])), 2
                        ),
                    )
            if proj is None:
                proj = shot(e, tick)
            if attack and proj:
                break
    finally:
        e.rollback(snap)
    test = np.r_[0, np.arange(len(f) - 3, len(f))]
    dx = f.pos_x[test, :duration] - p.pos_x
    dy = f.pos_y[test, :duration] - p.pos_y
    elevated = (
        (f.hurtbox_state[test, :duration] != 0)
        | (f.invulnerable[test, :duration] != 0)
        | (f.present[test, :duration] == 0)
    )
    tag = dict(
        states=state_path(states),
        duration=duration,
        advance=round(float(np.max(abs(dx))), 1),
        rise=round(float(np.max(dy)), 1),
        steer=round(float(np.max(np.ptp(dx, axis=0))), 1),
        protected=int(elevated[0].sum()),
        phase=round(float(np.max(np.where(elevated, np.hypot(dx, dy), 0))), 1),
    )
    if attack:
        tag["attack"] = attack
    if proj:
        tag["shot"] = proj
    if cancel:
        tag["jump"] = cancel
    if np.any(f.char_id[0] != p.char_id):
        tag["transform"] = True
    return tag


def reflection(e):
    """Shoot from the other side. Require the same laser to change owner.
    No list of characters that ought to be able to reflect it is used.
    """
    raw = blank(1, 84)
    raw.buttons[0, 0, 1] = 512
    trace, _, flight = e.run(raw, follow=(55, -1))
    impact = first(trace.h.kind[0, :, 0] == 2)
    if not impact or not flight.exists[0, :impact].any():
        return {}
    phases = np.arange(1, min(36, impact))
    data = np.repeat(raw, len(phases) * 4, axis=0).view(np.recarray)
    for k, (x, y) in enumerate(SPECIALS.values()):
        r = k * len(phases) + np.arange(len(phases))
        data.buttons[r, impact - phases, 0] = 512
        data.main_x[r, impact - phases, 0] = x
        data.main_y[r, impact - phases, 0] = y
    t, _, lasers = e.run(data, follow=(55, -1))
    swap = (lasers.exists != 0) & (lasers.owner == 0)
    valid = swap.any(1) & (t.p.percent[:, -1, 0] == 0) & (lasers.owner == 1).any(1)
    results = {}
    for mode, active in zip(SPECIALS, valid.reshape((4, -1))):
        if active.any():
            results[mode] = phases[active].tolist()
    return results


def hover(e):
    """Compare down+jump against an equally early ordinary full jump."""
    d = blank(2, 44)
    d.buttons[:, :, 0] = 1024
    d.main_y[0, :, 0] = -80
    t, _ = e.run(d)
    a = t.p.action_id[:, :, 0]
    v = t.p.speed_y_self[:, :, 0]
    paused = (abs(v[0]) < 0.01) & (t.p.on_ground[0, :, 0] == 0) & (a[0] >= 341)
    if paused.sum() >= 10 and not np.array_equal(a[0], a[1]):
        return sorted(map(int, np.unique(a[0, paused])))
    return []


def lift(e):
    """Measure the rise of the first midair jump and the states it visits."""
    rows = blank(1, 68)
    rows.buttons[0, 0, 0] = 1024
    t, _ = e.run(rows)
    p = t.p[0, :, 0]
    awake = (p.jumps_left < e.now.p[0].jumps_left) & (p.on_ground == 0)
    if not awake.any():
        return 0.0, []
    return round(float(p.pos_y[awake].max() - e.now.p[0].pos_y), 2), state_path(p.action_id[awake])


def horizontal(c):
    """Fall through Stadium's side platform. Try to come back through
    it with an aerial jump and a completely horizontal air dodge.
    Record only immediate landings with appreciable horizontal speed.
    """
    with Engine(Match(3499, "POKEMON_STADIUM", (c, 22)), 2) as e:
        e.advance(blank(176))
        y = float(e.now.p[0].pos_y)
        hold = blank(1, 42)
        hold.main_y[0, :, 0] = -80
        t, _ = e.run(hold)
        fall = first(t.p.on_ground[0, :, 0] == 0)
        if fall is None or y < 10:
            return []
        delay, depth, side = np.indices((29, 28, 3)).reshape(3, -1)
        launch = fall + depth + 1
        dodge = launch + delay + 1
        n = len(launch)
        h = int(dodge.max()) + 1
        i = np.arange(n)
        data = blank(n, h)
        data.main_y[:, :, 0] = np.where(np.arange(h) < launch[:, None], -80, 0)
        data.main_x[:, :, 0] = np.where(np.arange(h) < launch[:, None], 0, (side[:, None] - 1) * 60)
        data.buttons[i, launch, 0] = 1024
        data.buttons[i, dodge, 0] = 32
        data.r[i, dodge, 0] = 140
        data.main_x[i, dodge, 0] = 80
        t, _ = e.run(data)
        p = t.p[:, :, 0]
        valid = (p.jumps_left[i, launch] < p.jumps_left[i, launch - 1]) & (
            p.on_ground[i, dodge - 1] == 0
        )
        valid &= (
            (p.action_id[i, dodge] == 43)
            & (p.on_ground[i, dodge] != 0)
            & (abs(p.speed_ground_x_self[i, dodge]) > 1)
        )
        valid &= abs(p.pos_y[i, dodge] - y) < 0.1
        return sorted(map(int, np.unique(delay[valid] + 1)))


def probe(e):
    e.reset()
    e.advance(blank(176))
    c = int(e.now.p[0].char_id)
    if c != e.match.chars[0]:
        raise ValueError("Fighter IDs differ")
    e.main.observe()
    prop = dict(
        jumps=int(e.now.p[0].jumps_left),
        partner=bool(e.main.current_frame[0]["followers"][0]["present"]),
        reflect=reflection(e),
        hover=hover(e),
        horizontal=horizontal(c),
    )
    ground = e.checkpoint()
    squat = roster.measurements(c)["squat"]
    try:
        for air, label in enumerate(("ground", "air")):
            if air:
                jump = blank(squat + 9)
                jump.buttons[:-1, 0] = 1024  # Release before the next press.
                e.advance(jump)
                prop["jump_rise"], prop["air_states"] = lift(e)
                if e.now.p[0].on_ground:
                    raise RuntimeError("Failed to jump")
            prop[label] = {}
            for mode in SPECIALS:
                tag = special(e, mode)
                if tag:
                    prop[label][mode] = tag
    finally:
        e.rollback(ground)
    return prop


@functools.lru_cache(1)
def table():
    result = json.loads(TABLE.read_text())
    if set(result) != {str(c) for c in roster.DISPLAY}:
        raise ValueError("Expected the singles roster")
    return result


def read(char):
    return table()[str(10 if int(char) == 11 else int(char))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("fighters", nargs="*", type=roster.fighter)
    args = p.parse_args()
    if args.fighters and args.write:
        p.error("A refresh must cover the entire roster")
    result = {}
    for c in args.fighters or sorted(roster.DISPLAY):
        with Engine(Match(3499, "FINAL_DESTINATION", (c, 22)), 2) as e:
            row = probe(e)
        result[str(c)] = row
        print(
            roster.SHORT[c],
            row
            if args.fighters
            else (
                row["jumps"],
                row["partner"],
                row["hover"],
                list(row["reflect"]),
                list(row["ground"]),
            ),
        )
    if args.write:
        TABLE.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
