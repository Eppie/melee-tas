"""Turn the calibration experiments into proposals at the current position.

The profile is only used to decide what to try. A label requires observing
the action, resource use, item or follower in this specific simulation.
"""

import numpy as np
from arena import blank
import duels
import delayed
import events as ev
import geometry
import partners
import talents
from initiative import Start, clean, difference, spread
import proposals as pr

ORDERS = (
    "shot",
    "reflection",
    "interrupt",
    "partner",
    "hover",
    "flight",
    "returning",
    "horizontal",
    "transit",
    "setup",
)


def switches(char):
    props = talents.read(char)
    return {
        a
        for label in ("ground", "air")
        for mode in props[label].values()
        if mode.get("jump")
        for a in mode["states"]
    }


def profiles(e):
    return [talents.read(p.char_id) for p in e.now.p]


def choose(e, data):
    p = e.last.p[0]
    out = []
    gap = abs(float(p.pos_x[0] - p.pos_x[1]))
    edge = geometry.layout(e.now).edge
    for j, c in enumerate(data):
        if c["hover"] or c["partner"] or c["jumps"] > 2:
            out.append((j, "movement"))
        if c["horizontal"] and (geometry.layout(e.now).platform_ends or abs(p.pos_x[j]) > edge - 8):
            out.extend([(j, "land")] * (1 + int(len(c["horizontal"]) >= 8)))
        if p.pos_y[j] < -2 or abs(p.pos_x[j]) > edge + 2:
            out.append((j, "return"))
        for direction in talents.SPECIALS:
            modes = [c[label][direction] for label in ("ground", "air") if direction in c[label]]
            if any("jump" in tag for tag in modes):
                out.extend([(j, direction)] * (3 if gap < 26 else 1))
            if any("shot" in tag and tag["shot"]["tick"] < 38 for tag in modes):
                out.extend([(j, direction)] * (3 if gap > 24 else 1))
            if any(tag.get("phase", 0) > 20 for tag in modes) and gap > 21:
                out.append((j, direction))
    return out


def targeted(e, rng, work, batch, data, *, fast, through=False):
    """Replace one approach at a time, from an actionable frame in this branch.
    The other port responds to its new opponent in the simulator.
    """
    pool = choose(e, data)
    if through:
        # Launches can survive a body hit. Only spend a second roll if
        # the experiments found an actual moving object for this action.
        pool = list(
            dict.fromkeys(
                (j, mode)
                for j, mode in pool
                if any("shot" in data[j][g].get(mode, {}) for g in ("air", "ground"))
            )
        )
    if not pool:
        return
    steps = 100 if through else 82
    limit = (188 if fast else 640) if through else (620 if fast else 1780)
    n = work.fit(limit, steps)
    if n < 60:
        return
    pads, t, m, z = batch[:4]
    ids = rng.integers(0, len(pads), n)
    plan = rng.integers(0, len(pool), n)
    actor = np.array([pool[q][0] for q in plan])
    mode = np.array([pool[q][1] for q in plan])
    row = np.arange(n)
    s = pr.propose(rng, n)
    s.delay = rng.choice([0, 0, 0, 1, 1, 2, 3, 5, -1], s.shape)
    s.objective[row, actor] = pr.SIGNATURE
    s.objective[row[mode == "return"], actor[mode == "return"]] = pr.HOMING
    land = row[mode == "land"]
    s.objective[land, actor[land]] = pr.WAVELAND
    s.style[land, actor[land]] = rng.choice(
        [pr.DROP, pr.MOON, pr.MOON, pr.HOP, pr.WAVE, pr.FULL], len(land)
    )
    inputs = blank(n, steps)
    # Include the current state and use only observations up to the
    # point where we depart from a previously simulated approach.
    slots = min(42, t.shape[1])
    times = np.arange(slots)
    projected = t.p[ids[:, None], times, actor[:, None]]
    state = np.empty_like(projected).view(np.recarray)
    state[:, 0] = e.now.p[actor]
    state[:, 1:] = projected[:, :-1]
    a = state.action_id
    open_ = (
        ((a >= 14) & (a <= 23))
        | ((a >= 25) & (a <= 34))
        | ((a >= 39) & (a <= 42))
        | ((a >= 75) & (a <= 91))
        | (a == 244)
        | (a == 245)
        | (a == 246)
    )
    ok = open_ & (state.hitlag == 0) & (state.hitstun == 0) & (times < m[ids, None])
    score = rng.random(ok.shape)
    other = np.empty_like(state.pos_x)
    other[:, 0] = e.last.p.pos_x[0, 1 - actor]
    other[:, 1:] = t.p.pos_x[ids[:, None], times[:-1], 1 - actor[:, None]]
    dx = other - state.pos_x
    for j, prop in enumerate(data):
        for key, entry in prop["ground"].items():
            cancel = (actor == j) & (mode == key)
            if "jump" in entry:
                score[cancel] -= np.clip(np.abs(dx[cancel]) * 0.056, 0, 2.2)
            elif "shot" in entry:
                score[cancel] += 0.42 * (state.on_ground[cancel] == 0)
    at = np.where(ok, score - 0.012 * times, -np.inf).argmax(1)
    fixed = ok.any(1) & np.isin(mode, list(talents.SPECIALS))
    # No special input replaces a jump, tech or DI that has already happened.
    before = (times < at[:, None]) & fixed[:, None]
    rows, ticks = np.nonzero(before)
    inputs[rows, ticks, actor[rows]] = pads[ids[rows], ticks, actor[rows]]
    distance = dx[row, at]
    direction = np.where(distance >= 0, 1, -1)
    hint = rng.choice([-80, -44, 0, 0, 44, 80, 80, 80], n)
    future = np.arange(steps)[None, :] - at[:, None]
    released = future >= 1
    for name, (x, y) in talents.SPECIALS.items():
        selected = row[fixed & (mode == name)]
        if not len(selected):
            continue
        p = actor[selected]
        s.style[selected, p] = -2
        key = selected, at[selected], p
        inputs.buttons[key] = 512
        inputs.main_x[key] = direction[selected] * x
        inputs.main_y[key] = y
        if name == "up":
            inputs.main_x[key] = direction[selected] * rng.choice([0, 20, 31], len(selected))
            inputs.main_y[key] = 73
        k, tick = np.nonzero(released[selected])
        v = selected[k]
        loc = v, tick, actor[v]
        inputs.main_x[loc] = direction[v] * hint[v]
        if name == "up":
            inputs.main_y[loc] = np.where(future[v, tick] < 26, rng.choice([0, 43, 70], n)[v], 0)
        # Release chargeable specials and try an early moving follow-up.
        # Jump then strike toward, away from, above or below the target.
        resume = rng.integers(6, 36, n)
        when = future[v, tick] - resume[v]
        press = (when >= 0) & (when % 6 == 0)
        inputs.buttons[v[press], tick[press], actor[v[press]]] = 1024
        attack = (when >= 4) & (when % 6 == 4)
        angles = rng.integers(0, 4, n)
        inputs.c_x[v[attack], tick[attack], actor[v[attack]]] = (
            np.array([80, -80, 0, 0])[angles[v[attack]]] * direction[v[attack]]
        )
        inputs.c_y[v[attack], tick[attack], actor[v[attack]]] = np.array([0, 0, 80, -80])[
            angles[v[attack]]
        ]
        trigger = (when >= 0) & (when % 6 == 3)
        inputs.l[v[trigger], tick[trigger], actor[v[trigger]]] = 79
    duels.clamp(inputs)
    if through:
        t, m = e.run(inputs, scripts=s)
        return inputs, t, m
    want = any(d["partner"] for d in data)
    result = e.run(inputs, stop=1, scripts=s, partners=want)
    t, m = result[:2]
    z = ev.measure(e.last, t, m, threads=e.threads)
    return inputs, t, m, z, result[2] if want else None


def item(e, rows, k):
    """Confirm even a projectile that vanishes on the frame of impact."""
    snap = e.checkpoint()
    hits = e.main.record_item_hits()[0]
    try:
        t = e.advance(rows)
        hit = hits[k]
        if len(t) == len(rows) and int(t.h.kind[-1, k]) == 2 and hit["valid"] and hit["owner"] == 1 - k:
            return dict(kind=int(hit["type"]), spawn=int(hit["spawn_id"]))
    finally:
        e.rollback(snap)


def flat_ground(inputs, p):
    """Tick of the immediate landing out of the double jump, or -1."""
    a = p.action_id
    pressed = (inputs["r"] >= 45) | (inputs["l"] >= 45) | ((inputs["buttons"] & 96) != 0)
    valid = (a[:, 1:] == 43) & np.isin(a[:, :-1], [27, 28]) & (p.on_ground[:, 1:] != 0)
    valid &= (abs(inputs["main_x"][:, 1:]) == 80) & (inputs["main_y"][:, 1:] == 0) & pressed[:, 1:]
    valid &= abs(p.speed_ground_x_self[:, 1:]) > 1
    return np.where(valid.any(1), valid.argmax(1) + 1, -1)


def passage(prop, p):
    """A protected special actually carries the player to another location."""
    states = [state for mode in prop["air"].values() if mode["phase"] > 20 for state in mode["states"]]
    if not states:
        return np.zeros(len(p), dtype=bool)
    active = np.isin(p.action_id, states)
    protected = (p.hurtbox_state != 0) | (p.invulnerable != 0) | (p.present == 0)
    rows = np.arange(len(p))
    start = active.argmax(1)
    end = p.shape[1] - 1 - np.argmax(active[:, ::-1], 1)
    distance = np.hypot(
        p.pos_x[rows, end] - p.pos_x[rows, start], p.pos_y[rows, end] - p.pos_y[rows, start]
    )
    return (active & protected).any(1) & (distance >= 19) & (end < p.shape[1] - 1)


def extra_jump(prop, initial, p, m):
    """Find a rising jump beyond the normal second jump in the current flight."""
    prev = np.empty_like(p.jumps_left, dtype=np.int16)
    prev[:, 0] = initial.jumps_left
    prev[:, 1:] = p.jumps_left[:, :-1]
    valid = (p.jumps_left == prev - 1) & (p.jumps_left <= prop["jumps"] - 3)
    valid &= (p.speed_y_self > 0) & (p.on_ground == 0) & (p.hitstun == 0)
    valid &= np.arange(p.shape[1]) < m[:, None]
    return np.where(valid.any(1), valid.argmax(1), -1)


def recovery(stage, initial, last, flags):
    exposed = abs(float(initial.pos_x)) > stage.edge + 2 or initial.pos_y < -5
    return exposed & (
        ((abs(last.pos_x) < stage.edge - 1) & (last.pos_y > -1)) | ((flags & ev.LEDGE) != 0)
    )


def select(e, batch, profiles, width, *, generic=False):
    d, t, m, z = batch[:4]
    followers = batch[4] if len(batch) > 4 else None
    f = t.p
    n = len(m)
    idx = np.arange(n)
    frames = np.arange(t.shape[1])[None, :]
    alive = frames < m[:, None]
    k = z.dmg.argmax(1)
    j = 1 - k
    final = t.h[:, -1]
    ok = clean(z) & (m <= 78) & (z.dmg[idx, k] > 0) & (z.dmg[idx, j] == 0)
    # Item impacts have source=255 in the compact damage record. Read
    # the serial winning item below before crediting either controller.
    ok &= ((final.kind[idx, k] == 1) & (final.source[idx, k] == j)) | (final.kind[idx, k] == 2)
    if not ok.any():
        return []
    move = z.move[idx, k]
    flags = z["flags"]
    p = f[:, -1]
    stage = geometry.layout(e.now)
    reach = z.stride[idx, j]
    active = (flags[idx, j] & (ev.PIVOT | ev.MOON | ev.NIL | ev.EC | ev.WAVE | ev.LEDGEDASH)) != 0
    resisted = (flags[idx, k] & (ev.TECH | ev.SLIDE | ev.METEOR | ev.WALL | ev.LEDGE)) != 0
    priority = (
        0.75 * active
        + 1.3 * resisted
        + np.minimum(2.0, reach * 0.085)
        - 0.044 * m
        - 0.55 * z.idle.sum(1)
    )
    priority -= z.whiff.sum(1) * 1.3
    family = np.full(n, "", dtype="U14")
    if generic:
        # Slow, weak or otherwise unremarkable starters can buy a
        # platform collision or a very early next turn.
        proximity = np.abs(p.pos_x[:, 0] - p.pos_x[:, 1]) < 28
        low = np.abs(p.pos_y[:, 0] - p.pos_y[:, 1]) < 18
        below = np.stack(
            [
                geometry.below(t[:, -1], p.pos_x[:, q], p.pos_y[:, q], allow=4, stage=stage)
                for q in range(2)
            ],
            axis=1,
        )
        height = p.pos_y - below
        falling = (height[idx, j] < 7) & (height[idx, j] >= -2) & (p.speed_y_self[idx, j] < -0.3)
        corner = (abs(abs(p.pos_x[idx, k]) - stage.edge) < 10) & (p.pos_y[idx, k] < 13)
        weak = z.dmg.sum(1) < 8.3
        soft = low & proximity & (weak | falling) & (p.hitstun[idx, k] >= 6)
        family[soft | corner] = "setup"
        priority += 0.7 * falling + 0.5 * weak
    flat = np.full(n, -1, dtype=int)
    jump = flat.copy()
    owners = None
    if followers is not None:
        owners = partners.owners(final, p, followers[idx, m - 1])
    for port, prop in enumerate(profiles):
        used = j == port
        a = f.action_id[:, :, port]
        p0 = e.now.p[port]
        if prop["jumps"] > 2:
            tick = extra_jump(prop, p0, f[:, :, port], m)
            good = used & (tick >= 0)
            family[good] = "flight"
            jump[good] = tick[good]
        if prop["horizontal"] and t.shape[1] > 1:
            when = flat_ground(d[:, : t.shape[1], port], f[:, :, port])
            good = used & (when >= 0) & (when < m - 1)
            family[good] = "horizontal"
            flat[good] = when[good]
        transit = passage(prop, f[:, :, port])
        family[used & transit] = "transit"
        if prop["hover"]:
            hover = (np.isin(a, prop["hover"]) & alive).any(1)
            family[used & hover] = "hover"
        if prop["partner"] and owners is not None:
            family[used & (owners[:, 1 - port] == 1)] = "partner"
        cancels = switches(int(p0.char_id))
        if cancels:
            family[used & np.isin(move, list(cancels))] = "interrupt"
        family[used & recovery(stage, p0, p[:, port], flags[:, port])] = "returning"
    family[final.kind[idx, k] == 2] = "shot"
    ok &= family != ""
    priority += np.where(family == "setup", 0.0, 1.4)
    shots = family == "shot"
    priority += 0.8 * shots * (reach > 8)
    result = []
    groups = np.unique(family, return_inverse=True)[1]
    for q in duels.diverse(ok, priority, [groups, j, move, m // 9], width * 2):
        actor = int(j[q])
        v = int(k[q])
        name = str(family[q])
        rows = duels.clamp(d[q, : m[q]].copy())
        evidence = dict(
            origin=name,
            contact=int(t.frame[q, -1]),
            player=actor,
            starter=int(move[q]),
            damage=round(float(z.dmg[q, v]), 2),
            travel=round(float(reach[q]), 2),
        )
        if name == "shot":
            info = item(e, rows, v)
            if not info:
                continue
            evidence.update(info)
        if name == "horizontal":
            at = flat[q]
            evidence.update(
                landing=int(t.frame[q, at]),
                velocity=round(float(f.speed_ground_x_self[q, at, actor]), 3),
            )
        if name == "flight":
            evidence.update(jump=int(t.frame[q, jump[q]]))
        if name == "partner":
            evidence.update(
                leader=int(p.action_id[q, actor]),
                follower=int(followers.action_id[q, m[q] - 1, actor]),
                member=1,
            )
        result.append(Start(rows, actor, evidence, float(priority[q])))
    return result


def starts(e, rng, work, batch, *, width=5, fast=False):
    props = profiles(e)
    direct = select(e, batch, props, width)
    trial = targeted(e, rng, work, batch, props, fast=fast)
    if trial:
        direct += select(e, trial, props, width)
    # Early copies of one laser or the same pairing of moves are one
    # opportunity, irrespective of the number of launch offsets sampled.
    shots = [q for q in direct if q.family == "shot"]
    crosses = reflections(e, rng, shots, props, work, limit=width) if shots else []
    picks = spread(crosses + direct, width, lambda q: (q.actor, q.family, q.evidence["starter"]))
    return picks


def can_delay(e):
    data = profiles(e)
    return any(
        "shot" in data[j][group].get(mode, {})
        for j, mode in choose(e, data)
        for group in ("air", "ground")
    )


def late(e, rng, work, batch, props, *, fast):
    """Follow a projectile beyond the first body hit, with its own frame allowance."""
    mark = work.used
    test = targeted(e, rng, work, batch, props, fast=fast, through=True)
    starts = delayed.opportunities(e, test, work, item) if test else []
    work.note("delayed", cost=work.used - mark, found=len(starts))
    return starts


def reflections(e, rng, shots, props, work, *, limit):
    """Try the measured reflector window on an actual incoming shot.
    Check the spawn and keep the shooter's existing inputs throughout.
    """
    result = []
    for shot in shots[:limit]:
        j = 1 - shot.actor
        proof = shot.evidence
        modes = props[j]["reflect"]
        if not modes:
            continue
        t0 = len(shot.rows)
        options = [(mode, i) for mode, ages in modes.items() for i in ages if i < t0]
        if not options:
            continue
        n = work.fit(len(options), t0)
        if not n:
            break
        options = options[:n]
        rows = np.repeat(shot.rows[None], n, axis=0).view(np.recarray)
        for i, (mode, wait) in enumerate(options):
            x, y = talents.SPECIALS[mode]
            before = t0 - 1 - wait
            rows[i, before:, j] = blank(1)[0, 0]
            rows.buttons[i, before, j] = 512
            rows.main_x[i, before, j] = x * (1 if e.now.p[j].facing else -1)
            rows.main_y[i, before, j] = y
        t, m, f = e.run(rows, follow=(proof["kind"], proof["spawn"]))
        z = ev.measure(e.last, t, m, threads=e.threads)
        swaps = (f.owner == j) & (f.exists != 0)
        valid = swaps.any(1) & ((f.owner == shot.actor) & (f.exists != 0)).any(1) & clean(z)
        valid &= (z.dmg.sum(1) == 0) & ~((z["flags"] & (ev.GRAB | ev.PS)) != 0).any(1)
        if not valid.any():
            continue
        q = int(np.flatnonzero(valid)[0])
        mode, age = options[q]
        when = int(swaps[q].argmax())
        result.append(
            Start(
                rows[q].copy(),
                j,
                dict(
                    origin="reflection",
                    contact=proof["contact"],
                    player=j,
                    starter=int(t.p.action_id[q, when, j]),
                    kind=proof["kind"],
                    spawn=proof["spawn"],
                    mode=mode,
                    earlier=age,
                    ownership=int(t.frame[q, when]),
                    control=difference(shot.rows, rows[q], int(e.now.frame) + 1, j),
                ),
                shot.priority + 4.0,
            )
        )
    return result
