"""Audit local decisions with different inputs for both players.

First replay the actual approach against several responses. Then give the
attacker a chance to adapt, starting one frame *after* the first difference
on defense. Cross the resulting pads back over the original response. A
clean escape in this test is evidence about one small window only.
"""

import numpy as np
from arena import blank, portable
import duels
import events as ev
import geometry
from initiative import difference, restore
import partners
import proposals as pr
import talents


def closer(origin, k, x, y, attacker=None):
    """How much of the original separation did the defender erase?

    Freeze the attacker at the start. A cross-through, a vertical launch
    and a horizontal approach can all have the same signed x displacement.
    """
    actor = origin[1 - k] if attacker is None else attacker
    ax, ay = actor["pos_x"], actor["pos_y"]
    before = np.hypot(origin["pos_x"][k] - ax, origin["pos_y"][k] - ay)
    return before - np.hypot(x - ax, y - ay)


def leads(closing, pursuit):
    return (closing >= 4.5) & (closing > 1.2 * pursuit)


def approach(origin, p, counts, z, k):
    """Fast estimate for search. Include returns before hitlag runs out."""
    j = 1 - k
    release = np.maximum(0, np.minimum(counts, int(origin["hitlag"][k])) - 2)
    at = p[np.arange(len(p)), release, k]
    closing = closer(origin, k, at.pos_x, at.pos_y)
    # Stride excludes launch movement. Give the pursuer credit for a
    # vertical chase too. The stock audit uses the actual path length.
    dy = p.pos_y[:, -1, j] - origin["pos_y"][j] if not origin["hitstun"][j] else 0
    pursuit = np.hypot(z.stride[:, j], dy)
    return closing, pursuit


def helping(origin, t, counts, z, k, edge):
    if origin["hitlag"][k] < 3 or abs(origin["pos_x"][k]) >= edge - 4 or origin["pos_y"][k] < -1:
        return False
    closing, pursuit = approach(origin, t.p, counts, z, k)
    defense = (z["flags"][:, k] & (ev.TECH | ev.PS | ev.WALL | ev.SLIDE | ev.METEOR | ev.LEDGE)) != 0
    return (
        (counts >= 3)
        & (z.dmg[:, k] > 0.1)
        & (z.dmg[:, 1 - k] == 0)
        & ~defense
        & leads(closing, pursuit)
    )


def windows(t):
    """Offer independent impacts. A throw release is a new starting point."""
    p = t.p
    a = p.action_id
    strike = (t.h.kind > 0) & (t.h.source == [1, 0])
    capture = np.isin(a, [223, 226, 275])
    shield = np.isin(a, [181, 205, 237, 238])
    capture[0] = shield[0] = False
    capture[1:] &= a[1:] != a[:-1]
    shield[1:] &= a[1:] != a[:-1]
    launch = np.zeros_like(capture)
    launch[1:] = (
        (a[:-1] >= 239) & (a[:-1] <= 243) & (p.hitstun[1:] > 0) & ((a[1:] < 239) | (a[1:] > 243))
    )
    contact = strike | capture
    loss = np.zeros(len(t), bool)
    loss[1:] = (p.stocks[1:] != p.stocks[:-1]).any(1)
    events = np.flatnonzero(loss | (contact | launch | shield).any(1))
    previous = 0
    for i, b in enumerate(events):
        b = int(b)
        start, previous = max(previous, b - 78), b
        if b - start < 6 or loss[b] or contact[b].sum() != 1 or launch[b].any():
            continue
        k = int(contact[b].argmax())
        j = 1 - k
        grab = bool(capture[b, k])
        if not grab and p.percent[b, k] - p.percent[b - 1, k] < 1:
            continue
        if (219 <= a[b, j] <= 222 or 239 <= a[b, k] <= 243) or not p.stocks[start].all():
            continue
        same = strike[start, k] and t.h.action[start, k] == t.h.action[b, k]
        if same and b - start <= 11:
            continue
        future = len(t) if i + 1 == len(events) else int(events[i + 1])
        ko = future < len(t) and loss[future] and p.stocks[future, k] < p.stocks[b, k]
        # Allow several frames of tracking after the scheduled interaction,
        # but do not mistake a later exchange for a valid substitute.
        until = min(len(t) - 1, b + 7, future - 1)
        yield start, b, until, k, grab, bool(ko)


def responses(e, source, k, impact):
    """Change one choice at a time. Keep the rest of the response intact."""
    p = e.last.p[0]
    j = 1 - k
    lag = int(p.hitlag[k])
    # A normal launch uses the sample made with hitlag == 2. Remove
    # earlier pulses without also replacing that DI/ASDI sample.
    release = lag - 2
    away = 1 if p.pos_x[k] >= p.pos_x[j] else -1
    names = ["chosen"]
    raw = [source]

    def vary(label):
        r = source.copy()
        raw.append(r)
        names.append(label)
        return r[:, k]

    if release > 0:
        ticks = min(impact, release)
        r = vary("no_early_sdi")
        for field in ("main_x", "main_y", "c_x", "c_y"):
            r[field][:ticks] = 0
        for direction, label in ((away, "out"), (-away, "in")):
            r = vary("sdi_" + label)
            r.main_x[:ticks] = 0
            r.main_y[:ticks] = 0
            r.main_x[:ticks:2] = direction * 80
            r.c_x[:ticks] = 0
            r.c_y[:ticks] = 0
    if 0 <= release < impact:
        for vertical in [-1, 1]:
            r = vary("di_low" if vertical < 0 else "di_high")
            r.main_x[release] = away * 56
            r.main_y[release] = vertical * 56
            r.c_x[release] = 0
            r.c_y[release] = vertical * 80
    if lag < impact:
        middle = lag + (impact - lag) // 2
        for onset, label in ((lag, "drift"), (middle, "brake")):
            r = vary(label)
            r.main_x[onset:impact] = away * 80 if onset == lag else 0
            portable(r[onset:impact])
        if lag + 5 <= impact:
            for x, label in ((0, "hold"), (80 * away, "retreat"), (-80 * away, "cross")):
                r = vary(label)
                r[lag:impact] = blank(1)[0, 0]
                r.main_x[lag:impact] = x
            r = vary("jump")
            r.main_x[lag:impact] = away * 80
            r.main_y[lag:impact] = 0
            r.buttons[lag:impact:4] = 1024
            r = vary("block")
            first = max(lag, impact - 3)
            r[first:impact] = blank(1)[0, 0]
            r.buttons[first:impact] = 64
            r.l[first:impact] = 140
            if p.hitstun[k] or not p.on_ground[k]:
                for x, label in ((away, "roll"), (0, "tech")):
                    r = vary(label)
                    r.buttons[lag] |= 64
                    r.l[lag] = 140
                    r.main_x[lag:impact] = x * 80
                    r.main_y[lag:impact] = 0
    return names, np.stack(raw).view(np.recarray)


def outcomes(e, raw, t, m, k):
    """Count a hit or grab only if it precedes an interruption by the other player."""
    j = 1 - k
    a = t.p.action_id
    caught = np.isin(a, [223, 226, 275])
    caught[:, 1:] &= a[:, 1:] != a[:, :-1]
    caught[:, 0] &= a[:, 0] != e.now.p["action_id"]
    impact = caught | ((t.h.kind != 0) & (t.h.source == [1, 0]))
    at = np.where(impact.any(1), impact.argmax(1) + 1, m[:, None] + 1)
    hit = (at[:, k] <= m) & (at[:, k] <= at[:, j])
    counter = (at[:, j] <= m) & (at[:, j] <= at[:, k])
    z = ev.measure(e.last, t, m, threads=e.threads)
    allowed = (z.miss == 0) & (z.halo == 0) & (z.death_at == 0)
    # Going low is reasonable during a recovery. Simply jumping off a
    # safe floor or missing a tech doesn't demonstrate a defense.
    if e.now.p[k].on_ground:
        allowed[:, k] &= (t.p.pos_y[:, -1, k] >= -5) | (t.p.action_id[:, -1, k] == 253)
    damage = np.where(hit, z.dmg[:, k], 0.0)
    return hit, counter, allowed, damage


def answer(e, rng, k, source, other, work, n):
    """Produce a two-by-two input witness after the defender revealed a choice."""
    j = 1 - k
    diff = np.flatnonzero(source[:, k] != other[:, k])
    if not len(diff):
        return
    after = int(diff[0]) + 1
    span = len(source) - after
    if span < 5:
        return
    n = work.fit(n, span + 2 * len(source))
    if n < 6:
        return
    snap = e.checkpoint()
    try:
        t = e.advance(other[:after])
        if t.done[-1] or t.h.kind.any():
            return
        # The observed defensive input is known. The proposed attack
        # may use the changed position only from the following frame.
        data = np.repeat(other[None, after:], n, axis=0)
        s = pr.propose(rng, n)
        s.style[:, k] = -2
        s.delay[:, j] = rng.choice([0, 0, 0, 1, 2, 3], n)
        s.objective[::2, j] = pr.PURSUE
        s.style[1::2, j] = -2
        e.run(data, scripts=s)
        for i in range(1, n, 2):
            r = data[i, :, j]
            toward = 1 if e.now.p[k].pos_x > e.now.p[j].pos_x else -1
            start = int(rng.integers(0, max(1, span - 4)))
            length = int(rng.integers(2, max(4, span - start + 1)))
            r.main_x[start : start + length] = toward * int(rng.choice([-80, 0, 26, 80, 80]))
        duels.clamp(data[:, :, j])
    finally:
        e.rollback(snap)
    paired = np.repeat(np.stack([other, source]), n, axis=0).view(np.recarray)
    paired[:, after:, j] = np.tile(data[:, :, j], (2, 1))
    t, m = e.run(paired)
    hit, counter, allowed, damage = outcomes(e, paired, t, m, k)
    converts = hit[:n] & ~counter[:n] & allowed[:n, j] & (damage[:n] >= 3)
    if not converts.any():
        return
    escapes = ~hit[n:] & allowed[n:, k]
    value = 40.0 * escapes + 5.0 * counter[n:] + np.minimum(25, damage[:n])
    a = int(np.argmax(np.where(converts, value, -1)))
    first = int(e.now.frame) + 1
    return dict(
        reveal=first + after - 1,
        alternative_damage=round(float(damage[a]), 2),
        original_escapes=bool(escapes[a]),
        counters=bool(counter[n + a]),
        original_damage=round(float(damage[n + a]), 2),
        connects=int(converts.sum()),
        samples=n,
        attack=difference(paired[a], source, first, j),
        defense=difference(other, source, first, k),
    )


def test(e, rng, rows, t, window, work, width):
    a, b, stop, k, grab, ko = window
    j = 1 - k
    # Index zero in t is the checkpoint just before rows[0].
    source = rows[a:stop]
    names, raw = responses(e, source, k, b - a)
    if work.fit(len(raw), len(source)) < len(raw):
        return
    pair = talents.read(e.match.chars[j])["partner"] and not grab
    trials, m, *extra = e.run(raw, partners=pair)
    if m[0] != len(source) or trials[0, b - a - 1].tobytes() != t[b].tobytes():
        raise RuntimeError(f"Decision control differs on frame {t.frame[b]}")
    hit, counter, allowed, damage = outcomes(e, raw, trials, m, k)
    if not hit[0]:
        return
    p = t.p
    edge = geometry.layout(t[a]).edge
    exposed = bool(abs(p.pos_x[a, k]) > edge - 4 or p.pos_y[a, k] < -1)
    origin = float(p.pos_x[a, j] - p.pos_x[a, k])
    travel = abs(float(p.pos_x[b, j] - p.pos_x[a, j]))
    lag = min(int(p.hitlag[a, k]), b - a)
    sdi = min(a + max(0, lag - 1), b)
    inward = float(np.sign(origin) * (p.pos_x[sdi, k] - p.pos_x[a, k])) if abs(origin) > 2.5 else 0
    path = p[a : b + 1, j]
    member = "leader"
    if pair:
        follower = extra[0][0, : b - a]
        owner = int(partners.owners(t.h[b], p[b], follower[-1])[k])
        member = ("leader", "follower", "unknown")[owner]
        if owner == 1:
            e.main.observe()
            first = e.main.current_frame[0]["followers"][j : j + 1]
            path = np.concatenate([first, follower[:, j]]).view(np.recarray)
            if not path.present.all():
                member = "unknown"
    closing = float(closer(p[a], k, p.pos_x[sdi, k], p.pos_y[sdi, k], path[0]))
    mobile = (path.hitlag[:-1] == 0) & (path.hitstun[:-1] == 0)
    steps = np.hypot(np.diff(path.pos_x), np.diff(path.pos_y))
    pursuit = float(steps[mobile].sum())
    free = t.p.action_id[a + lag : b, k]
    contested = bool(
        np.any(
            ((free >= 44) & (free <= 69))
            | (free >= 341)
            | ((free >= 178) & (free <= 182))
            | ((free >= 199) & (free <= 204))
            | ((free >= 212) & (free <= 222))
            | np.isin(free, [252, 253, 237, 238])
        )
    )
    # Only count different physical results. A different controller value
    # during an uninterruptible animation is not a new way to win.
    different = (
        (trials.p.action_id[:, :, k] != trials.p.action_id[0, :, k])
        | (np.abs(trials.p.pos_x[:, :, k] - trials.p.pos_x[0, :, k]) > 0.2)
        | (np.abs(trials.p.pos_y[:, :, k] - trials.p.pos_y[0, :, k]) > 0.2)
    )
    usable = allowed[:, k] & different.any(1)
    escaped = ~hit & usable
    plain = next((q for q, name in enumerate(names) if name == "no_early_sdi"), None)
    spared = bool(plain is not None and escaped[plain])
    reply = None
    if escaped.any() and width:
        # Prefer an escape that would cast doubt on a suspicious hit.
        ix = np.arange(len(raw))
        merit = (plain == ix) * 7.0 + 3.0 * counter + 1.0 / (ix + 1)
        q = int(np.argmax(np.where(escaped, merit, -1)))
        reply = answer(e, rng, k, source, raw[q], work, width)
        if reply:
            reply["option"] = names[q]
    switch = bool(reply and reply["original_escapes"])
    from_floor = bool(p.on_ground[a, k] and abs(float(p.pos_x[a, k])) < edge - 1)
    walked_off = bool(
        from_floor
        and abs(float(p.pos_x[b, k])) > edge + 5
        and p.pos_y[b, k] < 0
        and not p.hitstun[a, k]
    )
    runoff = walked_off and any(escaped[q] for q, x in enumerate(names) if x in ("hold", "brake"))
    # Keep the old horizontal flag for reviewing previous runs side by side.
    fed = bool((spared and inward >= 4.5 and travel < 6 and not exposed) or (runoff and travel < 5))
    suspicious = bool(fed and not switch and not contested)
    helped = bool(
        not switch
        and member != "unknown"
        and not contested
        and ((spared and leads(closing, pursuit) and not exposed) or (runoff and pursuit < 5))
    )
    return dict(
        start=int(t.frame[a]),
        hit=int(t.frame[b]),
        through=int(t.frame[stop]),
        attacker=j,
        member=member,
        grab=grab,
        move=int(t.h.action[b, k]),
        ko=ko,
        damage=round(float(damage[0]), 2),
        travel=round(travel, 2),
        toward=round(inward, 2),
        closing=round(closing, 2),
        pursuit=round(pursuit, 2),
        helped=helped,
        exposed=exposed,
        contested=contested,
        options=int(usable.sum()),
        escapes=[names[i] for i in np.flatnonzero(escaped)],
        counters=[names[i] for i in np.flatnonzero(escaped & counter)],
        suspicious=suspicious,
        switch=switch,
        reply=reply,
    )


def check(e, rows, *, cap=115000, width=40):
    saved = e.checkpoint()
    work = duels.Budget(e, cap)
    try:
        rows = rows.view(np.recarray)
        before = e.last.copy()
        trace = e.advance(rows)
        if len(trace) != len(rows):
            raise ValueError("Inputs continue past the finish")
        t = np.concatenate([before, trace]).view(np.recarray)
        e.rollback(saved)
        candidates = list(windows(t))
        cursor = 0
        checks = []
        for i, window in enumerate(candidates):
            a, b, stop, k, _, _ = window
            if cursor < a:
                e.advance(rows[cursor:a])
                cursor = a
            rng = np.random.default_rng([e.match.seed, int(t.frame[b]) + 123, k])
            # Share a limited budget across the whole stock. Give a
            # potential finishing blow enough room to run a reply.
            cost = max(0, (cap - work.used) // max(1, len(candidates) - i) - 16 * (stop - a))
            size = min(width, cost // (3 * (stop - a)))
            row = test(e, rng, rows, t, window, work, size)
            if row:
                checks.append(row)
        return dict(checks=checks, frames=work.used, skipped=len(candidates) - len(checks))
    finally:
        e.rollback(saved)


def verify(e, tape, row):
    """Replay all four combinations of the two short controller differences."""
    reply = row["reply"]
    j = row["attacker"]
    k = 1 - j
    first = row["start"] + 1
    if (
        min(x[0] for x in reply["defense"]) != reply["reveal"]
        or min(x[0] for x in reply["attack"]) <= reply["reveal"]
    ):
        raise ValueError("Attacker anticipated the defensive choice")
    snap = e.checkpoint()
    try:
        offset = row["start"] - int(e.now.frame)
        if offset < 0 or offset + row["through"] - row["start"] > len(tape):
            raise ValueError("Proof extends outside tape")
        e.advance(tape[:offset])
        source = tape[offset : offset + row["through"] - row["start"]]
        other = restore(source, first, k, reply["defense"])
        raw = np.stack(
            [
                source,
                other,
                restore(other, first, j, reply["attack"]),
                restore(source, first, j, reply["attack"]),
            ]
        )
        t, m = e.run(raw)
        hit, counter, ok, dmg = outcomes(e, raw, t, m, k)
        return bool(
            hit[0]
            and not hit[1]
            and ok[1, k]
            and hit[2]
            and not counter[2]
            and ok[2, j]
            and abs(float(dmg[2]) - reply["alternative_damage"]) < 0.011
            and (not hit[3] and ok[3, k]) == reply["original_escapes"]
            and abs(float(dmg[3]) - reply["original_damage"]) < 0.011
        )
    finally:
        e.rollback(snap)


def adjust(data):
    checks = data["checks"]
    # Repetition cannot increase the reward. Never assume that an
    # untested option is weak or that any escape makes a combo bad.
    signal = max((5.0 + 3 * x["ko"] for x in checks if x["switch"]), default=0)
    penalty = sum(27.0 if x["ko"] else 14.0 for x in checks if x.get("helped", x["suspicious"]))
    return signal - min(40, penalty)
