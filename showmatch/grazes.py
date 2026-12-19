"""Turn the edge of a real attack into time for the other fighter to counter.

First vary a single horizontal sample on the threatened port. Resolve the
transition between a full hit and a miss to one raw stick unit. Carry the
new decision into both players' next attacks. The final replay audit can
inspect the exact pending damage in the simulator after playback ends.
"""

import numpy as np

import capsules
import duels
from contests import Route


def sources(rng, batch, limit):
    """Prioritize attacks already in progress and early changes to aerial drift."""
    data, obs, counts, z = batch
    active = obs.h.kind[:, -1]
    ix = np.arange(len(counts))
    victim = np.argmax(active, axis=1)
    prev = obs.p[ix, np.maximum(counts - 2, 0), victim]
    eligible = (
        (counts >= 4)
        & (counts < 52)
        & (active.sum(1) == 1)
        & (z.dmg[ix, victim] >= 3)
        & (obs.p.hitstun[ix, -1, victim] > 6)
        & (prev.hitlag == 0)
        & (prev.hitstun == 0)
        & (z.death_at.sum(1) == 0)
        & (z.miss.sum(1) == 0)
        & (z.whiff.sum(1) == 0)
        & (z.halo.sum(1) == 0)
        & (z.idle.sum(1) < 4)
        & (z.clumsy.sum(1) < 4)
    )
    # Preserve fighters with different positions and choices even on the
    # same tick. Varying drift while the opponent's attack is out tends
    # to keep their planned move intact.
    score = (
        1.8 * (z.attack_at[ix, victim] > 0)
        + 1.2 * (prev.on_ground == 0)
        + 0.09 * z.dmg[ix, victim]
        - 0.03 * counts
        + rng.random(len(counts))
    )
    keys = [victim, counts, z.move[ix, victim], prev.action_id, prev.pos_x * 3, prev.pos_y * 3]
    rows = np.array(list(duels.diverse(eligible, score, keys, limit)), dtype=int)
    j = victim[rows]
    k = np.arange(data.shape[1])
    left = counts[rows, None] - k
    good = (left > 1) & (left <= 24) & (np.abs(data["main_y"][rows, :, j]) < 72)
    air = (obs.p.on_ground[rows, :, j] == 0) & (obs.p.hitlag[rows, :, j] == 0)
    rank = 2.4 * air + 0.098 * np.minimum(left, 15) + rng.random(air.shape)
    tick = np.argmax(np.where(good, rank, -100), axis=1)
    keep = good.any(1)
    return rows[keep], j[keep], tick[keep]


def check(e, batch, selected, xs):
    """Return one classification per sample at the original impact tick."""
    rows, j, tick = selected
    data, obs, counts, _ = batch
    n, width = xs.shape
    pick = np.repeat(rows, width)
    step = np.repeat(tick, width)
    who = np.repeat(j, width)
    length = int(counts[pick].max())
    pads = duels.clamp(data[pick, :length].copy().view(np.recarray))
    i = np.arange(len(pick))
    # Remain inside the raw gate without changing either the other axis
    # or the opponent. Near-cardinal ambiguity is handled by clamp().
    sample = pads[i, step, who].copy()
    sample["main_x"] = xs.ravel()
    allowed = duels.clamp(sample.copy()) == sample
    pads[i, step, who] = sample
    trial, used = e.run(pads, stop=1)
    k = counts[pick] - 1
    q = trial[i, k]
    a = q.p[i, who]
    b = q.p[i, 1 - who]
    previous = trial.p[i, k - 1, who]
    move = obs.h.action[pick, -1, who]
    valid = (
        allowed
        & (used > k)
        & (q.h.kind[i, 1 - who] == 0)
        & (previous.action_id == obs.p.action_id[pick, k - 1, who])
        & (previous.hitlag == 0)
        & (previous.hitstun == 0)
        & (b.action_id == move)
    )
    struck = (
        valid
        & (q.h.kind[i, who] == 1)
        & (q.h.action[i, who] == move)
        & (a.percent > previous.percent + 2)
        & (a.hitstun > 6)
    )
    clear = valid & (q.h.kind[i, who] == 0) & (a.percent == previous.percent) & (a.hitstun == 0)
    graze = clear & (a.hitlag >= 2) & (b.hitlag == 0) & (a.action_id != 181)
    miss = clear & (a.hitlag == 0) & (b.hitlag == 0)
    # 0 means incomparable. Keep it separate from an actual miss.
    status = np.select([struck, graze, miss], [1, 2, 3], default=0).reshape(n, width)
    return status, pads, trial, used


def grids(e, rng, work, batch, limit=80):
    """Use a sparse grid, then search only the intervals crossing a boundary."""
    data, _, counts, _ = batch
    stride = 20
    size = 1 + 160 // stride
    span = min(data.shape[1], 51)
    limit = min(limit, work.fit(limit, span * (size + 1) * 2))
    if not limit:
        return
    rows, port, at = sources(rng, batch, limit)
    if not len(rows):
        return
    bound = np.floor(np.sqrt(6480 - data["main_y"][rows, at, port].astype(int) ** 2)).astype(int)
    bound = np.minimum(bound, 80)
    source = data["main_x"][rows, at, port].astype(int)
    xs = np.rint(bound[:, None] * np.linspace(-1, 1, size)).astype(int)
    xs = np.sort(np.column_stack([xs, source]), axis=1)
    status, *_ = check(e, batch, (rows, port, at), xs)
    # A boundary involving a suspected graze goes first. An interval with
    # a full hit and a miss can hide an entire narrow window in between.
    r, k = np.nonzero((status[:, 1:] > 0) & (status[:, :-1] > 0) & (np.diff(status) != 0))
    if not len(r):
        work.note("coarse", candidates=len(rows), crossings=0)
        return
    order = np.argsort(
        3 * ((status[r, k] != 1) & (status[r, k + 1] != 1)).astype(int)
        + ((status[r, k] != 2) & (status[r, k + 1] != 2)),
        kind="stable",
    )
    lower = xs[r, k]
    count = work.fit(len(r), (stride + 1) * int(counts[rows[r]].max()))
    if count < 1:
        return
    work.note("coarse", candidates=len(rows), crossings=len(r))
    order = order[:count]
    rr = r[order]
    grid = np.minimum(lower[order, None] + np.arange(stride + 1), bound[rr, None])
    return (rows[rr], port[rr], at[rr]), grid


def starts(e, rng, work, batch, *, width=4):
    plan = grids(e, rng, work, batch, limit=24 * width)
    if plan is None:
        return []
    selected, xs = plan
    status, pads, t, _ = check(e, batch, selected, xs)
    rows, j, tick = selected
    lengths = batch[2][rows]
    routes = []
    n = xs.shape[1]
    for direction in (-1, 1):
        u, x = np.nonzero((status == 2) & (np.roll(status, direction, axis=1) == 1))
        for r, p in zip(u, x, strict=True):
            if not 0 <= p - direction < n:
                continue
            i = r * n + p
            j0 = int(j[r])
            k = int(lengths[r]) - 1
            threat = t[i - direction, k]
            point = t[i, k]
            full = float(threat.p[j0].percent - t.p[i - direction, k - 1, j0].percent)
            lag = int(point.p[j0].hitlag)
            missed = np.flatnonzero((status[r] == 3) & ((xs[r] - xs[r, p]) * direction > 0))
            # Take the nearest miss when one appeared in the fine grid.
            # If the grid ended at the graze, check one more unit later.
            spare = (
                int(xs[r, missed[np.argmin(abs(missed - p))]])
                if len(missed)
                else int(xs[r, p] + direction)
            )
            mark = {
                "frame": int(point.frame),
                "sample": int(t.frame[i, tick[r]]),
                "value": int(xs[r, p]),
                "full": int(xs[r, p - direction]),
                "miss": spare,
                "action": int(threat.h["action"][j0]),
                "ticks": lag,
                "full_damage": full,
                "hitstun": int(threat.p[j0].hitstun),
            }
            if (
                abs(mark["value"] - mark["full"]) != 1
                or abs(spare) > 80
                or abs(spare - mark["value"]) > 6
            ):
                continue
            proof = {"defender": j0, "graze": mark}
            value = (
                0.28 * full
                + 0.08 * mark["hitstun"]
                - 0.09 * k
                + 1.2 * (abs(spare - mark["value"]) == 1)
            )
            routes.append(Route(pads[i, : k + 1].copy(), value, "overlap", proof))
    work.note("boundary", outcomes=len(routes))
    accepted = []
    base = e.checkpoint()
    seen = set()
    try:
        for route in sorted(routes, key=lambda route: -route.value):
            j = route.proof["defender"]
            mark = route.proof["graze"]
            key = (mark["frame"], j, mark["sample"], mark["value"], mark["action"])
            if key in seen:
                continue
            seen.add(key)
            e.rollback(base)
            e.advance(route.rows)
            info = capsules.pending(e, j)
            if (
                info
                and info["owner"] == 1 - j
                and info["action"] == mark["action"]
                and info["ticks"] == mark["ticks"]
                and np.isclose(2 * info["damage"], mark["full_damage"], atol=1e-4)
            ):
                mark["damage"] = info["damage"]
                accepted.append(route)
                if len(accepted) >= width:
                    break
    finally:
        e.rollback(base)
    return accepted


def controls(e, rows, proof):
    """Replay the full sequence, including both players' reactions, three times.

    The controls must lose the counterattack through its original payoff.
    In particular, simply missing the incoming attack must not work too.
    """
    j = proof["defender"]
    mark = proof["graze"]
    root = int(e.now.frame)
    tick = mark["sample"] - root - 1
    k = mark["frame"] - root - 1
    end = k + mark["ticks"]
    if (
        not 0 <= tick < k < end < len(rows)
        or proof["next_contact"] != root + len(rows)
        or rows["main_x"][tick, j] != mark["value"]
        or abs(mark["value"] - mark["full"]) != 1
        or (mark["full"] - mark["value"]) * (mark["miss"] - mark["value"]) >= 0
    ):
        return None
    tests = np.repeat(rows[None], 3, axis=0)
    tests["main_x"][:, tick, j] = [mark["value"], mark["full"], mark["miss"]]
    if not np.array_equal(tests, duels.clamp(tests.copy())):
        return None
    out, counts = e.run(tests)
    if (counts != len(rows)).any():
        return None
    p = out.p
    target = 1 - j
    # Confirm the same attack and victim animation leading into impact.
    if (
        (p.action_id[:, k, target] != mark["action"]).any()
        or (p.action_id[:, k - 1, j] != p.action_id[0, k - 1, j]).any()
        or out.h.kind[:, :k].any()
        or out.h.kind[:, k, target].any()
        or out.h.kind[0, k : end + 1, j].any()
        or out.h.kind[1, k, j] != 1
        or out.h.action[1, k, j] != mark["action"]
        or not np.isclose(p.percent[1, k, j] - p.percent[1, k - 1, j], mark["full_damage"], atol=1.0e-4)
        or p.hitstun[1, k, j] != mark["hitstun"]
        or out.h.kind[2, k, j]
        or p.hitlag[2, k].any()
        or p.hitstun[2, k, j]
        or p.percent[2, k, j] != p.percent[2, k - 1, j]
        or p.hitlag[0, k, j] != mark["ticks"]
        or (p.percent[0, k:end, j] != p.percent[0, k - 1, j]).any()
        or not np.isclose(p.percent[0, end, j] - p.percent[0, k - 1, j], mark["damage"], atol=1.0e-4)
    ):
        return None
    # A grab or any hit by the original victim would also be a payoff
    # even if the foil used a different animation or got there earlier.
    grabbed = np.isin(p.action_id[:, k:, target], [223, 226, 275])
    landed = (out.h.kind[:, k:, target] != 0) & (
        p.percent[:, k:, target] > p.percent[:, k - 1 : -1, target] + 0.001
    )
    counter = grabbed | landed
    if (
        not counter[0, -1]
        or counter[0, :-1].any()
        or counter[1:].any()
        or bool(grabbed[0, -1]) != proof["grab"]
        or out.h.kind[0, k:, j].any()
        or not np.all(p.stocks[:, -1] == e.now.p["stocks"])
    ):
        return None
    # Store observable times for inspection, without any input tape.
    return {
        "through": int(out.frame[0, -1]),
        "resolved": int(out.frame[0, end]),
        "foil_hits": [int(l.sum()) for l in counter[1:]],
        "actions": p.action_id[:, -1].astype(int).tolist(),
        "damage": float(p.percent[0, -1, target] - p.percent[0, k - 1, target]),
        "one_unit": abs(mark["value"] - mark["miss"]) == 1,
    }


def search(e, rng, work, batch, *, width=4, count=208):
    from counters import answer

    # Keep at least 45% for the actual response and validation with
    # unchanged pads all the way through the original counterattack.
    remaining = work.cap - work.used
    if width <= 0 or remaining < 5000:
        return []
    sweep = duels.Budget(e, int(remaining * 0.55))
    candidates = starts(e, rng, sweep, batch, width=width)
    work.note("graze", boundaries=len(candidates), grid=sweep.log)
    if not candidates:
        return []
    trials = duels.Budget(e, max(0, work.cap - work.used - 3 * width * 2 * 90))
    responses = answer(e, rng, trials, candidates, width=width, count=count)
    qualified = []
    for response in responses:
        if work.fit(3, len(response.rows)) < 3:
            break
        control = controls(e, response.rows, response.proof)
        if control:
            response.proof["controls"] = control
            qualified.append(response)
    work.note("payoff", responses=len(responses), qualified=len(qualified))
    return qualified


def verify(e, tape, records, exchanges):
    """Confirm retained exchanges against the final tape after all revisions."""
    initial = e.checkpoint()
    try:
        for proof in exchanges:
            if "graze" not in proof:
                continue
            mark = proof["graze"]
            if not any(
                r["frame"] == mark["frame"]
                and r["status"] == "paid"
                and r["victim"] == proof["defender"]
                and r["owner"] == 1 - proof["defender"]
                and r["action"] == mark["action"]
                and r["damage"] == mark["damage"]
                and r["ticks"] == mark["ticks"]
                for r in records
            ):
                raise ValueError(f"Lost glancing hit at {mark['frame']}")
            root = proof["from_frame"]
            e.restart(tape, until=root)
            rows = tape[root + 123 : proof["through"] + 123]
            result = controls(e, rows, proof)
            if not result or result != proof["controls"]:
                raise ValueError(f"Lost glancing counterattack at {mark['frame']}")
    finally:
        e.rollback(initial)
