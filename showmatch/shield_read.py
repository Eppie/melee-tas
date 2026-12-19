"""Find a grip that beats a real defensive choice, then demand a conversion.

At a single frame both players decide. Trying a strike into a powershield,
a strike into an attack, a grab into the same attack and the actual grab
into shield produces four distinct outcomes. Check them from the same root.
"""

import numpy as np

from arena import blank, portable
import events as ev
import duels
import initiative

GUARD = (178, 179, 182)
CATCH = (212, 213, 214, 215, 216, 217)
MOVES = 6


def paths(rows, time, holder, strike, answer):
    """First letter chooses the approach, second chooses the defender."""
    options = np.repeat(rows[None], 4, axis=0).view(np.recarray)
    options[2:, time, holder] = tuple(strike)
    options[1::2, time, 1 - holder] = tuple(answer)
    return options


def hit(t, z, j):
    k = 1 - j
    i = np.arange(len(t))
    return (
        (t.h.kind[i, -1, k] == 1)
        & (t.h.source[i, -1, k] == j)
        & (z.dmg[i, k] >= 2)
        & (z.dmg[i, j] == 0)
        & (t.h.kind[i, -1, j] == 0)
    )


def check(e, rows, holder, frame, strike, answer):
    """Rebuild a fresh proof using only the played pads and two one-frame edits."""
    j, k = holder, 1 - holder
    q = frame - int(e.now.frame) - 1
    if not 0 <= q < len(rows) - 1 or j not in (0, 1):
        return
    if not rows["buttons"][q, j] & 16 or not rows["buttons"][q, k] & 32:
        return
    options = paths(rows, q, j, strike, answer)
    if not np.array_equal(portable(options.copy()), options):
        return
    t, n = e.run(options, stop=1)
    z = ev.measure(e.last, t, n)
    flags = z["flags"]
    # The original shield has to be up as the grab connects. The other
    # three choices have to resolve before the catch, with no earlier hit.
    if not (
        n[0] == len(rows)
        and (n[1:] <= len(rows)).all()
        and (n > q).all()
        and (n[1:] < n[0]).all()
        and initiative.clean(z).all()
        and flags[0, k] & ev.GRAB
        and t.p.action_id[0, -1, j] in CATCH
        and t.p.action_id[0, -2, k] in GUARD
        and not z.dmg[0].any()
        and hit(t, z, k)[1]
        and flags[2, k] & ev.PS
        and not z.dmg[2].any()
        and t.p.action_id[2, -1, k] == 181
        and hit(t, z, j)[3]
        and t.h.action[3, -1, k] == t.p.action_id[2, -1, j]
    ):
        return
    f = t.frame[:, -1].tolist()
    return dict(
        frame=int(frame),
        strike=list(strike),
        answer=list(answer),
        catch=f[0],
        interrupt=f[1],
        block=f[2],
        land=f[3],
        attack=int(t.h.action[3, -1, k]),
        counter=int(t.h.action[1, -1, j]),
        damage=round(float(z.dmg[3, k]), 2),
        answered=round(float(z.dmg[1, j]), 2),
    )


def strikes(base, q, actor, facing):
    """Replace one grab or shield press with each of several quick attacks."""
    out = np.repeat(base, MOVES, axis=0).view(np.recarray)
    i = np.arange(len(out))
    a, b, direction = [np.repeat(v, MOVES) for v in (q, actor, facing)]
    out[i, a, b] = blank(1)[0, 0]
    out.buttons[i, a, b] = np.where(i % MOVES == 5, 512, 256)
    out.main_x[i, a, b] = direction * np.array([0, 40, 0, 0, 80, 0])[i % MOVES]
    out.main_y[i, a, b] = np.array([0, 0, -40, 40, 0, -80])[i % MOVES]
    return out


def find(e, grips, work, *, limit=24):
    """First filter grabs and powershields. Cross only surviving choices."""
    choices = []
    for option in sorted(grips, key=lambda g: -g.priority):
        taps = np.flatnonzero(option.rows.buttons[:, option.actor] & 16)
        if len(taps) and taps[-1] + 2 <= len(option.rows):
            choices.append((option, int(taps[-1])))
    if not choices:
        return
    width = max(len(g.rows) for g, _ in choices)
    count = work.fit(min(len(choices), limit), width * (1 + 2 * MOVES) + 4 * width)
    if not count:
        return
    choices = choices[:count]
    base = blank(count, width)
    for i, (option, tap) in enumerate(choices):
        base[i, :tap] = option.rows[:tap]
    ix = np.arange(count)
    q = np.array([tap for _, tap in choices])
    m = np.array([len(g.rows) for g, _ in choices])
    j = np.array([g.actor for g, _ in choices])
    k = 1 - j
    base.buttons[ix, q, j] = 16
    base.buttons[ix, q, k] = 32
    base.r[ix, q, k] = 140
    t, n = e.run(base, stop=1)
    z = ev.measure(e.last, t, n, threads=e.threads)
    valid = (n == m) & (z["flags"][ix, k] & ev.GRAB != 0) & initiative.clean(z)
    valid &= np.isin(t.p.action_id[ix, m - 2, k], GUARD)
    valid &= np.isin(t.p.action_id[ix, m - 1, j], CATCH)
    cross = (t.p.pos_x[:, 0, 0] - t.p.pos_x[:, 0, 1]) * (t.p.pos_x[:, -1, 0] - t.p.pos_x[:, -1, 1]) < 0
    movement = (z["flags"][ix, j] & (ev.PIVOT | ev.EC | ev.MOON | ev.NIL | ev.WAVE | ev.LEDGEDASH)) != 0
    idx = np.flatnonzero(valid)
    if not len(idx):
        return
    x = t.p.pos_x[ix, np.maximum(0, q - 1)]
    sign = np.where(x[ix, k] > x[ix, j], 1, -1)
    a = strikes(base[idx], q[idx], j[idx], sign[idx])
    b = strikes(base[idx], q[idx], k[idx], -sign[idx])
    tests = np.concatenate((a, b))
    t, n = e.run(tests, stop=1)
    z = ev.measure(e.last, t, n, threads=e.threads)
    v = np.repeat(idx, MOVES)
    pos = np.arange(len(v))
    ps = (z["flags"][pos, k[v]] & ev.PS) != 0
    back = hit(t, z, np.tile(k[v], 2))[len(v) :]
    row, u, w = np.nonzero(ps.reshape(-1, MOVES, 1) & back.reshape(-1, 1, MOVES))
    for r, left, right in zip(row, u, w):
        i = idx[r]
        if work.fit(4, m[i]) != 4:
            return
        original = base[i, : m[i]].copy()
        attack = a[r * MOVES + left, q[i], j[i]].tolist()
        answer = b[r * MOVES + right, q[i], k[i]].tolist()
        goal = check(e, original, int(j[i]), int(e.now.frame) + 1 + int(q[i]), attack, answer)
        if goal:
            grip = choices[i][0]
            # Use the real shield choice for subsequent throw and escape tests.
            return initiative.Start(
                original,
                grip.actor,
                dict(
                    grip.evidence,
                    challenged=True,
                    shield_choice=goal,
                    crossed=bool(cross[i]),
                    footwork=bool(movement[i]),
                ),
                grip.priority,
            )


def intersections(e, batch, work, *, fast=False):
    """Try both choices at close passes, including ones with no grab in the original batch."""
    if batch is None or work.fit(40, 56) < 40:
        return []
    pads, t, counts = batch[:3]
    n, width = pads.shape[:2]
    width = min(width, 42)
    if not n or width < 2:
        return []
    p = t.p[:, :width]
    # Only pre-contact, grounded approaches. Animation locks and real
    # ability to act are decided below by the four simulator outcomes.
    ready = (p.on_ground != 0) & (p.hitlag == 0) & (p.hitstun == 0)
    a = p.action_id
    ready &= ((a >= 14) & (a <= 23)) | ((a >= 39) & (a <= 42)) | (a == 178)
    ready &= pads["buttons"][:, :width, :2] & (16 | 32 | 256 | 512) == 0
    x = p.pos_x
    dx = x[:, :, 1] - x[:, :, 0]
    valid = ready.all(axis=2) & (np.abs(dx) < 20)
    valid &= (p.facing[:, :, 0] != 0) == (dx > 0)
    valid &= (p.facing[:, :, 1] != 0) == (dx < 0)
    valid &= np.abs(p.pos_y[:, :, 0] - p.pos_y[:, :, 1]) < 4
    valid &= np.arange(width)[None, :] + 1 < counts[:, None]
    row, at = np.nonzero(valid)
    if not len(row):
        return []
    q = at + 1
    delta = dx[row, at]
    score = 4 - 0.08 * q - 0.38 * np.abs(np.abs(delta) - 9)
    score += (a[row, at, 0] != 14) * 0.5 + (a[row, at, 1] != 14) * 0.5
    buckets = (q // 3, np.sign(delta), np.abs(delta) // 2, a[row, at, 0], a[row, at, 1])
    max_pairs = work.fit(90 if fast else 204, 2 * (width + 14))
    idx = list(duels.diverse(np.ones(len(row), bool), score, buckets, max_pairs))
    if not idx:
        return []
    j = np.tile([0, 1], len(idx))
    offset = np.repeat(q[idx], 2)
    source = np.repeat(row[idx], 2)
    y = np.arange(len(j))
    test = blank(len(j), int(offset.max()) + 14)
    i, tick = np.nonzero(np.arange(width)[None, :] < offset[:, None])
    test[i, tick] = pads[source[i], tick]
    test.buttons[y, offset, j] = 16
    test.buttons[y, offset, 1 - j] = 32
    test.r[y, offset, 1 - j] = 140
    trace, length = e.run(test, stop=1)
    z = ev.measure(e.last, trace, length, threads=e.threads)
    return initiative.grips((test, trace, length, z), 20 if fast else 36)
