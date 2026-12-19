"""Search both losing and surviving defenses, including synchronized exits."""

from dataclasses import dataclass
import numpy as np
from geometry import layout
import events as ev
from arena import blank, portable
from paths import add
from proposals import propose, RECOVER, WALL, CHASE, TRANSIT, FIXED_SDI

@dataclass
class Verdict:
    tested: int
    launched: int
    stocks: int
    survivors: int
    closest: float
    late: int
    stun_at_exit: int
    free_frames: int


def test(e, rng, count, horizon=117, stop=True, winner=None):
    scripts = propose(rng, count)
    for side in [0, 1]:
        if e.now.p[side].hitstun:
            scripts.objective[:, side] = rng.choice([RECOVER, RECOVER, WALL, CHASE, 0], count)
    if winner is not None:
        scripts.objective[: count * 3 // 4, winner] = TRANSIT
    d = blank(count, horizon)
    o, c = e.run(d, stop=int(stop), scripts=scripts)
    z = ev.measure(e.last, o, c, threads=e.threads)
    return d, o, c, z


def distance(x, y, stage):
    # Distance to the nearer blast-zone corner. Top exits have a different clock.
    return np.hypot(
        np.where(x<0,-(stage.left_side or -stage.side),stage.side) - np.abs(x), np.minimum(np.abs(y - stage.top), np.abs(y - stage.bottom))
    )


def survival(e, rng, node, victim, count=1024, horizon=114, flourish="corner", archive=None,
             *, active_recovery=False):
    """Fork at collision, before SDI. Decline a premature kill if a clean way
    back remains. A probe is evidence of an escape, never proof of its absence."""
    node.restore(e)
    d, o, c, z = test(e, rng, count, horizon, winner=1 - victim)
    p = o.p[:, :, victim]
    w = o.p[:, :, 1 - victim]
    clean = (z.miss.sum(1) == 0) & (z.clumsy.max(1) < 10)
    direct = (z.death_at[:, victim] > 0) & (z.death_at[:, 1 - victim] == 0) & clean
    states = p.action_id[:, -1]
    over = (states <= 10) | direct
    escape = (~over) & clean
    # Some samples are still falling out of reach. Treat positive evidence of
    # getting back or counterattacking as stronger than merely dying slowly.
    recover = (
        p.on_ground[:, -1].astype(bool)
        | (states == 252)
        | (states == 253)
        | ((abs(p.pos_x[:, -1]) < 85 + layout(node.end).offset) & (p.pos_y[:, -1] > -19))
        | (z.dmg[:, 1 - victim] > 0)
    )
    survive = escape & recover
    if archive is not None and survive.any():
        candidates = np.flatnonzero(survive)
        quality = np.where(z.dmg[candidates, 1 - victim] > 0, 15, 0) - 0.06 * c[candidates]
        quality += np.minimum(z.lowest[candidates, victim] * -0.10, 12.0)
        k = int(candidates[quality.argmax()])
        alternative = add(node, d[k, : c[k]], o[k, : c[k]], z[k])
        archive.record("survival", alternative, float(quality.max()))
    # Kill strain and movement are independent only when the two do not meet.
    # Keep the actual pair used by the simulator.
    tick = np.maximum(0, c - 2)
    row = np.arange(len(c))
    closeness = distance(p.pos_x[row, tick], p.pos_y[row, tick], layout(node.end))
    index = direct & (z.dmg.sum(1) == 0) & (p.action_id[:, -1] <= 3)
    endanger = (w.pos_y[:, -1] < -29) | (abs(w.pos_x[:, -1]) > 95 + layout(node.end).offset)
    free = z[:, victim].free
    # Deprioritize deaths with ample opportunity to act and no attempt to do so.
    last = p.hitstun[row, tick]
    trying = (d["buttons"][:, :, victim] != 0).any(1)
    if active_recovery or set(e.match.chars)=={14,25}:
        # A trigger pressed during launch is not a subsequent recovery
        # attempt. Require actual movement toward safety or a new button
        # edge on the first playable frames before the recorded loss.
        q=d[:,:,victim]
        step=np.arange(q.shape[1])[None,:]
        early=(step>=np.maximum(0,z.last_stun[:,victim]-1)[:,None])&(step<=tick[:,None])
        pressed=q.buttons & ~np.pad(q.buttons[:,:-1],((0,0),(1,0)))
        drift=q.main_x.astype(float)*np.sign(p.pos_x)<-40
        trying=(early & ((pressed!=0)|drift)).any(1)
    # Reject apparent kills reached by ignoring a tech or a recoverable fall.
    # A narrow exception allows a real recovery attempt just out of hitstun.
    index &= (last > 0) | (
        (free < 9) & trying & (z.tech_at[:, victim] == 0) & (tick - z.last_stun[:, victim] <= 9)
    )
    grade = (
        0.035 * c
        - 0.24 * free
        - 6 * endanger
        - 0.32 * z.idle[:, 1 - victim]
        - 0.8 * z.clumsy.sum(1)
    )
    grade += 12 * (last > 0) + 0.35 * trying - 1.8 * z.whiff[:, 1 - victim]
    grade -= 4.5 * ((z["flags"][:, 1 - victim] & ev.ATTACK) != 0)
    grade += 2.2 * ((z["flags"][:, 1 - victim] & (ev.WAVE | ev.PIVOT | ev.NIL | ev.LEDGEDASH)) != 0)
    if flourish == "corner":
        grade += 8 / (1 + closeness * 0.5)
    grade[~index] = -np.inf
    i = int(grade.argmax())
    result = Verdict(
        len(c),
        int(over.sum()),
        int(direct.sum()),
        int(survive.sum()),
        float(np.min(closeness[index], initial=np.inf)),
        int(np.max(c[index], initial=0)),
        int(last[i]),
        int(free[i]),
    )
    if not index.any():
        return result, None
    end = add(node, d[i, : c[i]], o[i, : c[i]], z[i], kind="KO")
    return result, end


def returns_after_trade(o, z, victim, lag):
    """Keep observing after the other stock disappears.

    Count an actual return while still on this stock. Reaching the next
    spawn, being high over the edge or simply outliving the other player
    by a few frames is insufficient. Leave unfinished recoveries open.
    """
    p = o.p[:, :, victim]
    loss = z.death_at[:, victim]
    opponent = z.death_at[:, 1 - victim]
    tick = np.arange(1, p.shape[1] + 1)[None]
    same = (loss[:, None] == 0) | (tick < loss[:, None])
    landed = (p.on_ground != 0) & (p.action_id > 13) & (p.hitstun == 0) & (p.hitlag == 0)
    ledge = (p.action_id == 252) | (p.action_id == 253)
    back = ((landed | ledge) & same & (tick > lag)).any(1)
    clean = back & (z.miss[:, victim] == 0)
    return dict(
        tested=len(p),
        escapes=int(clean.sum()),
        missed_tech=int((back & ~clean).sum()),
        delayed_deaths=int(((opponent > 0) & (loss > opponent) & ~back).sum()),
        deaths=int(((loss > 0) & ~back).sum()),
        unresolved=int(((loss == 0) & ~back).sum()),
        horizon=p.shape[1],
    )


def challenge(e, rng, end, victim, count, archive=None, *, mutual=False):
    """Hold the winner's inputs fixed. Look specifically for SDI escapes
    and close DI angles that an unconstrained sample might have missed.

    Results are bounded by a finite set of responses. Observation continues
    past the original KO time, with the attacker's remaining pads neutral.
    """
    node = end.parent
    node.restore(e)
    lag = int(node.end.p[victim].hitlag)
    other = 1 - victim
    horizon = max(280, len(end.pads) + 155) if mutual else max(126, len(end.pads) + 42)
    d = blank(count, horizon)
    d[:, : len(end.pads), other] = end.pads[:, other]
    scripts = propose(rng, count)
    scripts.style[:, other] = -2
    scripts.objective[:, victim] = rng.choice([RECOVER, RECOVER, WALL, CHASE], count)
    if lag >= 2:
        from refine import defense, angle, adjust

        sampled = count * 3 // 4
        p = d[:sampled, :, victim]
        scripts.objective[:sampled, victim] = FIXED_SDI
        base = defense(rng, sampled, lag, victim, launch_di=e.launch_di)
        p[:, :lag] = base[:, :lag, victim]
        # One quarter of the responses are near the actual release.
        n = count // 4
        if len(end.pads) >= lag and n:
            p[:n, :lag] = adjust(rng, end.pads[np.newaxis, :lag], victim, lag, n)[:, :, victim]
        # Sweep launch direction without SDI, then with inward SDI. Vary
        # ASDI and shield timing separately from the main stick.
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        home = -1 if node.beat.x[victim] > 0 else 1
        # The director sweeps the sample that can still change launch
        # velocity. Keep the original exchange control reproducible.
        release = lag - (2 if e.launch_di or set(e.match.chars) == {14, 25} else 1)
        for start in (n, 2 * n):
            q = p[start : start + n]
            q.main_x[:, :release] = 0
            q.main_y[:, :release] = 0
            if start == 2 * n:
                q.main_x[:, :release:2] = home * 80
            q.main_x[:, release], q.main_y[:, release] = angle(theta)
            q.c_x[:, release] = rng.choice([0, home * 80], n)
            q.c_y[:, release] = np.where(q.c_x[:, release] == 0, -80, 0)
        portable(d)
    o, c = e.run(d, stop=0 if mutual else 1, scripts=scripts)
    z = ev.measure(e.last, o, c, threads=e.threads)
    if mutual:
        return returns_after_trade(o, z, victim, lag)
    p = o.p[:, -1, victim]
    alive = (p.action_id > 13) & (z.death_at[:, victim] == 0) & (z.miss[:, victim] == 0)
    reversed_hit = z.dmg[:, other] > 0
    home = (p.on_ground > 0) | np.isin(p.action_id, [252, 253])
    close = (np.abs(p.pos_x) < 82) & (p.pos_y > -16) & (p.hitstun == 0)
    escape = alive & (home | close | reversed_hit | (z.death_at[:, other] > 0))
    if archive is not None and escape.any():
        rank = 15 * reversed_hit - 0.08 * c + 2 * home
        rank[~escape] = -np.inf
        i = int(rank.argmax())
        route = add(node, d[i, : c[i]], o[i, : c[i]], z[i])
        archive.record("saved", route, float(rank[i]), dict(victim=victim))
    return dict(
        tested=count,
        escapes=int(escape.sum()),
        counterhits=int((escape & reversed_hit).sum()),
        deaths=int((z.death_at[:, victim] > 0).sum()),
        horizon=d.shape[1],
    )


def good_ends(node, d, o, c, z, minimum=0):
    """Extract single KOs from a set of continuations at a live collision."""
    if node.beat.kind not in ("hit", "trade"):
        return []
    endings = []
    for j in (0, 1):
        if node.beat.damage[j] <= 0:
            continue
        p = o.p[:, :, j]
        w = o.p[:, :, 1 - j]
        if not np.any(z.death_at[:, j]):
            continue
        clean = (z.miss.sum(1) == 0) & (z.clumsy.max(1) < 13)
        ko = (z.death_at[:, j] > 0) & (z.death_at[:, 1 - j] == 0)
        # Do not terminate on a star. Reject an uncontested fall long after stun.
        direct = ko & clean & (z.dmg.sum(1) == 0) & (p.action_id[:, -1] <= 3)
        alive = (
            (w.on_ground[:, -1] > 0)
            | (w.action_id[:, -1] == 252)
            | ((w.pos_y[:, -1] > -40) & (abs(w.pos_x[:, -1]) < 97 + layout(node.end).offset))
        )
        valid = direct & (z.free[:, j] < 10) & alive
        if not valid.any():
            continue
        row = np.flatnonzero(valid)
        last = np.maximum(0, c[row] - 2)
        risk = (p.action_id[:, -1] <= 10) | ko
        fraction = float(np.mean(risk))
        if fraction < minimum:
            continue
        dx = distance(p.pos_x[row, last], p.pos_y[row, last], layout(node.end))
        grade = 0.05 * c[row] + 4 * (p.hitstun[row, last] > 0) + 5 / (1 + dx)
        grade -= 0.28 * z.free[row, j] + 0.5 * z.idle[row, 1 - j] + 0.7 * z.clumsy[row].sum(1)
        grade -= 3 * z.whiff[row, 1 - j] + 2.4 * ((z["flags"][row, 1 - j] & ev.ATTACK) > 0)
        grade += 2 * (w.on_ground[row, -1] > 0)
        i = row[grade.argmax()]
        end = add(node, d[i, : c[i]], o[i, : c[i]], z[i], kind="KO")
        endings.append((end, j, fraction))
    return endings


class Launches:
    """Keep a few different ways out of a stock, independent of the beam.

    A good combo continuation often hits softly. When every survivor of
    the ranking is a combo starter, stronger options disappear before we
    try to defend them. Forecast side and bottom exits only to decide
    where to spend probes. An actual kill still has to beat both tests.
    """
    def __init__(self):
        self.options={}

    def collect(self,node,d,o,c,z,ok,val,depth):
        if not ok.any():
            return
        stage=layout(node.end)
        for j in range(2):
            p=o.p[:,-1,j]
            w=o.p[:,-1,1-j]
            i=np.flatnonzero(ok & (z.dmg[:,j]>0) & (p.hitstun>16) &
                (w.pos_y>-39) & (abs(w.pos_x)<stage.edge+38))
            if not len(i):
                continue
            x,y=p.pos_x[i],p.pos_y[i]
            vx,vy=p.speed_x_attack[i],p.speed_y_attack[i]
            # Estimate travel with decay, and reserve a margin for DI.
            speed=np.maximum(np.hypot(vx,vy),.1)
            frames=np.minimum(83.,p.hitstun[i])
            time=frames*(1-.025*frames/speed)
            dest=x+vx*time
            margin=np.where(dest<0,(stage.left_side or -stage.side)-dest,dest-stage.side)
            side=margin-.18*abs(vy)*time
            # A downward launch through solid floor is not a likely KO.
            gap=abs(x+vx*np.clip(y/np.maximum(.25,-vy),0,19))-stage.edge
            bottom=np.where((gap>-4)|(y<-8),
                            stage.bottom-y-(vy+.13*abs(vx))*time,-500)
            chance=np.maximum(side,bottom)
            q=np.minimum(95.,chance)*.21 + np.minimum(val[i],20)
            q+=.045*(p.percent[i]-80)-np.maximum(0,c[i]-43)*.36
            q+=np.minimum(0,w.pos_y[i])*.45
            q-=np.maximum(0,abs(w.pos_x[i])-stage.edge)*.25
            q-=np.minimum(15,z.dmg[i,1-j])
            q[chance < -45]=-np.inf
            if not np.isfinite(q).any():
                continue
            k=q.argmax()
            row=i[k]
            key=j,int(z.move[row,j]),int(x[k]//36),int(node.frame//100)
            if key in self.options and self.options[key][0]>=q[k]:
                continue
            line=add(node,d[row,:c[row]],o[row,:c[row]],z[row],grade=val[row])
            self.options[key]=(q[k],line,j,depth)

    def probe(self,director,scene,count=12):
        e=director.e
        found=0
        ranked=sorted(self.options.values(),key=lambda r:-r[0])
        for _,line,j,depth in ranked[:count]:
            line.restore(e,retain=False)
            start=e.roll_ns
            d,o,c,z=test(e,director.rng,80,horizon=118,winner=1-j)
            endpoints=good_ends(line,d,o,c,z,minimum=.50)
            if director.tree:
                idx=director.tree.batch(line,"launch",scene.theme,int(c.sum()),len(c),
                            depth,len(endpoints),1e-9*(e.roll_ns-start))
                for end,_,rate in endpoints:
                    director.tree.proposal(idx,end,rate)
            for end,victim,rate in endpoints:
                yield end,victim,rate
                found+=int(rate>.97)
            if found>=3:
                break


def launch_variations(node, tape, gap, *, launch_di=False):
    """Vary one defensive choice at a time around a pair of close exits.
    Include one-unit nudges, angle sweeps and changes to earlier SDI pulses.
    Leave the attack, the other player and all recovery buttons untouched.
    """
    steps = [1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, -32]
    work = []
    for j in range(2):
        lag = int(node.end.p[j].hitlag)
        if not 0 < lag < len(tape):
            continue
        release = max(0, lag - (2 if launch_di else 1))
        launch = tape[release, j]
        for x, y in [("main_x", "main_y"), ("c_x", "c_y")]:
            for key in [x, y]:
                for delta in steps:
                    v = int(launch[key]) + delta
                    if -80 <= v <= 80:
                        work.append((j, release, key, v, None, 0))
            for a in np.linspace(-np.pi, np.pi, 48 if gap < 3 else 96, endpoint=False):
                work.append((j, release, x, round(79.6 * np.cos(a)), y, round(79.6 * np.sin(a))))
        for t in range(release):
            work.append((j, t, "main_x", 0, "main_y", 0))
            for a in np.linspace(-np.pi, np.pi, 12, endpoint=False):
                work.append(
                    (j, t, "main_x", round(79.6 * np.cos(a)), "main_y", round(79.6 * np.sin(a)))
                )
    d = blank(len(work), len(tape) + gap + 4)
    d[:, : len(tape)] = tape
    for i, (j, t, x, u, y, v) in enumerate(work):
        d[x][i, t, j] = u
        if y:
            d[y][i, t, j] = v
    return portable(d)


def repair_window(e, node, tape, gap):
    """Try to turn a near miss into a joint stock loss in uninterrupted stun."""
    node.restore(e)
    d = launch_variations(node, tape, gap, launch_di=e.launch_di)
    if not len(d):
        return
    trace, c = e.run(d)
    z = ev.measure(e.last, trace, c)
    f = z.death_at
    # Collect clocks even when neither fighter can match the other player's
    # original time. A joint correction can change both by a smaller amount.
    clocks = []
    for j in range(2):
        before = np.maximum(0, f[:, j] - 2)
        eligible = (f[:, j] > 1) & (trace.p.hitstun[np.arange(len(c)), before, j] > 0)
        table = {}
        for i in np.flatnonzero(eligible):
            table.setdefault(int(f[i, j]), int(i))
        clocks.append(table)
    common = clocks[0].keys() & clocks[1].keys()
    if not common:
        return
    ticks = np.array(sorted(common, reverse=True), dtype=np.int32)
    joined = blank(len(ticks), int(ticks.max()))
    for i, t in enumerate(ticks):
        for j in range(2):
            joined[i, :t, j] = d[clocks[j][t], :t, j]
    out, _ = e.run(joined)
    z = ev.measure(e.last, out, ticks)
    for i, t in enumerate(ticks):
        if not (z.death_at[i] == t).all() or not out.p.hitstun[i, t - 2].all():
            continue
        if z.miss[i].any() or z.dmg[i].any():
            continue
        return add(node, joined[i, :t], out[i, :t], z[i], kind="double")


def synchronize(e, rng, node, n=512, horizon=104, archive=None):
    """Search both eject trajectories, intersect stock-loss clocks and verify joins.

    No assumption of independence is needed for correctness. Only keep a
    combined tape after both fighters actually exit on the same frame.
    """
    if node.beat.kind != "trade" or min(node.end.p["stocks"]) < 2:
        return
    node.restore(e)
    return synchronize_restored(e, rng, node, n=n, horizon=horizon, archive=archive)


def synchronize_restored(e, rng, node, n=512, horizon=104, archive=None):
    """Test a paired launch immediately after the caller restored both players."""
    if e.now.tobytes() != node.end.tobytes():
        raise ValueError("Expected the verified trade as the simulation root")
    d, o, c, z = test(e, rng, n, horizon, stop=False)
    f = z.death_at
    # No hits or grabs after the trade. The only inputs varied are the defense
    # and recovery of the two characters. Avoid deliberate missed techs.
    scale = np.arange(n)
    clocks = []
    for j in range(2):
        p = o.p[:, :, j]
        at = np.maximum(0, f[:, j] - 2)
        q = p[scale, at]
        exited = (f[:, j] > 0) & (z.miss[:, j] == 0) & (q.hitstun > 0)
        if not exited.any():
            return
        diag = distance(q.pos_x, q.pos_y, layout(node.end))
        table = {}
        for i in np.flatnonzero(exited):
            table.setdefault(int(f[i, j]), []).append(int(i))
        clocks.append({t: sorted(ix, key=lambda i: float(diag[i]))[:4] for t, ix in table.items()})
    gap, x, y = min((abs(x - y), x, y) for x in clocks[0] for y in clocks[1])
    together = sorted(clocks[0].keys() & clocks[1].keys(), reverse=True)
    pairs = [(t, i, j) for t in together for i in clocks[0][t] for j in clocks[1][t]]
    if gap and gap <= 8:
        pairs.append((max(x, y), clocks[0][x][0], clocks[1][y][0]))
    if not pairs:
        return
    rows = blank(len(pairs), max(t for t, _, _ in pairs))
    for k, (t, i, j) in enumerate(pairs):
        rows[k, :t, 0] = d[i, :t, 0]
        rows[k, :t, 1] = d[j, :t, 1]
    trace, _ = e.run(rows)
    ticks = np.array([t for t, _, _ in pairs], np.int32)
    report = ev.measure(e.last, trace, ticks)
    good = []
    for k, (t, i, j) in enumerate(pairs):
        record = report[k]
        if record.miss.any() or record.dmg.sum() > 0:
            continue
        if not record.death_at.all():
            continue
        delta = abs(int(record.death_at[0]) - int(record.death_at[1]))
        if delta:
            if archive is not None and delta <= 8:
                line = add(node, rows[k, :t], trace[k, :t], record, kind="near")
                archive.record("near", line, -delta, dict(frames=delta))
            continue
        if record.death_at[0] != t:
            continue
        p = trace.p[k, t - 2, :]
        if p.hitstun.min() == 0:
            continue
        grade = 0.02 * t - 0.04 * abs(int(p.hitstun[0]) - int(p.hitstun[1]))
        grade += np.hypot(float(p.pos_x[0] - p.pos_x[1]), float(p.pos_y[0] - p.pos_y[1])) * 0.02
        good.append((grade, k, t))
    if not good and 0 < gap <= 8:
        result = repair_window(e, node, rows[0], gap)
        if result and archive is not None:
            archive.record("double", result, node.score, dict(repaired=gap))
        return result
    if good:
        _, k, t = max(good)
        result = add(node, rows[k, :t], trace[k, :t], report[k], kind="double")
        if archive is not None:
            archive.record("double", result, node.score)
        return result
