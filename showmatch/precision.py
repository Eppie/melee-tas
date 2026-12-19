"""Post-match checks. Removing a controller gesture keeps every later input fixed."""

import numpy as np
import audit
from arena import blank


def sweep(e, tape, trace, run):
    """Sweep every integer horizontal stick value on an aerial's first
    unfrozen input frames. Require the original contact and landing clocks."""
    j = run["player"]
    start = int(run["hits"][0]) + 122
    move = run["moves"][0]
    while start > 0 and trace.p.action_id[start - 1, j] == move:
        start -= 1
    end = int(run["landings"][-1]) + 122 + 2
    first_land = int(run["landings"][0]) + 122
    best = None
    for tick in range(start, first_land):
        if tape["main_y"][tick, j] or trace.p.hitlag[tick - 1, j] > 1:
            continue
        e.restart(tape, until=tick - 123)
        d = blank(161, end - tick)
        d[:] = tape[tick:end]
        d.main_x[:, 0, j] = np.arange(-80, 81)
        o, _ = e.run(d)
        p = o.p
        valid = np.ones(len(d), bool)
        stages = []
        for hit, landing, attack in zip(run["hits"], run["landings"], run["moves"]):
            t = hit + 122 - tick
            if t >= 0:
                valid &= (p.hitlag[:, t, :] > 0).all(1) & (p.action_id[:, t, j] == attack)
                if run["target"] == "shield":
                    valid &= np.isin(p.action_id[:, t, 1 - j], [181, 205])
                else:
                    valid &= p.percent[:, t, 1 - j] > trace.p.percent[tick + t - 1, 1 - j]
            touched = int(valid.sum())
            k = landing + 122 - tick
            valid &= p.action_id[:, k, j] == attack + 5
            if k > 0:
                valid &= p.action_id[:, k - 1, j] == attack
            landed = int(valid.sum())
            valid &= p.action_id[:, k + 1, j] == 29
            stages.append([touched, landed, int(valid.sum())])
        value = int(tape["main_x"][tick, j])
        if not valid[value + 80]:
            raise RuntimeError("Original aerial failed its own input sweep")
        result = dict(
            target=run["target"],
            links=len(run["hits"]),
            frame=tick - 122,
            player=j,
            original=value,
            ordered_counts=stages,
            final_values=(np.flatnonzero(valid) - 80).tolist(),
        )
        metric = tuple(reversed([k[2] for k in stages])) + (-stages[0][0], tick)
        if best is None or metric < best[0]:
            best = metric, result
        if valid.sum() == 1 and stages[0][0] == 161:
            break
    return best[1] if best else None


def pivot_hits(e, tape, trace):
    """Measure whether removing the turn input loses the same hit at that frame."""
    a = trace.p.action_id
    after = a[2:]
    pivot = (a[:-2] == 20) & (a[1:-1] == 18) & (((after >= 44) & (after <= 64)) | (after >= 341))
    results = []
    for t, j in zip(*np.where(pivot)):
        t = int(t) + 1
        j = int(j)
        m = int(a[t + 1, j])
        end = min(len(tape), t + 30)
        future = np.flatnonzero(
            (trace.h.kind[t + 1 : end, 1 - j] != 0) & (trace.h.action[t + 1 : end, 1 - j] == m)
        )
        if not len(future):
            continue
        hit = t + 1 + int(future[0])
        if np.any(a[t + 1 : hit, j] != m):
            continue
        trial = tape[t : hit + 1].copy()
        if trial["main_x"][0, j] == 0:
            continue
        trial["main_x"][0, j] = 0
        e.restart(tape, until=t - 123)
        o = e.advance(trial)
        h = o.h[-1, 1 - j]
        if h.kind and h.action == m and h.hitbox == trace.h.hitbox[hit, 1 - j]:
            continue
        results.append(
            dict(
                turn=t - 122,
                hit=hit - 122,
                player=j,
                move=m,
                outcome="other contact" if h.kind else "no contact",
            )
        )
    return results


def landing_trials(e,tape,trace):
    """Test all horizontal DJ landings before a hit. Only change the
    dodge trigger, including when moving the trigger a frame later.
    """
    from rhythm import landings
    tests=[]
    latest=0
    e.reset()
    for facts in landings(trace,tape):
        if facts["payback"] is None:
            continue
        start=facts["frame"]+122
        end=facts["payback"]+123
        j=facts["port"]
        e.advance(tape[latest:start])
        latest=start
        rows=blank(3,end-start)
        rows[:]=tape[start:end]
        key=rows[0,0,j]
        other=rows[1:,0,j]
        other.l=other.r=0
        other.buttons&=np.uint16(65535-96)
        if end-start>=2:
            moved=rows[2,1,j]
            moved.l=key.l
            moved.r=key.r
            moved.buttons|=key.buttons & 96
        t,_=e.run(rows)
        if t[0,-1].tobytes()!=trace[end-1].tobytes():
            raise RuntimeError(f"Original landing diverged at {facts['frame']}")
        def outcome(k):
            r=t[k]
            contacts=np.flatnonzero(r.h.kind.any(1))
            ix=int(contacts[0]) if len(contacts) else -1
            h=r.h[ix,1-j]
            same=(h.kind and h.action==trace.h.action[end-1,1-j] and
                  h.hitbox==trace.h.hitbox[end-1,1-j] and ix==len(r)-1)
            return dict(landed=bool(r.p.action_id[0,j]==43),preserved=bool(same),
                   first=int(r.frame[ix]) if ix>=0 else None,
                   victim=[int(p) for p in np.flatnonzero(r.h.kind[ix])],
                   moves=r.h.action[ix,::-1].astype(int).tolist(),
                   at=round(float(r.p.pos_x[-1,j]),2))
        tests.append(dict(**facts,observed=outcome(0),remove=outcome(1),delay=outcome(2)))
    return tests


def analyze(e, tape, trace):
    runs = audit.cancel_runs(
        trace.frame,
        trace.p.action_id,
        trace.p.hitlag,
        trace.p.percent,
        (trace.p.action_id[:-2] != trace.p.action_id[1:-1])
        & (trace.p.action_id[2:] == 29)
        & (trace.p.action_id[1:-1] >= 70)
        & (trace.p.action_id[1:-1] <= 74),
        trace.p.on_ground,
    )
    sweeps = []
    for run in runs:
        if len(run["hits"]) < 2:
            continue
        proof = sweep(e, tape, trace, run)
        if proof:
            sweeps.append(proof)
    result=dict(
        stick_sweeps=sweeps,
        counts=["same contact frame", "same landing frame", "same immediate slide-off"],
        pivot_contacts_changed=pivot_hits(e, tape, trace),
    )
    if set(e.match.chars)=={14,25}:
        result["horizontal_landings"]=landing_trials(e,tape,trace)
    return result


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from arena import Engine, Match

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    data = json.loads((args.run / "config.json").read_text())
    with Engine(Match(**data["match"]), data["threads"]) as e:
        tape = np.load(args.run / "inputs.npy")
        print(json.dumps(analyze(e, tape, e.restart(tape)), indent=2))
