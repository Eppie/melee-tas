"""Compare complete games and active stretches without relying on search grades."""

from pathlib import Path
import argparse
import json
import numpy as np
import audit
from arena import Engine, Match


def intervals(t):
    end = np.flatnonzero((t.p.stocks[:-1] > t.p.stocks[1:]).any(1)) + 1
    return list(zip(np.r_[0, end[:-1] + 1], end + 1))


def longest(test):
    bounds = np.diff(np.r_[False, test, False].astype("i"))
    start = np.flatnonzero(bounds == 1)
    end = np.flatnonzero(bounds == -1)
    return int((end - start).max(initial=0))


def cadence(t):
    """Spacing from damage or Yoshi's parry to the next exchange.

    Count starts separated by 11+ ticks, ignoring repeated damage ticks
    inside one drill. Keep the KO and respawn boundary out of the sample.
    A transition is measured to the next contact from the *last* hit of
    a multi-hit. Clanks on their own do not inflate this measure.
    """
    a = t.p.action_id
    parry = (a == 345) & (t.p.char_id == 14)
    parry[1:] &= a[1:] != a[:-1]
    parry[0] = False
    impact = np.flatnonzero(((t.h.kind != 0) | parry).any(1))
    inactive = np.r_[0, np.cumsum((a <= 13).any(1))]
    one = np.diff(inactive[impact]) == 0
    gaps = np.diff(impact)
    events = one & (gaps >= 11)
    speed = events & (gaps <= 26)
    hurry = events & (gaps <= 36)
    left = t.frame[impact[:-1][speed]]
    right = t.frame[impact[1:][speed]]
    caught = 0
    span = best = 0
    for i, j, play in zip(impact[:-1], impact[1:], one):
        if not play:
            span = 0
            continue
        if j - i < 11:
            continue
        span = span + 1 if j - i <= 36 else 0
        best = max(best, span)
        caught += int(((t.h.kind[j] != 0) & (t.p.hitstun[j - 1] > 0)).any())
    return dict(
        transitions=int(events.sum()),
        fast=int(speed.sum()),
        within_36=int(hurry.sum()),
        unbroken=caught,
        run=best,
        fraction=round(float(speed.sum() / max(1, events.sum())), 3),
        quick=np.column_stack([left, right]).astype(int).tolist(),
    )


def landings(t, tape):
    """First-frame horizontal double-jump landings, with actual travel."""
    a = t.p.action_id
    hit = t.h.kind != 0
    start = ((a[:-1] == 27) | (a[:-1] == 28)) & (a[1:] == 43)
    hard = (tape["r"][1:, :2] >= 45) | (tape["l"][1:, :2] >= 45) | ((tape["buttons"][1:, :2] & 96) != 0)
    start &= hard & (np.abs(tape["main_x"][1:, :2]) == 80) & (tape["main_y"][1:, :2] == 0)
    results = []
    for step, k in np.argwhere(start):
        i = int(step) + 1
        contacts = np.flatnonzero(hit[i : i + 38].any(1))
        index = i + int(contacts[0]) if len(contacts) else None
        slides = np.flatnonzero(a[i:, k] != 43)
        slip = i + int(slides[0]) if len(slides) else len(t) - 1
        results.append(
            dict(
                frame=int(t.frame[i]),
                port=int(k),
                at=[round(float(p), 2) for p in (t.p.pos_x[i - 1, k], t.p.pos_y[i - 1, k])],
                velocity=round(float(t.p.speed_ground_x_self[i, k]), 3),
                travel=round(float(t.p.pos_x[slip, k] - t.p.pos_x[i - 1, k]), 2),
                slip=int(t.frame[slip]) if a[slip, k] == 29 else None,
                payback=int(t.frame[index]) if index is not None and hit[index, 1 - k] else None,
            )
        )
    return results


def describe(t, tape=None, *, pending=()):
    a = t.p.action_id
    changed = a[1:] != a[:-1]
    new = changed & (a[1:] > 13)
    strikes = new & (
        ((a[1:] >= 44) & (a[1:] <= 69))
        | np.isin(a[1:], [212, 214, 219, 220, 221, 222])
        | (a[1:] >= 346)
    )
    # A partner can be hit without the leader taking damage. Keep that
    # interaction, but require two leader impacts to score a trade.
    body, credited = audit.collision_damage(t, pending)
    contact = np.isin(t.h.kind[1:], (1, 2)) | credited
    parry = new & (
        (a[1:] == 345) & (t.p.hitlag[1:, ::-1] > t.p.hitlag[:-1, ::-1]) & (t.p.char_id[1:] == 14)
    )
    clank = new & np.isin(a[1:], [181, 237, 223, 226, 275, 205])
    armor = body & np.isin(a[1:], [27, 28]) & (t.p.hitstun[1:] == 0) & (t.p.char_id[1:] == 14)
    exchange = (contact | parry | clank).any(1)
    if not exchange.any():
        raise ValueError("Need a playable exchange")
    active = (a[1:] > 13).all(1) & (a[:-1] > 13).all(1) & (t.frame[1:] >= -39)
    # Exclude halo/death time and the final trip to each blast line, to
    # avoid crediting someone for being launched far out of reach.
    active &= np.cumsum(exchange[::-1])[::-1] > 0
    for lo, hi in intervals(t):
        j = np.flatnonzero(exchange[max(0, lo) : hi - 1])
        if len(j):
            active[lo + j[-1] + 1 : hi - 1] = False
    span = int(active.sum())
    secs = span / 60
    dx = np.diff(t.p.pos_x, axis=0)
    dy = np.diff(t.p.pos_y, axis=0)
    speed = np.hypot(dx, dy)
    st = (t.p.hitstun[:-1] > 0) | (t.p.hitlag[:-1] > 0)
    vx = dx * (~st)
    sdi = speed * (t.p.hitlag[:-1] > 1) * active[:, None]
    run = new & np.isin(a[1:], [15, 16, 17, 18, 19, 20, 21, 24, 27, 28, 39, 40, 41, 43, 236, 244, 245])
    short = new[:-1] & changed[1:] & active[:-1, None]
    wall = new & np.isin(a[1:], [202, 203, 204])
    lag = (t.p.hitlag[:-1] > 0).all(1)
    spacing = np.hypot(np.diff(t.p.pos_x[1:], axis=1).ravel(), np.diff(t.p.pos_y[1:], axis=1).ravel())
    live = active & ~lag
    # Number of distinct empty approach / defense frames between contacts.
    ts = np.flatnonzero(exchange)
    gaps = np.diff(np.r_[0, np.cumsum(active)[ts]])
    still = (speed.max(axis=1) < 0.4) & live
    floor = t.p.on_ground[1:].astype(bool)
    grounded = floor.all(1) & live
    attack_frames = (a[1:] >= 44) & (a[1:] <= 64)
    horizontal = np.abs(vx)
    # A multi-hit move can make a game look dense by itself. Track
    # distinct interactions and the changes of initiative separately.
    direct = contact & active[:, None]
    new_blow = direct.copy()
    for j in range(2):
        indices = np.flatnonzero(direct[:, j])
        multihit = (np.diff(indices) <= 10) & (a[indices[:-1], 1 - j] == a[indices[1:], 1 - j])
        new_blow[indices[1:][multihit], j] = False
    novel = new_blow.any(1) | (parry | clank).any(1)
    change = 0
    chased = 0
    previous = None
    sides = np.flatnonzero(new_blow.any(1))
    for i in sides:
        if previous is not None and i - previous <= 80 and active[previous:i].all():
            change += int(not (new_blow[i] & new_blow[previous]).any())
            moved = horizontal[previous + 1 : i + 1].sum(0)
            chased += int(((moved > 18) & new_blow[i, ::-1]).any())
        previous = i
    jumps = landings(t, tape) if tape is not None else []

    def count(q):
        return int(q[active].sum())

    def rate(q):
        return round(float(q[active].sum() / max(0.01, secs)), 2)

    def mean(q):
        return round(float(q[live].mean()), 2)

    return dict(
        first=int(t.frame[0]),
        last=int(t.frame[-1]),
        live_seconds=round(secs, 2),
        damage=round(float(np.maximum(0, np.diff(t.p.percent, axis=0)).sum()), 2),
        events=count(exchange),
        events_s=rate(exchange),
        attacks_s=rate(strikes),
        hits=count(contact.any(1)),
        trades=count(body.all(1)),
        impact_damage=round(float(np.diff(t.p.percent, axis=0)[credited].sum()), 2),
        parry=count(parry),
        armor=count(armor),
        states_s=rate(new),
        motion_s=rate(run),
        one_frame_s=round(int(short.sum()) / secs, 2),
        progress_s=rate(horizontal),
        distance_s=rate(speed),
        sdi_s=rate(sdi),
        wall=count(wall),
        respawn_and_kos_s=round((len(t) - span) / 60, 2),
        independent_s=rate(novel),
        turns=change,
        chases=chased,
        paybacks=sum(x["payback"] is not None for x in jumps),
        flat_landings=jumps,
        grounded=mean(grounded),
        ground_attacks=mean(attack_frames.any(1)),
        quiet=longest(~exchange & active),
        still=mean(still),
        static=longest(still),
        gap80=round(float(np.quantile(gaps, 0.8)), 1),
        far=mean(spacing > 28),
        close=mean(spacing < 14),
        landings=count(new & np.isin(a[1:], [70, 71, 72, 73, 74])),
        low=count((t.p.pos_y[1:].min(1) < -6)),
        swings=count(strikes),
        cadence=cadence(t),
    )


def inspect(folder):
    folder = Path(folder)
    if (folder / "config.json").exists():
        config = json.loads((folder / "config.json").read_text())
        if "match" in config:
            match = Match(**config["match"])
        else:
            match = Match(
                config["seed"], config.get("stage", "POKEMON_STADIUM"), config.get("chars", (14, 25))
            )
    elif folder.name == "ShellGame":
        match = Match(1197, "POKEMON_STADIUM", (14, 25), (0, 3))
    else:
        raise ValueError("No seed")
    with Engine(match, 1) as e:
        pads = np.load(folder / "inputs.npy")
        t = e.restart(pads)
        import phantoms

        pending = phantoms.observe(e, pads, t)
        full = describe(t, pads, pending=pending)
        breakdown = []
        for lo, hi in intervals(t):
            try:
                breakdown.append(describe(t[lo:hi], pads[lo:hi], pending=pending))
            except ValueError as ex:
                if str(ex) != "Need a playable exchange":
                    raise
                breakdown.append(
                    dict(first=int(t[lo].frame), last=int(t[hi - 1].frame), live_seconds=0, events=0)
                )
        return {**full, "stocks": breakdown}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", nargs="+", type=Path)
    p.add_argument("--json", type=Path)
    p.add_argument("--stocks", action="store_true")
    opt = p.parse_args()
    all_games = {}
    for folder in opt.games:
        row = inspect(folder)
        all_games[folder.name] = row
        print(folder.name, {k: v for k, v in row.items() if k != "stocks"})
        if opt.stocks:
            keys = "last damage events_s states_s attacks_s motion_s progress_s sdi_s grounded still quiet wall".split()
            print(*keys)
            for d in row["stocks"]:
                print(*(d[k] for k in keys))
    if opt.json:
        opt.json.write_text(json.dumps(all_games, indent=2) + "\n")


if __name__ == "__main__":
    main()
