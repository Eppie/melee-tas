"""Score the consequences of an exchange and preserve alternatives by outcome."""

from dataclasses import dataclass
import numpy as np
from geometry import layout
import events as ev


@dataclass(frozen=True)
class Aim:
    actor: int = -1
    task: str = "free"
    side: int = 0
    intensity: float = 1
    target: float = 115


def has(flags, mask):
    return (flags & mask) != 0


def recent(node, side, limit=9):
    return [b for b in reversed(node.history) if b.moves[side]][:limit]


def wall_interest(history):
    """Fade the incentive to steer *towards* a recent wall exchange.
    Missing a tech stays disqualifying, no matter how many came before.
    """
    mask=ev.WALL|ev.CEIL
    clips=sum(bool((b.flags[0]|b.flags[1])&mask) for b in history)
    recent_hits=0
    for b in reversed(history[-6:]):
        if any(b.losses) or b.kind=="respawn":
            break
        if (b.flags[0]|b.flags[1])&mask:
            recent_hits+=1
    return max(0.,1.-.14*max(0,clips-2))/(1.+1.35*recent_hits*recent_hits),recent_hits


def approach(parent, aim, end, c, z, *, varied=False):
    # Compare alternatives starting at the same contact, on a shared clock.
    stage = layout(parent.end)
    flags = z["flags"]
    either = flags[:, 0] | flags[:, 1]
    total = z.dmg.sum(1)
    damage = total > 0.001
    trade = (z.dmg > 0).all(1)
    whiff = z.whiff.sum(1)
    capture = has(either, ev.GRAB)
    parry = has(either, ev.PS)
    clash = has(either, ev.CLANK)
    death = (z.death_at > 0).any(1)
    interaction = damage | capture | parry | clash
    default = aim.task == "free"
    clean = (z.miss.sum(1) == 0) & ~has(either, ev.SHIELD | ev.BREAK) & (z.clumsy.max(1) < 16)
    ok = clean & interaction & ~death
    hp = end.percent
    x = end.pos_x
    y = end.pos_y
    # Repetition of a flair alone gives no credit. The observed conversion
    # matters. Discount fast hits only once the route fails to go anywhere.
    val = 2.8 * damage + 0.27 * np.minimum(total, 14) + 0.05 * np.maximum(total - 14, 0)
    val += 1.52 * has(either, ev.TRUE) - 0.16 * c - 0.018 * np.maximum(c - 36, 0) ** 1.55
    val += 2.8 * capture + 2.7 * clash + 1.8 * parry
    val -= 0.27 * np.maximum(z.lull[:, 0] - 12, 0)
    val -= 0.48 * z.idle.sum(1) + 0.8 * z.clumsy.sum(1) + 2.25 * whiff
    if parent.beat.kind in ("parry", "clash", "grab"):
        val += 1.7 * damage - 0.28 * c * (~damage)
    # Preserve one controlled interruption. Avoid shield stalls and empty swings.
    if sum(b.kind in ("parry", "clash") for b in parent.history[-6:]) >= 2:
        val -= 6 * (clash | parry)
    feature = np.zeros(len(c))
    wall_uses = sum(bool((b.flags[0] | b.flags[1]) & (ev.WALL | ev.CEIL)) for b in parent.history)
    wall_bonus = 1 if aim.task in ("wall", "below", "climb") else max(0.09, 1 - wall_uses * 0.16)
    feature_weight=1.
    if varied and wall_uses:
        feature_weight,_=wall_interest(parent.history)
        wall_bonus=min(wall_bonus,feature_weight)
    focus = np.zeros(len(c))
    fresh = np.zeros(len(c))
    for j in (0, 1):
        k = 1 - j
        f = flags[:, j]
        g = flags[:, k]
        attack = (z.dmg[:, k] > 0) | has(g, ev.GRAB)
        m = z.move[:, k]
        b = z.box[:, k]
        previous = recent(parent, j)
        # Different launchers and different parts of the same move are useful.
        novelty = np.ones(len(c)) * 1.05
        for age, old in enumerate(previous[:7]):
            same = m == old.moves[j]
            novelty -= same * (2.95 if age == 0 else 1.28 / (0.4 + age))
            novelty -= same * (b == old.boxes[j]) * (1.3 if age < 2 else 0.5)
        fresh += novelty * attack
        if previous:
            last = previous[0]
            uninterrupted = 0
            for old in reversed(parent.history[-6:]):
                if old.actor != j:
                    break
                uninterrupted += 1
                if not old.flags[k] & ev.TRUE:
                    break
            if uninterrupted:
                feature += (
                    min(uninterrupted * 0.55, 2.5) * has(g, ev.TRUE) * attack * (m != last.moves[j])
                )
            if last is parent.beat and 0 < last.damage[k] < 8:
                val += 2.05 * attack * has(g, ev.TRUE) * (m != last.moves[j])
        connected = (attack | clash | has(g, ev.PS)) & (c < 55)
        # The other player can exploit a slide-off by meeting them there.
        feature += connected * (
            3.05 * has(f, ev.PIVOT)
            + 3 * has(f, ev.MOON)
            + 4.0 * has(f, ev.EC)
            + 2.4 * has(f, ev.WAVE)
            + 1.9 * has(f, ev.NIL | ev.TEETER)
            + (2 if not any(x.flags[j] & ev.CORNER for x in parent.history[-5:]) else -1.2)
            * has(f, ev.CORNER)
            + 4 * has(f, ev.TDROP | ev.LEDGEDASH)
        )
        # Only promote a precision tech if play continues straight out of it.
        feature += has(f, ev.SLIDE) * (1.5 + 2.6 * (c < 43) + 4.2 * attack)
        feature += (
            wall_bonus * has(f, ev.WALL | ev.CEIL) * (4.0 + 4.5 * attack + 1.4 * has(f, ev.JUMP))
        )
        feature += has(f, ev.METEOR) * (2.5 + 1.5 * attack)
        feature += has(f, ev.FLOOR) * attack * 1.15
        feature += has(f, ev.EC) * (~connected) * 1.25
        if parent.beat.flags[j] & ev.PS:
            feature += attack * 2
        if aim.actor == j:
            focus += attack * (3.6 if not default else 1.7) - 1.6 * ((z.dmg[:, j] > 0) & ~trade)
        # Diving off the platform, then missing the followup is expensive.
        val -= (m >= 367) * 2.8 * attack
        val -= 0.45 * (m == 44) * attack
        if aim.task in ("duel", "trade", "pivot", "turn", "rush"):
            focus -= 0.145 * np.maximum(abs(x[:, j]) - (56 + stage.offset), 0) + 0.14 * np.maximum(-y[:, j], 0)
            if aim.task in ("duel", "trade"):
                focus -= 0.044 * np.maximum(abs(x[:, j]) - 22, 0) + 0.03 * np.maximum(
                    28 - y[:, j], 0
                )
        if aim.task == "platform":
            focus += has(f, ev.SLIDE) * 4 + has(f, ev.EC | ev.NIL | ev.TEETER) * 1.4
            focus -= 0.21 * np.maximum(abs(x[:, j]) - ((stage.platform_ends or (stage.edge,))[-1] - 6.6), 0) + 0.11 * np.maximum(-y[:, j], 0)
            dy = np.abs(y[:, j] - stage.platform_y)
            focus += 0.035 * np.maximum(40 - dy, 0)
        if aim.task == "climb":
            focus += (
                0.15 * np.minimum(y[:, j], 8)
                - 0.17 * np.maximum(abs(x[:, j]) - (60 + stage.offset), 0)
                + end.jumps_left[:, j] * 1.6
            )
            focus += 1.2 * has(f, ev.SLIDE | ev.EC | ev.LEDGE)
            focus -= 2.5 * ((end.action_id[:, j] == 35) | (end.action_id[:, j] == 368))
        if aim.task in ("coast", "wall", "below", "finish", "duel"):
            s = aim.side or (1 if (parent.beat.x[0] + parent.beat.x[1]) >= 0 else -1)
            depth = s * x[:, j]
            if aim.task == "coast":
                focus += 0.083 * np.minimum(depth, 70 + stage.offset) - 0.049 * np.maximum(y[:, j] - 8, 0)
            if aim.task in ("wall", "below"):
                focus += 0.072 * np.minimum(depth, 68 + stage.offset) - 0.10 * np.maximum(y[:, j], -20)
                focus += has(f, ev.WALL | ev.CEIL) * (6.5*feature_weight) + has(f, ev.LOW) * 0.65
            if aim.task == "finish":
                focus += 0.044 * np.minimum(abs(x[:, j]), 87 + stage.offset) - 0.023 * np.maximum(y[:, j], -40)
            if aim.task == "duel":
                progress = np.minimum(
                    z.dmg[:, j], np.maximum(aim.target - hp[:, j] + z.dmg[:, j], 0)
                )
                focus += 0.27 * progress + 0.5 * has(g, ev.TRUE)
    if aim.task == "turn":
        focus += has(either, ev.SLIDE | ev.WALL | ev.CEIL) * 2.8
        if parent.beat.actor in (0, 1):
            focus += 2.5 * (z.dmg[:, parent.beat.actor] > 0) * (c < 40)
    # Echo an earlier trade, with the roles or side
    # reversed. The payoff has to match both moves in the same collision.
    if aim.task in ("trade", "finish") and trade.any():
        for prev in reversed(parent.history[:-4]):
            if prev.kind != "trade":
                continue
            echo = (z.move[:, 0] == prev.moves[1]) & (z.move[:, 1] == prev.moves[0])
            swapped = (z.move[:, 0] == prev.moves[0]) & (z.move[:, 1] == prev.moves[1])
            focus += echo * trade * 1.6 * (x.sum(1) * sum(prev.x) < 0) + swapped * trade * 2
            break
    if aim.task == "trade":
        focus += trade * 23 + clash * 3 - 0.035 * np.maximum(y, 0).sum(1)
    if aim.task == "pivot":
        focus += has(either, ev.PIVOT | ev.MOON | ev.CORNER) * 5
    if aim.task == "rush":
        focus += has(either, ev.TRUE) * 1.6
    if aim.task == "finish":
        for i, old in enumerate(parent.history):
            if old.kind in ("KO", "double") and i:
                for j, m in enumerate(parent.history[i - 1].moves):
                    if m:
                        focus -= 4 * (z.move[:, 1 - j] == m)
    trades = sum(b.kind == "trade" for b in parent.history[-6:])
    if trades:
        val -= trade * (2.6 + 2.6 * trades)
    val += 2.1 * trade + fresh + feature
    return ok, val, focus * aim.intensity


def select(scores, keys, maximum, per=1):
    accepted = []
    seen = {}
    for i in np.argsort(-scores, kind="stable"):
        if not np.isfinite(scores[i]):
            break
        key = int(keys[i])
        if seen.get(key, 0) >= per:
            continue
        seen[key] = seen.get(key, 0) + 1
        accepted.append(int(i))
        if len(accepted) == maximum:
            break
    return accepted


def shortlist(parent, aim, out, c, z, cap=25, *, adjust=None, details=False):
    """Reserve space for rare categories before comparing the general ranking."""
    p = out.p[:, -1]
    ok, val, focus = approach(parent, aim, p, c, z, varied=adjust is not None)
    if adjust:
        adjust(parent,out,c,z,val,focus)
    i = np.flatnonzero(ok)
    if not len(i):
        if details:
            return [],val,focus,ok
        return [], val, focus
    k = z.move[i, 0].astype(np.int64) * 512 + z.move[i, 1]
    flags = z["flags"][i, 0] | z["flags"][i, 1]
    types = flags & (
        ev.SLIDE
        | ev.WALL
        | ev.CEIL
        | ev.EC
        | ev.CLANK
        | ev.GRAB
        | ev.PS
        | ev.PIVOT
        | ev.MOON
        | ev.NIL
        | ev.WAVE
        | ev.TDROP
        | ev.LEDGEDASH
        | ev.CORNER
    )
    base = k * 2**25 + types
    score = val[i] + focus[i]
    bucket = (p.pos_x[i].mean(1) // 11).astype(int) * 47 + (p.pos_y[i].mean(1) // 12).astype(int)
    distinct = base * 1024 + bucket
    keep = select(score, base, cap)
    if len(keep) < cap:
        keep = list(dict.fromkeys(keep + select(score, distinct, cap)))[:cap]
    rare = select(score + np.where(types != 0, 0, -np.inf), types, 8)
    near = select(score - 0.25 * np.maximum(out.p.pos_y[i, -1].mean(1), -40), k, 3)
    trades = (z.dmg[i] > 0).all(1)
    strikes = []
    if trades.any():
        strength = np.hypot(p.speed_x_attack[i], p.speed_y_attack[i])
        both = strength.min(1)
        power = both * 5 - abs(strength[:, 0] - strength[:, 1])
        strikes = select(power + 0.2 * score + np.where(trades, 0, -np.inf), distinct, 6)
    selected=[i[j] for j in dict.fromkeys(keep + rare + near + strikes)]
    if details:
        return selected,val,focus,ok
    return selected,val,focus
