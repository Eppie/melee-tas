"""Judge what the controllers achieved without using the expansion score.

A three-hit setup can cost three regular search steps or be delivered in
one proposal. Once it has happened, those are the same three attacks.
"""

import events as ev
import paths

EVENTS = ("hit", "trade", "parry", "grab", "clash")
FOOTWORK = ev.PIVOT | ev.MOON | ev.WAVE | ev.EC | ev.NIL | ev.LEDGEDASH | ev.TDROP | ev.TEETER
RECOVERY = ev.SLIDE | ev.WALL | ev.CEIL | ev.METEOR | ev.LEDGE | ev.PS
INTERRUPT = ("clash", "parry", "grab")


def results(beats):
    """Score a full stock on a per-action clock. Inputs are observed beats only."""
    previous = None
    total = 0.0
    amount = 0
    run = 0
    pending = None
    contact = None
    prior_damage = 0
    for b in beats:
        if b.kind not in EVENTS:
            continue
        if previous and paths.same_attack(previous, b):
            if b.actor in (0, 1) and not b.flags[1 - b.actor] & ev.TRUE:
                run = 0
            prior_damage += sum(b.damage)
            previous = b
            continue
        j = b.actor
        elapsed = b.frame - previous.frame if previous else b.duration
        hit = j in (0, 1) and b.damage[1 - j] > 0
        fresh = b.after_cancel or not contact or (b.moves, b.boxes) != (contact.moves, contact.boxes)
        amount += 1
        # Pay for the pace of independent actions. Long gaps between
        # interactions matter even if the next hit is strong.
        value = 9.0 + min(2.8, 0.22 * sum(b.damage))
        if previous:
            value += max(-5, min(2.5, 0.18 * (34 - elapsed)))
        if not fresh:
            value -= 3.8
        if b.motion:
            value -= min(4.0, 0.22 * max(0, sum(b.motion[2]) - 13))
        if hit:
            travel = b.motion[0][j] if b.motion else 0
            offense = b.flags[j]
            defense = b.flags[1 - j]
            link = previous and previous.actor == j and defense & ev.TRUE
            escape = bool(offense & RECOVERY)
            skill = bool(offense & FOOTWORK)
            # A movement aid matters on the contact it actually creates.
            # A last-instant escape is especially good if it leads to a reply.
            if elapsed <= 50:
                value += 3.5 * skill + 5.2 * escape
                value += min(3.0, max(0, travel - 5) * 0.20)
                if defense & (RECOVERY | ev.TECH) and travel >= 9:
                    value += 3.0
                if previous and previous.actor == 1 - j and (travel >= 11 or escape):
                    value += 1.8
            # A check or catch is only valuable once the reply develops.
            if pending and pending[0] == j and b.frame - pending[1] <= 72:
                if all(m not in (219, 220, 221, 222) for m in b.moves):
                    value += 2.3 * (travel >= 7 or skill or bool(link))
            if link and fresh and elapsed <= 46:
                run += 1
                value += min(4.5, 1.6 + run * 0.82)
                if 0 < prior_damage < 8:
                    value += 3.0
            else:
                run = 0
        else:
            run = 0
        # An ordinary throw is part of the earlier grab. The catcher
        # still has to win the contest *after* the launch.
        if b.kind in INTERRUPT:
            pending = (j, b.frame)
        elif not any(219 <= m <= 222 for m in b.moves):
            pending = None
        prior_damage = sum(b.damage)
        total += max(-4, min(26, value))
        contact = previous = b
    return total / max(3, amount)


def trade_delays(beats):
    """Spot repeated long resets during the buildup to a simultaneous exit.

    Ignore respawns and the final trip to the blast zone. The clock starts
    at the last impact of each attack. A single flight is fine. Give a
    little more time for a real wall or ceiling recovery, but let a decisive
    single KO compete if play keeps stopping to set up another trade.
    """
    prev = None
    window = []
    for b in beats:
        if b.kind in ("KO", "respawn"):
            window.clear()
            prev = None
        if b.kind not in EVENTS:
            continue
        if prev is not None and not paths.same_attack(prev, b):
            length = b.frame - prev.frame
            escape = (b.flags[0] | b.flags[1]) & (ev.WALL | ev.CEIL | ev.METEOR | ev.LEDGE)
            excess = max(0, length - (66 if escape else 52))
            window.append((prev.frame, b.frame, length, excess, b.kind == "trade"))
            if len(window) > 5:
                del window[0]
            long = [row for row in window if row[3] >= 8]
            if len(long) >= 2 and sum(x[4] for x in window) >= 2 and sum(x[3] for x in long) >= 48:
                return dict(start=long[0][0], through=b.frame, intervals=[x[2] for x in long])
        prev = b
