"""A branch is only its parent and two streams of controller inputs.

Keep checkpoints for current leaves. Historical branches are compact, immutable
prefixes and can always be re-created from a seed, even in a different process.
"""

from dataclasses import dataclass, field
import numpy as np
import events as ev
from arena import blank
from functools import cached_property


def changed_fields(left, right, prefix=""):
    """Name the mismatching observation fields, including the fighter slot."""
    if left.tobytes() == right.tobytes():
        return []
    if left.ndim:
        return [
            name
            for i, (a, b) in enumerate(zip(left, right))
            for name in changed_fields(a, b, f"{prefix}[{i}]")
        ]
    if left.dtype.names:
        return [
            name
            for key in left.dtype.names
            for name in changed_fields(left[key], right[key], f"{prefix}.{key}" if prefix else key)
        ] or [prefix or "padding"]
    return [prefix]


class Divergence(RuntimeError):
    """An actual input replay disagrees with the proposed observation."""

    def __init__(self, node, actual, anchor):
        self.frame = node.frame
        self.anchor = anchor
        self.fields = changed_fields(node.end, actual)
        super().__init__(
            f"Trajectory diverged between {anchor} and {self.frame} in {', '.join(self.fields[:6])}"
        )


@dataclass(frozen=True)
class Beat:
    frame: int
    kind: str
    # Indexed by fighter. A move belongs to its user, damage to its recipient.
    moves: tuple
    boxes: tuple
    damage: tuple
    flags: tuple
    x: tuple
    y: tuple
    percent: tuple
    duration: int
    lull: int
    losses: tuple
    grade: float = 0.0
    characters: tuple = (2, 18)
    motion: tuple = ()
    # Same direct body attack still playing through the incoming segment.
    # A long gap between impacts need not mean another input was chosen.
    continuing: bool = False
    # A fresh aerial on the first possible frame after canceling the last
    # aerial's landing. This can require a new input even for the same move.
    after_cancel: bool = False

    @property
    def actor(self):
        if self.moves[0] and self.moves[1]:
            return 2
        if self.moves[1]:
            return 1
        if self.moves[0]:
            return 0
        return -1

    def summary(self, items=None):
        from roster import SHORT
        who = tuple({1:"Fx", 2:"F", 14:"Y", 18:"M", 25:"G"}.get(c, SHORT.get(c,str(c)))
                    for c in self.characters)
        if who[0]==who[1]:
            who=tuple(f"{s}{i+1}" for i,s in enumerate(who))
        words = [f"{self.frame:5}", f"{self.duration:3}", self.kind]
        for j, m in enumerate(self.moves):
            if m and items and j in items:
                owner, label, spawn = items[j]
                source = who[owner] if owner in (0, 1) else "item"
                words.append(f"{source} {label} #{spawn}")
            elif m:
                move = ev.name(m, j, self.characters[j])
                box = "" if self.boxes[j] == 255 else f".{self.boxes[j]}"
                words.append(f"{who[j]} {move}{box}")
        for j, flags in enumerate(self.flags):
            tags = ev.tags(flags & ~(ev.ATTACK | ev.LOW | ev.HIT | ev.SLIP | ev.TURN | ev.TECH))
            if tags:
                words.append(who[j] + "+" + "+".join(tags))
        return (
            " ".join(words)
            + "  "
            + " ".join(
                f"{p:5.1f}% @ {x:.0f},{y:.0f}" for p, x, y in zip(self.percent, self.x, self.y)
            )
            + f"  {self.grade:4.1f}"
        )


def pair(rows):
    return tuple(float(x) for x in rows)


def immediate_aerial(origin, o, j, move):
    """Follow an aerial through its landing, the slip and a second swing."""
    old = int(origin.p["action_id"][j])
    if not 65 <= old <= 69 or not 65 <= move <= 69:
        return False
    if not origin.p["hitlag"][j] or not origin.p["hitlag"][1 - j]:
        return False
    if o.h.kind[-1, 1 - j] != 1 or o.h.source[-1, 1 - j] != j:
        return False
    actor = o.p[:, j]
    a = actor.action_id
    # Consecutive collisions alone aren't enough. There must be just one
    # frame in the first landing animation and one frame of Fall.
    land = int(np.argmax(a != old))
    return bool(
        land + 2 < len(a)
        and a[land] == old + 5
        and actor.on_ground[land]
        and a[land + 1] == 29 and not actor.on_ground[land + 1]
        and (a[land + 2:] == move).all()
        and actor.hitlag[-1]
    )


def same_attack(previous, beat):
    """One input can cause many impacts and even change action ID mid-move."""
    if beat.kind not in ("hit", "trade") or beat.after_cancel:
        return False
    if beat.moves == previous.moves:
        return beat.continuing or beat.frame - previous.frame <= 10
    j = beat.actor
    if not beat.continuing or j not in (0, 1) or previous.actor != j:
        return False
    a, b = previous.moves[j], beat.moves[j]
    if 70 <= b <= 74 and a == b - 5:
        return True
    from partners import SPIN

    return a in SPIN and b in SPIN and beat.characters[j] == 10


def interpret(o, z, kind=None, grade=0.0, *, origin=None):
    p = o[-1].p
    flags = tuple(int(x) for x in z["flags"])
    moves = [int(x) for x in z.move[::-1]]
    for j in (0, 1):
        if not moves[j] and flags[1 - j] & ev.GRAB:
            moves[j] = int(p[j].action_id)
            if moves[j] in [213, 215]:
                moves[j] -= 1
    if not kind:
        f = flags[0] | flags[1]
        if z.death_at[0] and z.death_at[0] == z.death_at[1]:
            kind = "double"
        elif z.death_at.any():
            kind = "KO"
        elif flags[0] & flags[1] & ev.HIT:
            kind = "trade"
        elif f & ev.HIT:
            kind = "hit"
        elif f & ev.GRAB:
            kind = "grab"
        elif f & ev.CLANK:
            kind = "clash"
        elif f & ev.PS:
            kind = "parry"
        elif f & ev.BREAK:
            kind = "break"
        elif f & ev.SHIELD:
            kind = "shield"
        else:
            kind = "move"
    actor = 0 if moves[0] and not moves[1] else 1 if moves[1] and not moves[0] else -1
    continuing = bool(
        kind == "hit" and actor >= 0 and not (flags[actor] & ev.ATTACK)
        and o.h.kind[-1, 1-actor] == 1 and o.h.source[-1, 1-actor] == actor
        and p[actor].action_id == moves[actor]
    )
    after_cancel = False
    if origin is not None and kind == "hit" and actor >= 0:
        move = moves[actor]
        if flags[actor] & ev.EC:
            after_cancel = immediate_aerial(origin, o, actor, move)
        if p[actor].char_id == 10 and move in (344, 346, 359, 360):
            # Squall Hammer may cross the floor repeatedly. Follow the
            # leader's animation clock across landings and Nana's hits.
            actions = o.p.action_id[:, actor]
            clock = o.p.action_frame[:, actor]
            continuing = bool(
                origin.p["action_id"][actor] in (344, 346)
                and ((actions == 344) | (actions == 346)).all()
                and origin.p["action_frame"][actor] <= clock[0]
                and (clock[:-1] <= clock[1:]).all()
            )
        elif 70 <= move <= 74 and origin.p["action_id"][actor] == move - 5:
            # Late landing hit, including delayed glancing damage.
            actions = o.p.action_id[:, actor]
            continuing = bool(
                o.h.kind[-1, 1 - actor] in (0, 1)
                and ((actions == move - 5) | (actions == move)).all()
            )
        elif 219 <= move <= 222 and origin.p["action_id"][actor] == move:
            continuing = bool((o.p.action_id[:, actor] == move).all())
        elif continuing or (
            44 <= move <= 69
            and o.h.kind[-1, 1 - actor] == 0
            and origin.p["action_id"][actor] == move
            and o.p.percent[-1, 1 - actor] > origin.p["percent"][1 - actor]
            and (o.p.hitlag[1:, 1 - actor] > o.p.hitlag[:-1, 1 - actor]).any()
        ):
            # A later grazing hit can pay its damage after hitlag with no
            # new collision record. Count it with the same uninterrupted
            # swing. A reset animation clock is a new decision.
            clock = o.p.action_frame[:, actor]
            continuing = bool(
                origin.p["action_id"][actor] == move
                and (o.p.action_id[:, actor] == move).all()
                and origin.p["action_frame"][actor] <= clock[0]
                and (clock[:-1] <= clock[1:]).all()
            )
    return Beat(
        int(o.frame[-1]),
        kind,
        tuple(moves),
        tuple(int(x) for x in z.box[::-1]),
        pair(z.dmg),
        flags,
        pair(p["pos_x"]),
        pair(p["pos_y"]),
        pair(p["percent"]),
        len(o),
        int(z.lull[0]),
        tuple(bool(i) for i in z.death_at),
        float(grade),
        tuple(int(i) for i in p["char_id"]),
        tuple(tuple(float(v) for v in z[k]) for k in ("stride","steps","still","floor_move","slide_di","jump_land")),
        continuing,
        after_cancel,
    )


@dataclass(eq=False)
class Path:
    parent: object
    pads: np.ndarray
    end: np.record
    beat: Beat
    score: float
    snap: object = field(default=None, repr=False)

    @cached_property
    def history(self):
        return (() if self.parent is None else self.parent.history) + (self.beat,)

    @property
    def frame(self):
        return self.beat.frame

    def pieces(self, until=None):
        rows = []
        node = self
        while node is not until:
            rows.append(node.pads)
            node = node.parent
        rows.reverse()
        return rows

    def tape(self, after=None):
        return np.concatenate(self.pieces(after)) if after is not self else blank(0)

    def describe(self, after=None):
        for b in self.history[len(after.history) if after else 0 :]:
            print(b.summary())

    def verify(self, trace):
        """Check every recorded endpoint against a continuous run from reset."""
        node = self
        route = []
        while node is not None:
            route.append(node)
            node = node.parent
        last = -123
        for node in reversed(route):
            i = node.frame + 122
            if not 0 <= i < len(trace):
                raise RuntimeError(f"Missing trajectory at {node.frame}")
            if node.end.tobytes() != trace[i].tobytes():
                raise Divergence(node, trace[i], last)
            last = node.frame

    def restore(self, e, retain=True):
        # A portable restore or a new Engine invalidates local checkpoints. The tape
        # remains authoritative, so recover from the nearest usable ancestor.
        cur = self
        while cur and not e.owns(cur.snap):
            cur = cur.parent
        if cur:
            e.rollback(cur.snap)
        else:
            e.reset()
        if cur is not self:
            e.advance(self.tape(cur))
        if e.now.tobytes() != self.end.tobytes():
            raise Divergence(self, e.now, cur.frame if cur else -123)
        if retain and cur is not self:
            self.snap = e.checkpoint()


def add(parent, pads, trace, stats, kind=None, grade=0.0):
    beat = interpret(trace, stats, kind, grade, origin=parent.end if parent else None)
    if beat.frame != (parent.frame if parent else -123) + len(pads) or len(trace) != len(pads):
        raise ValueError("Discontinuous path")
    # .copy() is important. Slicing a sample here would pin a whole population.
    return Path(
        parent, pads.copy(), trace[-1].copy(), beat, (parent.score if parent else 0) + grade
    )


def attach(e, parent, pads, kind=None, grade=0.0):
    if parent:
        parent.restore(e)
    else:
        e.reset()
    before = e.last.copy()
    trace = e.advance(pads)
    child = add(parent, pads, trace, ev.measure(before, trace)[0], kind, grade)
    child.snap = e.checkpoint()
    return child


def root(e, tape):
    """Reconstruct the event history of any raw prefix, including solver results."""
    e.reset()
    return follow(e, None, tape)


def follow(e, path, tape):
    """Split a multi-contact route without replaying its shared prefix."""
    if path is not None:
        path.restore(e)
    before = e.last.copy()
    o = e.advance(tape)
    if len(o) != len(tape):
        raise ValueError("Input runs past the end of the game")
    for at,t,stats in segments(before,o,continuation=path is not None):
        path = add(path, tape[at:t], o[at:t], stats)
    path.snap = e.checkpoint()
    return path


def history(before,trace):
    """Canonical event list from a continuous trace, independent of branch cuts."""
    return tuple(
        interpret(trace[a:b], stats, origin=trace[a - 1] if a else before[0])
        for a, b, stats in segments(before, trace)
    )


def segments(before,o,*,continuation=False):
    p = o.p
    a = p.action_id
    diff = np.diff(p.percent, axis=0)
    contact = (diff > 0.001) & (
        (o.h.kind[1:] > 0)
        | (
            (p.hitstun[1:] > 0)
            & ((diff > 1.01) | ((a[:-1] >= 239) & (a[:-1] <= 243)) | (a[:-1] == 275))
        )
    )
    start = np.isin(a[1:], [181, 205, 223, 226, 237, 275]) & (a[:-1] != a[1:])
    start |= ((p.char_id[1:] == 14) & np.isin(a[1:], [344,345])
              & (a[1:] != a[:-1]) & (p.hitlag[1:,::-1] > p.hitlag[:-1,::-1]))
    death = np.diff(p.stocks.astype(int), axis=0) < 0
    breaks = np.flatnonzero(np.any(contact | start | death, axis=1)) + 2
    if continuation and len(o):
        first = o.p[0]
        if (o.h.kind[0].any() or (first.stocks != before.p.stocks[0]).any()
                or (np.isin(first.action_id,[181,205,223,226,237,275,344,345])
                    & (before.p.action_id[0]!=first.action_id)).any()):
            breaks=np.union1d(breaks,[1])
    at = 0
    for t in sorted(set(breaks.tolist() + [len(o)])):
        r = o[at:t]
        yield at,t,ev.measure(before,r)[0]
        before = r[-1:]
        at = t
