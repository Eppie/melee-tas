"""Event detection on the actual motion, shared by search and analysis."""

import numpy as np
from arena import lib, INT, PTR, SAMPLE

FLAGS = """PIVOT MOON EC SLIDE WALL CEIL JUMP NIL WAVE TEETER LEDGEDASH TECH PS SHIELD
CLANK GRAB BREAK TRUE ATTACK LOW FIRST TURN TDROP CORNER SLIP LEDGE HIT METEOR FLOOR STUN BOOST""".split()
(
    PIVOT,
    MOON,
    EC,
    SLIDE,
    WALL,
    CEIL,
    JUMP,
    NIL,
    WAVE,
    TEETER,
    LEDGEDASH,
    TECH,
    PS,
    SHIELD,
    CLANK,
    GRAB,
    BREAK,
    TRUE,
    ATTACK,
    LOW,
    FIRST,
    TURN,
    TDROP,
    CORNER,
    SLIP,
    LEDGE,
    HIT,
    METEOR,
    FLOOR,
    STUN,
    BOOST,
) = (1 << i for i in range(len(FLAGS)))
STATS = np.dtype(
    [
        (k, "<i4")
        for k in """flags move box whiff idle free miss clumsy halo attack_at launch_at tech_at
         arrive_at death_at last_stun earliest boost_laps lull""".split()
    ]
    + [
        (k, "<f4")
        for k in "dmg distance lowest closest travel stride slide_di takeoff steps still floor_move jump_land".split()
    ]
)
lib.summarize.argtypes = [INT, INT, PTR, PTR, PTR, PTR, INT]
lib.summarize.restype = None
if lib.stats_bytes() != STATS.itemsize:
    raise RuntimeError("Unexpected event layout")


def measure(root, out, counts=None, *, threads=1):
    if not 1 <= threads <= 64:
        raise ValueError("Use 1 to 64 workers")
    if root.dtype != SAMPLE or root.shape != (1,) or out.dtype != SAMPLE or out.ndim not in (1, 2):
        raise ValueError("Expected a root observation and one or more sequences")
    if out.ndim == 1:
        out = out[None, :]
    n, t = out.shape
    if counts is None:
        counts = np.full(n, t, np.int32)
    if (
        not out.flags.c_contiguous
        or counts.shape != (n,)
        or counts.dtype != np.int32
        or not counts.flags.c_contiguous
    ):
        raise ValueError("Expected contiguous simulations")
    if len(counts) and (counts.min() < 0 or counts.max() > t):
        raise ValueError("Observation count outside the requested horizon")
    z = np.empty((n, 2), STATS).view(np.recarray)
    lib.summarize(
        n, t, root.ctypes.data, out.ctypes.data, counts.ctypes.data, z.ctypes.data, min(threads, n or 1)
    )
    return z


def tags(flags):
    return [s.lower() for i, s in enumerate(FLAGS) if flags & (1 << i)]


COMMON = {
    44: "jab",
    45: "jab2",
    46: "jab3",
    47: "rapid jab startup",
    48: "rapid jab",
    49: "rapid jab finish",
    50: "dash attack",
    51: "ftilt↑",
    52: "ftilt↑",
    53: "ftilt",
    54: "ftilt↓",
    55: "ftilt↓",
    56: "utilt",
    57: "dtilt",
    58: "fsmash↑",
    59: "fsmash↑",
    60: "fsmash",
    61: "fsmash↓",
    62: "fsmash↓",
    63: "usmash",
    64: "dsmash",
    65: "nair",
    66: "fair",
    67: "bair",
    68: "uair",
    69: "dair",
    70: "nair landing",
    71: "fair landing",
    72: "bair landing",
    73: "uair landing",
    74: "dair landing",
    212: "grab",
    214: "dash grab",
    217: "pummel",
    219: "fthrow",
    220: "bthrow",
    221: "uthrow",
    222: "dthrow",
    237: "clank",
    238: "clank",
    256: "slow ledge attack",
    257: "quick ledge attack",
}
EXTRA = (
    {
        347: "punch",
        348: "punch",
        349: "boost",
        350: "boost",
        351: "boost",
        352: "boost",
        353: "dive",
        354: "dive",
        355: "dive",
        356: "dive",
        357: "kick",
        358: "kick",
        359: "kick",
        360: "kick",
        361: "kick",
    },
    {
        **dict.fromkeys(range(341, 349), "shield breaker"),
        **dict.fromkeys(range(349, 367), "dancing blade"),
        367: "dolphin slash",
        368: "dolphin slash",
        369: "counter",
        370: "counter",
        371: "counter",
        372: "counter",
    },
)


FOX = {
    **dict.fromkeys(range(341, 347), "laser"),
    **dict.fromkeys(range(347, 353), "illusion"),
    **dict.fromkeys(range(353, 360), "Fire Fox"),
    **dict.fromkeys(range(360, 370), "shine"),
}


YOSHI = {
    **dict.fromkeys(range(341, 346), "guard"),
    **dict.fromkeys(range(346, 356), "Egg Lay"),
    **dict.fromkeys(range(356, 364), "Egg Roll"),
    **dict.fromkeys(range(364, 366), "Egg Throw"),
    **dict.fromkeys(range(366, 369), "Yoshi Bomb"),
    369: "Yoshi Bomb star",  # item contact, outside Yoshi's actual action table
}
GANON = {
    **dict.fromkeys(range(347, 349), "Warlock Punch"),
    **dict.fromkeys(range(349, 353), "Gerudo Dragon"),
    **dict.fromkeys(range(353, 357), "Dark Dive"),
    **dict.fromkeys(range(357, 363), "Wizard's Foot"),
}


def name(move, side, character=None):
    if move in COMMON:
        return COMMON[move]
    if character is None:
        return EXTRA[side].get(move, str(move))
    from roster import motion_labels

    specials = {1: FOX, 2: EXTRA[0], 18: EXTRA[1], 14: YOSHI, 25: GANON}.get(character)
    if character == 22:
        specials = {
            **FOX,
            **dict.fromkeys(range(353, 360), "Fire Bird"),
            **dict.fromkeys(range(347, 353), "Phantasm"),
        }
    if specials is None:
        specials = motion_labels(character)
    return specials.get(move, str(move))


def landing_flags(trace):
    """Per leader, 0 off, 1 L-cancel, 2 missed. Singles recording hook."""
    return (trace.status[..., None] >> np.array([2, 4], dtype=np.uint8)) & 3


def trigger_audit(trace):
    """Check actual landings and the independent seven-frame input rule."""
    a = trace.p.action_id
    land = (a[1:] >= 70) & (a[1:] <= 74) & (a[1:] != a[:-1])
    missed = land & (trace.since_trigger[1:] >= 7)
    if a.shape[-1] == 2:
        status = landing_flags(trace)
        changed = status[1:] != status[:-1]
        # A body hit can overwrite the landing action on the same frame.
        # Hitlag can also hold the flag, which is only one landing.
        land |= changed & (status[1:] != 0)
        missed |= changed & (status[1:] == 2)
    return dict(landing_counts=land.sum(0).tolist(), missing=trace.frame[1:][missed.any(1)].tolist())
