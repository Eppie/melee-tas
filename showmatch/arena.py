"""Input-only forks of a match. The first array row is Slippi frame -122."""

import ctypes as ct
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time
import weakref
import numpy as np
import melee_sim as sim
from melee_sim import dtypes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAD = dtypes.input_player_dtype()
HIT = np.dtype(
    [("action", "<u2"), ("kind", "u1"), ("source", "u1"), ("hitbox", "u1"), ("reserved", "u1")]
)


def sample_dtype(players):
    """Keep the compact singles layout. Larger matches share a four-port buffer."""
    def ports(name, dtype):
        yield name, dtype, players
        if players == 3:
            # Keep the inactive fourth slot initialized across copies and
            # checkpoints. Buffered playback hashes every byte of the trace.
            yield "_unused_" + name, dtype

    return np.dtype([
        *ports("p", dtypes.gamestate_player_dtype()),
        *ports("h", HIT),
        # Only Fountain has two moving side platforms. The same bytes
        # carry Randall on Yoshi's Story or one live floor height per port
        # on the extra Versus stages in singles.
        (("cloud_x", "left"), "<f4"),
        (("cloud_y", "right"), "<f4"),
        ("frame", "<i4"),
        ("done", "<i4"),
        *ports("trigger", "u1"),
        *ports("since_trigger", "u1"),
        ("stage_id", "u1"),
        ("stadium_phase", "u1"),
        ("stadium_type", "u1"),
        ("status", "u1"),
    ])


# Format 2 adds the two Slippi landing outcomes to the high bits of
# the status byte. Readers of recorded live hashes must use the format
# that was captured, including on the editable startup preview.
SAMPLE_FORMAT = 2
SAMPLE = sample_dtype(2)
PTR, INT = ct.c_void_p, ct.c_int
lib = ct.CDLL(os.environ.get("TAS_ENGINE", str(HERE / "engine.so")))
lib.initial_floors.argtypes = [PTR, PTR, PTR]
lib.initial_floors.restype = None
lib.advance.argtypes = [PTR, INT, PTR, PTR, PTR, PTR, INT, PTR]
SCRIPT = np.dtype(
    [("seed", "<u4"), ("style", "<i2"), ("attack", "<i2"), ("objective", "<i2"), ("delay", "<i2")]
)
lib.create_workers.argtypes = [PTR, INT, PTR]
lib.create_workers.restype = PTR
lib.destroy_workers.argtypes = [PTR, INT]
lib.destroy_workers.restype = None
ITEM = dtypes.item_dtype()
lib.roll_observed.argtypes = [PTR, PTR, INT, INT, INT, PTR, PTR, PTR, PTR, INT, INT, INT, PTR, INT,
                     PTR, INT, ct.c_int64, PTR, INT]
if lib.item_bytes() != ITEM.itemsize:
    raise RuntimeError("Unexpected simulator item layout")
if lib.sample_bytes() != SAMPLE.itemsize or any(
    lib.multi_bytes() != sample_dtype(n).itemsize for n in (3, 4)
):
    raise RuntimeError("Engine and simulator observations have different layouts")


@dataclass(frozen=True)
class Match:
    seed: int
    stage: str = "FOUNTAIN_OF_DREAMS"
    chars: tuple = (2, 18)
    colors: tuple | None = None
    stocks: int = 4
    stadium_transformations: bool | None = None
    teams: tuple[int, ...] | None = None
    friendly_fire: bool = False

    def __post_init__(self):
        object.__setattr__(self, "chars", tuple(self.chars))
        count = len(self.chars)
        if not 2 <= count <= 4:
            raise ValueError("A match needs two to four players")
        from roster import costumes
        defaults = costumes(self.chars)
        object.__setattr__(self, "colors", defaults if self.colors is None else tuple(self.colors))
        if len(self.colors) != count:
            raise ValueError("Supply one costume per player")
        if self.teams is not None:
            object.__setattr__(self, "teams", tuple(self.teams))
            if len(self.teams) != count or any(t not in (0, 1, 2) for t in self.teams):
                raise ValueError("Supply one team ID (0, 1 or 2) per player")
        elif self.friendly_fire:
            raise ValueError("Friendly fire requires teams")
        stadium = self.stage == "POKEMON_STADIUM"
        if self.stadium_transformations is None:
            object.__setattr__(self, "stadium_transformations", stadium)
        elif self.stadium_transformations and not stadium:
            raise ValueError("Transformations require Pokémon Stadium")

    def archive_fields(self):
        return dict(seed=self.seed, match=json.dumps(asdict(self)))

    @classmethod
    def from_archive(cls, record):
        if "match" in record:
            return cls(**json.loads(str(record["match"])))
        # Before stage selection, every showmatch archive was on Fountain.
        return cls(int(record["seed"]))

    def config(self):
        return sim.MatchConfig(
            stage=sim.Stage[self.stage],
            players=tuple(
                sim.PlayerConfig(c, costume=self.colors[i],
                                 team_id=None if self.teams is None else self.teams[i])
                for i, c in enumerate(self.chars)
            ),
            is_teams=self.teams is not None,
            friendly_fire=self.friendly_fire,
            seed=self.seed,
            stocks=self.stocks,
            max_frame=28677,
            ucf_cardinals_1_0_enabled=False,
            stadium_transformations=self.stadium_transformations,
            playback_spawn=True,
        )


def blank(*shape):
    return np.zeros((*shape, 4), dtype=PAD).view(np.recarray)


def check_tape(data, ndim):
    if data.dtype != PAD or data.ndim != ndim or data.shape[-1] != 4:
        raise ValueError("Expected a raw four-port input array")
    if not data.flags.c_contiguous:
        raise ValueError("Expected contiguous input rows")


@dataclass(frozen=True, eq=False)
class Checkpoint:
    owner: object
    state: np.ndarray
    last: np.recarray


def _close_workers(workers, threads, envs):
    # Page tracking must end before any worker's environment is released.
    lib.destroy_workers(workers, threads)
    for g in reversed(envs):
        g.close()


class Engine:
    """The main match stays at a checkpoint while workers test candidate tapes."""

    def __init__(self, match, threads=16):
        if not 1 <= threads <= 64:
            raise ValueError("Use 1 to 64 workers")
        self.match = match
        self.threads = threads
        self.launch_di = False  # Applies to proposal scripts only.
        self.envs = []
        config = match.config()
        self.num_players = len(config.players)
        self.sample = sample_dtype(self.num_players)

        def env():
            g = sim.EnvBatch(1, length=2, num_players=self.num_players, action_format="raw",
                             ucf_cardinals_1_0_enabled=False)
            self.envs.append(g)
            g.configure_matches([config])
            g.reset_all()
            return g

        self.main = env()
        self.hits = self.main.record_damage_hits()
        if self.hits.dtype != HIT:
            raise RuntimeError("Simulator damage record differs")
        batches = (PTR * threads)(*(env()._handle.value for _ in range(threads)))
        from capsules import reader

        self._observe = reader().tas_observe if self.num_players == 2 else None
        self.workers = lib.create_workers(batches, threads, self._observe)
        if not self.workers:
            raise RuntimeError("Could not initialize search workers")
        self.close = weakref.finalize(self, _close_workers, self.workers, threads, self.envs)
        self.attempts = self.steps = self.replayed = 0
        self.batches = self.roll_ns = 0
        self.scheduler = None
        self._remember_start()

    def reset(self):
        # Rewinding to -123 leaves every local branch in the same arena.
        # A full reset would invalidate all of them, including other stocks.
        if self._start is not None:
            self.rollback(self._start)
            self.hits.fill(0)
            return
        self.main.reset_all()
        self._remember_start()

    def _remember_start(self):
        self.last = np.zeros(1, dtype=self.sample).view(np.recarray)
        cur = self.main.current_frame[0]
        self.last.since_trigger[:] = 255
        for slot in cur["slots"][:self.num_players]:
            self.last.p[0, slot["source_player"]] = slot
        self.last.frame[0] = cur["frame_id"]
        self.last.stage_id[0] = cur["stage_id"]
        self.last.stadium_phase[0] = cur["stage"]["stadium_phase"]
        self.last.stadium_type[0] = cur["stage"]["stadium_type"]
        for side in ["left", "right"]:
            self.last[side][0] = cur["stage"]["fod_platforms"][side]
        if cur["stage_id"] == sim.Stage.YOSHIS_STORY and cur["stage"]["randall"]["exists"]:
            self.last.cloud_x[0] = cur["stage"]["randall"]["x"]
            self.last.cloud_y[0] = cur["stage"]["randall"]["y"]
        if self.num_players == 2:
            lib.initial_floors(self.main._handle, self._observe, self.last.ctypes.data)
        self._owner = object()
        self._start = self.checkpoint()

    @property
    def now(self):
        return self.last[0]

    def save(self):
        return self.main.save(0), self.last.copy()

    def restore(self, snap):
        buf, obs = snap
        if obs.shape != (1,) or obs.dtype != self.sample:
            raise ValueError("Mismatched player count in saved match")
        self.main.restore(0, buf)
        self.last = obs.copy()
        if self.num_players == 2:
            lib.initial_floors(self.main._handle, self._observe, self.last.ctypes.data)
        self._owner = object()
        self._start = None

    def checkpoint(self):
        """Fast local snapshot. save/restore remain available for portable states."""
        return Checkpoint(self._owner, self.main.checkpoint(0), self.last.copy())

    def owns(self, checkpoint):
        return checkpoint is not None and checkpoint.owner is self._owner

    def rollback(self, checkpoint):
        if not self.owns(checkpoint):
            raise ValueError("Checkpoint no longer belongs to this match")
        self.main.rollback(0, checkpoint.state)
        self.last = checkpoint.last.copy()

    def advance(self, rows):
        data = np.ascontiguousarray(rows)
        check_tape(data, 2)
        n = len(data)
        if n and self.now.done:
            raise RuntimeError("Already at end of match")
        out = np.empty(n, dtype=self.sample).view(np.recarray)
        used = lib.advance(
            self.main._handle,
            n,
            data.ctypes.data,
            out.ctypes.data,
            self.hits.ctypes.data,
            self.last.ctypes.data,
            self.num_players,
            self._observe,
        )
        if used < 0:
            raise RuntimeError("Could not advance the main match")
        if used:
            if self.now.frame + used != out.frame[used - 1]:
                raise RuntimeError("Frame discontinuity after restoring match")
            self.last = out[used - 1 : used].copy()
            self.replayed += used
        return out[:used]

    def restart(self, tape, until=None):
        self.reset()
        return self.advance(tape[: None if until is None else until + 123])

    def run(self, data, stop=0, skip=0, motion=False, scripts=None, *, follow=None, partners=False):
        """Simulate n x t. stop=1 stops at first new contact, skip=-1 only saves the end.

        Optional arrays follow (observations, counts) in keyword order.
        follow=(None, -1) pins the first visible spawn of any type. partners
        reports both follower slots. Neither array is valid past counts.
        """
        check_tape(data, 3)
        n, length = data.shape[:2]
        if skip < 0:
            skip += length
        if n < 1 or not 0 <= skip < length or self.now.done:
            raise ValueError("Expected candidates of positive length in a live game")
        threads = min(self.threads, 1 + (n - 1) // 12)
        if self.scheduler:
            self.scheduler.gate(self.steps,n*length)
        started = time.perf_counter_ns()
        if self.num_players != 2 and (motion or scripts is not None):
            raise ValueError("Two-player proposal scripts require a two-player match")
        out = np.empty((n, length - skip), dtype=self.sample).view(np.recarray)
        flight = None
        kind, spawn = 0, -1
        followers = None
        if partners:
            if self.num_players != 2:
                raise ValueError("Batched follower traces require a singles match")
            followers = np.empty((*out.shape, 2), dtype=dtypes.gamestate_player_dtype()).view(np.recarray)
        if follow is not None:
            kind, spawn = follow
            if kind is None:
                kind = -1
            elif not 0 <= kind <= 65535:
                raise ValueError("Invalid item type")
            if self.num_players != 2 or not -1 <= spawn < 2**32:
                raise ValueError("Tracking a projectile requires singles, item type and spawn ID")
            flight = np.empty(out.shape, dtype=ITEM).view(np.recarray)
        counts = np.empty(n, dtype=np.int32)
        if scripts is not None:
            if scripts.shape != (n, 2) or scripts.dtype != SCRIPT or not scripts.flags.c_contiguous:
                raise ValueError("Expected two scripts per simulation")
        if (motion or scripts is not None) and not data.flags.writeable:
            raise ValueError("Simulated controller proposals must be writable")
        if lib.roll_observed(
            self.main._handle,
            self.workers,
            threads,
            n,
            length,
            self.last.ctypes.data,
            data.ctypes.data,
            out.ctypes.data,
            counts.ctypes.data,
            stop,
            skip,
            motion,
            None if scripts is None else scripts.ctypes.data,
            self.num_players,
            None if flight is None else flight.ctypes.data,
            int(kind), int(spawn),
            None if followers is None else followers.ctypes.data,
            self.launch_di,
        ):
            raise RuntimeError("Candidate simulation failed")
        elapsed=time.perf_counter_ns() - started
        if self.scheduler:
            self.scheduler.observe(elapsed)
        self.roll_ns += elapsed
        self.batches += 1
        self.attempts += n
        self.steps += int(counts.sum())
        return (out, counts) + tuple(part for part in (flight, followers) if part is not None)

    def rates(self, seconds):
        """End-to-end search rates and time in the parallel candidate batches."""
        return dict(
            workers=self.threads,
            batches=self.batches,
            rollout_s=round(self.roll_ns / 1e9, 6),
            replayed_frames=self.replayed,
            frames_per_line=round(self.steps / self.attempts, 3) if self.attempts else 0,
            frames_per_s=round(self.steps / seconds) if seconds else 0,
            lines_per_s=round(self.attempts / seconds) if seconds else 0,
            rollout_frames_per_s=round(self.steps * 1e9 / self.roll_ns) if self.roll_ns else 0,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def portable(pads):
    """Remove the UCF version ambiguity for near-cardinal rim inputs.

    (80, 3) is clamped and truncated to (79, 0) by the ordinary controller
    gate. Some playback builds subsequently restore the original 80 using
    the raw stick. Send (79, 0) explicitly so the two agree.
    """
    for x, y in [("main_x", "main_y"), ("c_x", "c_y")]:
        length2 = pads[x].astype(np.int32) ** 2 + pads[y].astype(np.int32) ** 2
        outside = length2 > 6480
        if outside.any():
            scale = 80 / np.sqrt(length2[outside])
            pads[x][outside] = np.trunc(pads[x][outside] * scale)
            pads[y][outside] = np.trunc(pads[y][outside] * scale)
    for x, y in [("main_x", "main_y"), ("main_y", "main_x"), ("c_x", "c_y"), ("c_y", "c_x")]:
        snap = (np.abs(pads[x]) == 80) & (np.abs(pads[y]) <= 6) & (pads[y] != 0)
        if snap.any():
            pads[x][snap] = np.sign(pads[x][snap]) * 79
            pads[y][snap] = 0
    return pads
