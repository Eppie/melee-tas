"""A bounded, immutable controller stream with a separately timed display.

Only finalized chunks cross the process boundary. A verified draft on the
producer can replace the editable tail, never the already published prefix.
"""

from collections import deque
from contextlib import contextmanager
import os
import hashlib
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
from arena import Engine, SAMPLE_FORMAT, blank, check_tape

NS = 1_000_000_000
HZ = 60


def cpu_sets(threads):
    """Leave whole physical cores available for Melee and presentation.

    Use the invoking job's allowed CPU mask. Leave it alone on a smaller
    or unfamiliar machine.
    """
    if not hasattr(os, "sched_getaffinity"):
        return (), ()
    allowed = os.sched_getaffinity(0)
    cores = set()
    try:
        for cpu in allowed:
            path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            ids = set()
            for component in path.read_text().strip().split(","):
                start, _, end = component.partition("-")
                ids.update(range(int(start), int(end or start) + 1))
            if cpu not in ids:
                return (), ()
            cores.add(tuple(sorted(ids & allowed)))
    except (OSError, ValueError):
        return (), ()
    if len(cores) < 10:
        return (), ()
    count = min(4, len(cores) // 4)
    graphics = {cpu for core in sorted(cores)[-count:] for cpu in core}
    search = allowed - graphics
    if len(search) < threads:
        return (), ()
    return tuple(sorted(search)), tuple(sorted(graphics))


@contextmanager
def separate(viewer, threads):
    search, graphics = cpu_sets(threads) if viewer else ((), ())
    if not search:
        yield ()
        return
    original = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, search)
        yield graphics
    finally:
        os.sched_setaffinity(0, original)


def clock():
    return time.perf_counter_ns()


def due(origin, row):
    return origin + (int(row) * NS + HZ // 2) // HZ


def summary(batches, display, origin, start, target, body_hash, screens=None):
    count = len(display)
    times = np.array([due(origin, k) for k in range(count)], dtype=np.int64)
    delivery = np.empty(count, np.int64)
    sent = np.empty_like(delivery)
    finished = np.empty_like(delivery)
    intervals = []
    for idx, n, available, out, arrived, verified in batches:
        sl = slice(idx, idx + n)
        delivery[sl] = arrived
        sent[sl] = out
        finished[sl] = available
        intervals.append(
            dict(
                first_frame=idx - 122,
                count=n,
                verified_through=verified - 123,
                lookahead=verified - idx - n,
                made_ms=round((available - origin) / 1e6, 4),
                sent_ms=round((out - origin) / 1e6, 4),
                arrival_ms=round((arrived - origin) / 1e6, 4),
                spare_ms=round((times[idx] - arrived) / 1e6, 4),
                misses=int((times[sl] < arrived).sum()),
            )
        )
    # Keep deadlines on the original presentation clock even if an
    # earlier operating system stall let production catch up.
    shown = np.asarray(display, dtype=np.int64)
    lag = (shown - times) * 1e-6
    queued = np.searchsorted(delivery, times, side="right") - np.arange(count)
    # A legal game necessarily drains to zero. Exclude only that drain.
    pending = times < delivery[-1]
    minimum = int(queued[pending].min(initial=count))
    return dict(
        frames=count,
        observations=body_hash,
        sample_format=SAMPLE_FORMAT,
        buffer_frames=target,
        startup=round((origin - start) * 1e-9, 5),
        available_at_start=int(queued[0]),
        minimum_queued_frames=minimum,
        produced_late=int((finished > times).sum()),
        sent_late=int((sent > times).sum()),
        received_late=int((delivery > times).sum()),
        starved=int((queued <= 0).sum()),
        played_over_one_frame_late=int((lag > 1000 / HZ).sum()),
        worst_playback_ms=round(float(lag.max(initial=0)), 4),
        p99_playback_ms=round(float(np.percentile(lag, 99)), 4),
        visible_gaps=int((np.diff(shown) > 2 * NS / HZ).sum()),
        seconds=round(float(shown[-1] - origin) * 1e-9, 5),
        batches=intervals,
        render=screens,
    )


def consume(match, pipe, origin_value, played_value, target, start, folder, viewer, graphics=(), focus=None):
    playback = None
    output = Path(folder)
    try:
        if graphics:
            os.sched_setaffinity(0, graphics)
        with Engine(match, 1) as e:
            fifo = deque()
            got = played = 0
            final = False
            stamps = []
            presented = []
            origin = None
            state = hashlib.sha256()
            inputs = hashlib.sha256()
            pipe.send(("ready", None))
            while True:
                need = not fifo or (origin is None and got < target)
                while not final and (need or pipe.poll()):
                    msg = pipe.recv()
                    if msg is None:
                        final = True
                        break
                    if msg[0] == "abort":
                        return
                    first, produced, sent, verified, tape = msg
                    if got != first or len(tape) == 0:
                        raise RuntimeError(f"Discontinuous stream at row {got}")
                    arrived = clock()
                    stamps.append((got, len(tape), produced, sent, arrived, verified))
                    got += len(tape)
                    fifo.append(tape)
                    # Boot the spectator on a real prefix while the first
                    # stock is being searched. The picture queue stops it
                    # before it reaches the end of the growing replay.
                    if viewer and playback is None and got >= 48:
                        from screen import Player

                        playback = Player(
                            output / "dolphin", output / "live.slp", target, available=got, focus=focus
                        )
                    need = not fifo or (origin is None and got < target)
                if final and not fifo:
                    break
                if playback is not None:
                    playback.screens.allow(got, played, final)
                if origin is None:
                    if viewer and playback is None:
                        from screen import Player

                        playback = Player(output / "dolphin", output / "live.slp", target, focus=focus)
                    if playback is not None and not playback.ready():
                        if clock() - start > 180 * NS:
                            raise TimeoutError("Dolphin started but could not render the first buffer")
                        time.sleep(0.005)
                        continue
                    origin = clock()
                    origin_value.value = origin
                stamp = due(origin, played)
                remaining = stamp - clock()
                if remaining > 0:
                    time.sleep(remaining / NS)
                pad = fifo[0][:1]
                obs = e.advance(pad)
                if len(obs) != 1 or int(obs.frame[0]) != played - 122:
                    raise RuntimeError(f"Consumer discontinuity at controller row {played}")
                state.update(obs.tobytes())
                inputs.update(pad.tobytes())
                if playback:
                    playback.next(played)
                presented.append(clock())
                played += 1
                played_value.value = played
                if len(fifo[0]) == 1:
                    fifo.popleft()
                else:
                    fifo[0] = fifo[0][1:]
            if not played:
                raise ValueError("An empty game cannot be broadcast")
            # Preserve the raw timing evidence even on a failed decoder check.
            np.savez_compressed(
                output / "playback.npz",
                start=start,
                origin=origin,
                shown_ns=np.array(presented, np.int64),
                commits=np.array(stamps, np.int64),
            )
            if playback:
                playback.screens.allow(got, played, True)
            render = playback.finish(played) if playback else None
            if playback:
                playback.close()
                playback = None
            report = summary(stamps, presented, origin, start, target, state.hexdigest(), render)
            report["viewer_cpus"] = list(graphics)
            report["inputs"] = inputs.hexdigest()
            pipe.send(("result", report))
    except BaseException:
        try:
            pipe.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if playback:
            playback.close()
        pipe.close()


class FallBack(Exception):
    """Internal signal unwinding optional search to an already tested draft."""


class Broadcast:
    def __init__(
        self,
        match,
        folder,
        *,
        seconds=8,
        editable=180,
        chunk=24,
        viewer=False,
        follow=False,
        start=None,
        work_per_second=2_000_000,
        graphics=(),
    ):
        if not 15 <= chunk <= 30 or editable < 0 or seconds < 0:
            raise ValueError("Invalid buffer or chunk length")
        if follow and not viewer:
            raise ValueError("Camera correction requires the viewer")
        if viewer and seconds < 2:
            raise ValueError("Dolphin needs at least two seconds of committed inputs")
        self.start = clock() if start is None else start
        self.match = match
        self.folder = Path(folder)
        self.target = max(1, round(seconds * HZ))
        self.editable = editable
        self.chunk = chunk
        self.viewer = viewer
        self.work_per_second = work_per_second
        self.work_start = None
        self.capacity = float(work_per_second)
        self.recent_speed = []
        self.fallback_start = None
        self.fallback_ns = 0
        self.broadcast = None
        self.firm = blank(0)
        self.draft = None
        self.written = 0
        self.available = 0
        self.margin = 1.5 + (min(224, self.target // 2) + 24) / HZ if viewer else 1.5
        self.decisions = []
        self.fallbacks = 0
        self.emergency = 0
        self.issued = []
        self.end = False
        self.on_time = deque(maxlen=1000)
        self.latency = deque(maxlen=128)
        self.p99 = 0.015
        self.send_p99 = 0.015
        self.first_sent = 0
        self.startup_preview = None
        self.proc = None
        self.last_steps = 0
        self.latest_solved = 0
        self.runtime = 0
        self.started_draft = False
        self.revisions = 0
        self.prefix_drops = 0
        self.reduced = []
        self.speed_level = 0
        self.closed = False
        focus = self.folder / "dolphin/focus.bin" if follow else None
        if viewer:
            from screen import build
            from theater import GrowingReplay

            build()
            (self.folder / "dolphin").mkdir(exist_ok=True)
            self.broadcast = GrowingReplay(match, self.folder / "live.slp", focus=focus)
        ctx = mp.get_context("spawn")
        self.origin = ctx.RawValue("q", 0)
        self.played = ctx.RawValue("q", 0)
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(
            target=consume,
            args=(
                match,
                child,
                self.origin,
                self.played,
                self.target,
                self.start,
                self.folder,
                viewer,
                graphics,
                focus,
            ),
        )
        self.proc.start()
        child.close()
        try:
            self.read("ready", 45)
        except BaseException:
            self.close()
            raise

    def read(self, kind, timeout):
        if not self.conn.poll(timeout):
            raise TimeoutError(f"No {kind} from 60 Hz consumer")
        key, body = self.conn.recv()
        if key == "error":
            raise RuntimeError("60 Hz consumer failed\n" + body)
        if key != kind:
            raise RuntimeError(f"Unexpected response {key}")
        return body

    def buffer_goal(self):
        # Keep producing against the original clock if display stalls.
        # A late SDL call must not throttle the input pipe too.
        played = self.played.value
        if self.origin.value:
            played = max(played, (clock() - self.origin.value) * HZ // NS)
        return self.target + played

    def ahead(self):
        if not self.origin.value:
            return float("inf")
        return (due(self.origin.value, self.written) - clock()) / NS

    def emit(self, until, *, final=False, urgent=False):
        if until > len(self.firm) or until < self.written:
            raise RuntimeError("Invalid publication boundary")
        if until == self.written:
            return
        while self.written < until:
            count = min(until - self.written, self.chunk)
            if count < self.chunk and not (final or urgent or until == self.target):
                break
            if not self.proc.is_alive() or self.conn.poll():
                self.read("running", 1)
            start = clock()
            data = self.firm[self.written : self.written + count].copy()
            if self.broadcast:
                self.broadcast.append(data)
            sent = clock()
            if not self.first_sent:
                self.first_sent = sent
            self.conn.send((self.written, self.available, sent, self.latest_solved, data))
            self.issued.append(data)
            self.written += len(data)
            self.latency.append((clock() - start) / NS)
        if self.latency:
            self.send_p99 = float(np.quantile(self.latency, 0.99))

    def pump(self, *, final=False, urgent=False):
        """Publish through the safe frontier. Outside urgent mode retain
        a verified tail and replenish the viewer a chunk at a time.
        """
        if final:
            safe = len(self.firm)
        else:
            safe = min(len(self.firm), self.latest_solved - (0 if urgent else self.editable))
            target = self.buffer_goal()
            safe = min(target, safe)
        self.emit(max(self.written, safe), final=final, urgent=urgent)

    def prime(self, opening):
        """Publish only the already simulated countdown, in full chunks.

        Earlier rows belong to the root of every branch. Never commit a
        placeholder input or advance the presentation origin here.
        """
        if not self.viewer:
            return
        if self.written or len(self.firm) or self.end or self.draft is not None:
            raise ValueError("Playback already has a prefix")
        check_tape(opening, 2)
        count = min(len(opening), 78, self.target) // self.chunk * self.chunk
        if count < 48:
            return
        self.firm = opening[:count].copy()
        self.available = clock()
        self.latest_solved = len(opening)
        self.emit(count)

    def accept(self, tape, *, final=False):
        check_tape(tape, 2)
        if self.end:
            raise ValueError("Cannot revise a completed game")
        if not self.compatible(tape):
            raise ValueError("A branch would rewrite a committed controller row")
        self.firm = tape.copy()
        self.available = clock()
        if self.fallback_start is not None:
            self.fallback_ns += self.available - self.fallback_start
            self.fallback_start = None
        self.latest_solved = len(self.firm)
        self.draft = None
        self.end = final
        self.started_draft = False
        self.speed_level = 0
        self.pump(final=final)
        if final:
            self.conn.send(None)

    def preview_needed(self):
        """After a short first stock the queue can be one hit short of
        the editable horizon. The stock itself is already accepted.
        """
        if self.draft is None and self.written < self.target <= len(self.firm) and not self.end:
            return self.target + self.editable
        return 0

    def preview(self, tape, trace):
        """Unlock the initial queue with a replayed branch beyond it.

        The branch can still be replaced in full from the end of the
        accepted stock. A preview never counts as a complete fallback.
        """
        needed = self.preview_needed()
        check_tape(tape, 2)
        if not needed or len(tape) < needed or len(tape) != len(trace):
            raise ValueError("Invalid startup lookahead")
        if not np.array_equal(tape[: len(self.firm)], self.firm):
            raise ValueError("Preview would revise the accepted stock")
        self.startup_preview = (
            len(self.firm), tape.copy(), hashlib.sha256(trace.tobytes()).hexdigest()
        )
        self.latest_solved = len(tape)
        self.available = clock()
        self.pump()
        if self.written != self.target:
            raise RuntimeError("Preview committed the wrong number of rows")

    def reserve(self, tape):
        if not np.array_equal(tape[: len(self.firm)], self.firm):
            raise ValueError("Fallback must extend the same accepted match")
        if self.draft is not None and not np.array_equal(self.draft, tape):
            self.revisions += 1
        self.draft = tape.copy()
        self.latest_solved = len(tape)
        self.pump()
        # A verified first draft can start playback while the director
        # is still considering edits. Publish only a prefix of the draft
        # and pin the next search to a descendant of that prefix.
        if not self.started_draft:
            frontier = min(len(tape) - self.editable, self.buffer_goal())
            if (
                frontier >= self.target
                and frontier > len(self.firm)
                and frontier >= self.written + self.chunk
            ):
                self.firm = self.draft
                self.available = clock()
                self.emit(frontier)
                self.firm = self.firm[: self.written].copy()
                self.started_draft = True

    def compatible(self, tape):
        return len(tape) >= self.written and np.array_equal(
            tape[: self.written], self.firm[: self.written]
        )

    def anchor(self, parent, option):
        """The first contact at or beyond the immutable row."""
        if self.written <= parent.frame + 123:
            return parent
        while option.parent is not None and option.parent.frame + 123 >= self.written:
            option = option.parent
        return option

    def observe(self, ns):
        self.on_time.append(ns / NS)
        self.runtime += 1
        if self.runtime % 48 == 0:
            self.p99 = max(0.003, float(np.quantile(self.on_time, 0.99)))

    def pressure(self):
        """Conserve work during the first pass, before a draft exists.

        Include accepted but unsent inputs in the reserve. An editable
        second pass already has a complete fallback and uses gate instead.
        """
        if not self.origin.value or self.draft is not None:
            return 0
        seconds = self.ahead() + max(0, len(self.firm) - self.written) / HZ
        guard = self.p99 + self.send_p99 + 0.12
        # A decoder can keep running briefly on its picture queue. Refill
        # it well before it reaches the last few controller rows.
        slack = seconds - guard - (0.9 if self.viewer else 0.0)
        level = 2 if slack < 1.85 else 1 if slack < 3.7 else 0
        if level > self.speed_level:
            self.speed_level = level
            self.reduced.append(
                dict(
                    level=level,
                    committed=self.written,
                    accepted=len(self.firm),
                    seconds=round(seconds, 4),
                    frames=self.last_steps,
                )
            )
        return self.speed_level

    def gate(self, steps, rows=0):
        if self.end:
            return
        # A follower, projectiles or a slower CPU can make the nominal
        # candidate-frame allowance unsustainable. Measure total progress
        # including ranking, copying and probes outside the native worker.
        stamp = clock()
        if self.work_start is None:
            self.work_start = stamp
        elapsed = (stamp - self.work_start) / NS
        if elapsed >= 2.0 and (not self.recent_speed or elapsed > self.recent_speed[-1][0] + 0.75):
            observed = steps / elapsed
            self.capacity = min(self.work_per_second, 0.84 * observed)
            self.recent_speed.append([round(elapsed, 4), steps, round(self.capacity)])
        # Bound even unusually large batches by the recent throughput.
        guard = max(self.p99, rows / max(1.0, min(1_600_000, self.capacity))) + self.send_p99 + 0.12
        now = self.ahead()
        if len(self.firm) > self.written and self.buffer_goal() >= self.written + self.chunk:
            self.pump()
            now = self.ahead()
        if now < guard + self.margin and len(self.firm) > self.written:
            self.emergency += 1
            self.pump(urgent=True)
            now = self.ahead()
        self.last_steps = steps
        if self.draft is not None:
            # Use spare computation for another draft only while the
            # previous one can be sent comfortably before its deadline.
            sustained = steps + rows > self.capacity * (len(self.draft) / HZ)
            if now < guard + self.margin or sustained:
                self.decisions.append(
                    dict(
                        played=self.played.value,
                        committed=self.written,
                        verified=self.latest_solved,
                        frames=steps,
                        cap=round(self.capacity),
                        reason="work cap" if sustained else "playback deadline",
                        p99_ms=round(self.p99 * 1000, 4),
                        send_ms=round(self.send_p99 * 1000, 4),
                    )
                )
                self.fallbacks += 1
                self.fallback_start = clock()
                raise FallBack()

    def finish(self, trace):
        if not self.end:
            raise RuntimeError("Missing final commit")
        expected = np.concatenate(self.issued, axis=0)
        report = self.read("result", max(60, len(trace) / HZ + 60))
        self.proc.join(8)
        if not (
            report["frames"] == len(trace) == len(expected)
            and np.array_equal(self.firm, expected)
            and hashlib.sha256(expected.tobytes()).hexdigest() == report["inputs"]
            and hashlib.sha256(trace.tobytes()).hexdigest() == report["observations"]
        ):
            raise RuntimeError("Delivered match diverged from continuous replay")
        report.update(
            first_commit=round((self.first_sent - self.start) / NS, 5),
            editable=self.editable,
            commit_size=self.chunk,
            revisions=self.revisions,
            incompatible=self.prefix_drops,
            buffer_seconds=self.target / HZ,
            decisions=self.decisions,
            fallbacks=self.fallbacks,
            early_releases=self.emergency,
            reductions=self.reduced,
            fallback_selection_ms=round(self.fallback_ns / 1e6, 4),
            capacity_history=self.recent_speed,
            p99_batch_ms=round(self.p99 * 1000, 4),
            p99_send_ms=round(self.send_p99 * 1000, 4),
            work_per_playback_s=round(self.last_steps * HZ / len(trace)),
        )
        if self.startup_preview is not None:
            firm, tape, observations = self.startup_preview
            np.save(self.folder / "startup-preview.npy", tape)
            report["startup_preview"] = {
                "accepted": firm,
                "verified": len(tape),
                "observations": observations,
                "inputs": hashlib.sha256(tape.tobytes()).hexdigest(),
            }
        if self.broadcast:
            import publish

            live = self.folder / "live.slp"
            publish.check_inputs(self.match, expected, live)
            master = self.folder / "as-seen.slp"
            subprocess.run(
                [
                    "python3",
                    "-B",
                    "master.py",
                    str(live.resolve()),
                    str((self.folder / "dolphin").resolve()),
                    str(master.resolve()),
                ],
                cwd=publish.UTIL,
                check=True,
            )
            publish.check_inputs(self.match, expected, master)
            report["render"]["native_check"] = publish.compare_states(live, master)
            import audit

            checks = audit.report(master)
            publish.clean(checks)
            report["render"]["native_lcancel"] = checks["lcancel"]
            report["render"]["replay_hash"] = audit.digest(master)
            report["render"]["replay"] = master.name
        return report

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.proc is not None:
            if self.proc.is_alive():
                try:
                    self.conn.send(("abort",))
                except (BrokenPipeError, EOFError):
                    pass
                self.proc.join(6)
                if self.proc.is_alive():
                    self.proc.terminate()
                    self.proc.join()
            self.conn.close()
        if self.broadcast:
            self.broadcast.close()
