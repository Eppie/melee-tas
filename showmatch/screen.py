"""Present frames from Dolphin's private 60 Hz playback build."""

import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import sight

from theater import Screens, Spectator, HERE


def build():
    binary = HERE / ".viewer/spectate"
    script = HERE.parent / "viewer/camera_build.py"
    sources = [script, HERE / "screen_sink.hpp", script.parent / "camera.h", HERE / "camera/follow.hpp"]
    if not binary.exists() or any(f.stat().st_mtime > binary.stat().st_mtime for f in sources):
        subprocess.run([sys.executable, "-B", str(script), "--stream", str(binary.parent)], check=True)
    return binary


class SoundSpec(ct.Structure):
    _fields_ = [
        ("freq", ct.c_int),
        ("format", ct.c_uint16),
        ("channels", ct.c_uint8),
        ("silence", ct.c_uint8),
        ("samples", ct.c_uint16),
        ("padding", ct.c_uint16),
        ("size", ct.c_uint32),
        ("callback", ct.c_void_p),
        ("userdata", ct.c_void_p),
    ]


class Window:
    """An ordinary SDL2 surface. Use an actual X server even in the
    virtual-display benchmark, with the same texture copies as on desktop.
    """

    def __init__(self, w, h, title="Melee   •   TAS Showmatch"):
        self.virtual = not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
        self.xvfb = None
        self.sound = 0
        self.sdl = ct.CDLL("libSDL2-2.0.so.0")
        lib = self.sdl
        ptr = ct.c_void_p
        i = ct.c_int

        def declare(name, result, *args):
            fn = getattr(lib, "SDL_" + name)
            fn.argtypes = args
            fn.restype = result

        declare("GetError", ct.c_char_p)
        declare("Init", i, ct.c_uint32)
        declare("InitSubSystem", i, ct.c_uint32)
        declare("CreateWindow", ptr, ct.c_char_p, i, i, i, i, i)
        declare("CreateRenderer", ptr, ptr, i, i)
        declare("CreateTexture", ptr, ptr, ct.c_uint32, i, i, i)
        declare("UpdateTexture", i, ptr, ptr, ptr, i)
        declare("RenderCopy", i, ptr, ptr, ptr, ptr)
        declare("RenderPresent", None, ptr)
        declare("PollEvent", i, ptr)
        declare("DestroyTexture", None, ptr)
        declare("DestroyRenderer", None, ptr)
        declare("DestroyWindow", None, ptr)
        declare("Quit", None)
        declare("OpenAudioDevice", ct.c_uint32, ptr, i, ptr, ptr, i)
        declare("QueueAudio", i, ct.c_uint32, ptr, ct.c_uint32)
        declare("PauseAudioDevice", None, ct.c_uint32, i)
        declare("CloseAudioDevice", None, ct.c_uint32)
        if self.virtual:
            # On WSLg the X11 directory can be read-only. An explicit
            # display number also allows the Linux abstract socket transport.
            for n in range(4):
                display = f":{200 + os.getpid() % 2000 + n}"
                self.xvfb = subprocess.Popen(
                    ["Xvfb", display, "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
                    stderr=subprocess.DEVNULL,
                )
                deadline = time.monotonic() + 3
                while self.xvfb.poll() is None and time.monotonic() < deadline:
                    probe = subprocess.run(
                        ["xdpyinfo", "-display", display],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    if not probe.returncode and self.xvfb.poll() is None:
                        break
                    time.sleep(0.04)
                else:
                    if self.xvfb.poll() is None:
                        self.xvfb.terminate()
                        self.xvfb.wait(2)
                    continue
                break
            else:
                raise RuntimeError("Could not start a virtual display")
            os.environ["DISPLAY"] = display
            os.environ["SDL_AUDIODRIVER"] = "dummy"
        self.window = self.renderer = self.texture = None
        try:
            self._check(lib.SDL_Init(32))
            self.window = lib.SDL_CreateWindow(title.encode(), 0x2FFF0000, 0x2FFF0000, 800, 600, 4)
            if not self.window:
                self._check(-1)
            self.renderer = lib.SDL_CreateRenderer(self.window, -1, 1)
            if not self.renderer:
                self._check(-1)
            # Little-endian RGBA32 is SDL_PIXELFORMAT_ABGR8888.
            self.texture = lib.SDL_CreateTexture(self.renderer, 0x16762004, 1, w, h)
            if not self.texture:
                self._check(-1)
            self.pitch = w * 4
            self.event = ct.create_string_buffer(64)
            if not lib.SDL_InitSubSystem(16):
                req = SoundSpec(32000, 0x8010, 2, 0, 512)
                self.sound = lib.SDL_OpenAudioDevice(None, 0, ct.byref(req), None, 0)
        except BaseException:
            self.close()
            raise

    def _check(self, code):
        if code < 0:
            raise RuntimeError(self.sdl.SDL_GetError().decode())

    def display(self, pixels):
        lib = self.sdl
        while lib.SDL_PollEvent(ct.byref(self.event)):
            if ct.c_uint32.from_buffer(self.event).value == 0x100:
                raise RuntimeError("Spectator window closed")
        self._check(lib.SDL_UpdateTexture(self.texture, None, pixels, self.pitch))
        self._check(lib.SDL_RenderCopy(self.renderer, self.texture, None, None))
        lib.SDL_RenderPresent(self.renderer)

    def close(self):
        if self.sound:
            self.sdl.SDL_CloseAudioDevice(self.sound)
        if self.texture:
            self.sdl.SDL_DestroyTexture(self.texture)
        if self.renderer:
            self.sdl.SDL_DestroyRenderer(self.renderer)
        if self.window:
            self.sdl.SDL_DestroyWindow(self.window)
        self.sdl.SDL_Quit()
        if self.xvfb:
            self.xvfb.terminate()
            self.xvfb.wait(timeout=4)


class Player:
    def __init__(self, folder, replay, buffer, *, available=None, focus=None):
        self.folder = Path(folder)
        self.focus = None if focus is None else Path(focus)
        self.screens = Screens(slots=min(224, buffer // 2))
        if available is not None:
            self.screens.allow(available, 0, False)
        self.viewer = None
        self.window = None
        self.audio = None
        self.start_frames = min(138, self.screens.slots - 12)
        self.underruns = 0
        self.audio_until = 0
        self.min_ready = self.screens.slots
        self.shots = {}
        try:
            self.viewer = Spectator(
                folder, replay, realtime=False, binary=build(), screens=self.screens, focus=focus
            )
        except BaseException:
            self.close()
            raise

    def check(self):
        if self.viewer.p.poll() is not None or self.screens.state[3]:
            raise RuntimeError(
                "Dolphin spectator failed, check render.log. "
                f"Exit {self.viewer.p.returncode}, unexpected dimensions {self.screens.state[3]}"
            )

    def ready(self, *, present=True):
        self.check()
        if self.screens.produced < self.start_frames + self.screens.skip:
            return False
        if self.audio is None:
            if present:
                self.window = Window(*self.screens.state[6:])
            self.screens.release(self.screens.skip)
            self.audio = open(self.folder / "mix.s32", "rb")
            # The emulator mixes signed 32-bit AX blocks. Anchor the
            # consumer's very first sample to the second camera update.
            clock = np.loadtxt(self.folder / "camera.tsv", max_rows=self.start_frames, usecols=(0, -1))
            self.phase = round(float(np.median(clock[1:, 1] - (clock[1:, 0] - 1) * 32000 / 60)))
            self.queue_audio(4)
        return True

    def queue_audio(self, through):
        if self.window is None or not self.window.sound:
            return
        goal = round(through * 32000 / 60)
        if goal <= self.audio_until:
            return
        data = os.pread(
            self.audio.fileno(), (goal - self.audio_until) * 8, (self.phase + self.audio_until) * 8
        )
        if not data:
            return
        samples = np.clip(np.frombuffer(data, dtype="<i4"), -32768, 32767).astype("<i2")
        lib = self.window.sdl
        self.window._check(lib.SDL_QueueAudio(self.window.sound, samples.ctypes.data, samples.nbytes))
        self.audio_until += samples.size // 2

    def next(self, row):
        index = row + self.screens.skip
        self.check()
        if self.screens.produced <= index:
            self.underruns += 1
            until = time.monotonic() + 10
            while self.screens.produced <= index:
                self.check()
                if time.monotonic() > until:
                    raise RuntimeError(f"No image at frame {row - 122}")
                time.sleep(0.0005)
        self.min_ready = min(self.min_ready, self.screens.produced - index)
        self.sample(row)
        self.window.display(self.screens.sample(index))
        self.screens.release(index + 1)
        if not row and self.window.sound:
            self.window.sdl.SDL_PauseAudioDevice(self.window.sound, 0)
        self.queue_audio(row + 5)

    def sample(self, row):
        if sight.wanted(row):
            self.shots[row] = sight.picture(self.screens, self.screens.skip + row)

    def finish(self, count):
        # The separate playback build runs Melee's end animation too.
        timeout = time.monotonic() + 10
        while True:
            recordings = list((self.folder / "generated").glob("*.slp"))
            if len(recordings) == 1:
                with recordings[0].open("rb") as f:
                    if int.from_bytes(f.read(15)[11:15], "big"):
                        break
            self.check()
            if time.monotonic() > timeout:
                raise RuntimeError("No complete spectator recording")
            self.screens.release(self.screens.produced)
            time.sleep(0.015)
        ticks = np.loadtxt(self.folder / "camera.tsv", max_rows=count + 1, usecols=(0, 1, -1))
        expected = np.arange(count + 1)
        if not np.array_equal(ticks[:, 0], expected) or not np.array_equal(
            ticks[:, 1], np.maximum(expected - 123, 0)
        ):
            raise RuntimeError("Missed or duplicate game update in the camera trace")
        timing = self.viewer.timings()
        if (
            timing["first"] != -123
            or timing["last"] != count - 123
            or timing["skipped"]
            or timing["repeated"]
        ):
            raise RuntimeError(f"Dolphin did not consume the entire tape exactly once: {timing}")
        report = dict(
            display=("Xvfb" if self.window.virtual else "desktop") if self.window else "capture",
            driver=self.viewer.driver,
            samples=sight.save(self.folder / "pictures.npz", self.shots),
            resolution=list(self.screens.state[6:]),
            audio=bool(self.window and self.window.sound),
            pictures=count,
            minimum_picture_buffer=self.min_ready,
            decoder_holds=self.screens.credits[1],
            held_ms=self.screens.credits[2] / 1000.0,
            underruns=self.underruns,
            prerender=self.start_frames,
            decoder=timing,
            audio_clock_p99_ms=round(
                float(
                    np.percentile(abs(ticks[1:, 2] - self.phase - np.arange(count) * 32000 / 60), 99)
                    / 32
                ),
                2,
            ),
        )

        if self.focus is not None:
            plan = self.folder / "focus.plan"
            if self.focus.stat().st_size != (count - 122) * 20:
                raise RuntimeError("Incomplete camera guide")
            report["focus"] = {
                "positions": sight.digest(self.focus),
                "plan": sight.digest(plan),
                "adjusted": len(plan.read_bytes().splitlines()),
            }
        return report

    def close(self):
        self.screens.state[2] = 1
        try:
            if self.viewer:
                self.viewer.close()
            if self.window:
                self.window.close()
            if self.audio:
                self.audio.close()
        finally:
            self.screens.close()
