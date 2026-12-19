import configparser
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

binary = Path(os.environ.get("TAS_DOLPHIN", "dolphin-emu-nogui"))
iso = Path(os.environ["TAS_ISO"])
replay = Path(sys.argv[1]).resolve()
work = Path(sys.argv[2]).resolve()
start, end, scale = map(int, sys.argv[3:6])
resync = bool(int(sys.argv[6])) if len(sys.argv) > 6 else True
audit = bool(int(sys.argv[7])) if len(sys.argv) > 7 else False
work.mkdir()
user = work / "User"
(user / "Slippi").mkdir(parents=True)
(user / "Dump/Frames").mkdir(parents=True)
dest = work / "generated"
dest.mkdir()
(user / "Config").mkdir()
settings = {
    "Dolphin.ini": {
        "Core": dict(
            GFXBackend="OGL" if scale else "Null",
            SlippiEnableSpectator="False",
            SlippiSpectatorLocalPort=str(53000 + os.getpid() % 2500),
            SlippiRegenerateReplays=str(audit),
            SlippiReplayRegenerateDir=str(dest),
            SlippiReplayDir=str(dest),
            SlippiSaveReplays="False",
            SlippiReplayMonthFolders="False",
            EmulationSpeed="0.0",
        ),
        "Movie": dict(DumpFrames=str(bool(scale)), DumpFramesSilent="True"),
        "DSP": dict(DumpAudio=str(bool(scale)), DumpAudioSilent="True", Volume="100"),
        "Interface": dict(UsePanicHandlers="False", OnScreenDisplayMessages="False"),
        "Display": dict(RenderWindowWidth="1440", RenderWindowHeight="1080"),
    },
    "GFX.ini": {
        "Settings": dict(
            EFBScale=str(scale or 1),
            DumpFramesAsImages="True",
            InternalResolutionFrameDumps="True",
            ShowFPS="False",
            AspectRatio="0",
        ),
        "Hardware": dict(VSync="False"),
        "Enhancements": dict(MaxAnisotropy=os.getenv("AF", "0")),
    },
}
for name, sections in settings.items():
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.optionxform = str
    target = user / "Config" / name
    cfg.read(target)
    for key, values in sections.items():
        if key not in cfg:
            cfg[key] = {}
        cfg[key].update(values)
    with target.open("w") as fh:
        cfg.write(fh)
queue = work / "playback.json"
if start == -123:
    args = dict(mode="normal", isRealTimeMode=False, replay=str(replay))
else:
    args = dict(
        mode="queue",
        queue=[dict(path=str(replay), startFrame=start, endFrame=end, gameStation="TAS")],
    )
queue.write_text(json.dumps(dict(**args, shouldResync=resync, commandId=work.name)))
if os.getenv("CINEMA"):
    locked = os.getenv("CINEMA_LOCK") == "1"
    binary = Path(os.environ.get("TAS_CAMERA", "viewer/play-60" if locked else "viewer/play")).resolve()
    if not binary.is_file():
        command = "python3 camera_build.py" + (" --frame-locked" if locked else "")
        raise FileNotFoundError(f"Build {binary.name} with {command}")
cmd = [
    "xvfb-run",
    "-a",
    "-s",
    "-screen 0 1600x1200x24",
    str(binary),
    "-u",
    str(user),
    "-e",
    str(iso),
    "-i",
    str(queue),
]
env = dict(
    os.environ,
    LIBGL_ALWAYS_SOFTWARE="1",
    GALLIUM_DRIVER="llvmpipe",
    LP_NUM_THREADS=os.getenv("LP", "8"),
    CUDA_VISIBLE_DEVICES="-1",
    SDL_AUDIODRIVER="dummy",
    MESA_SHADER_CACHE_DIR=str(work.parent / "mesa"),
)
if os.getenv("CINEMA"):
    env["CAM_TRACE"] = str(work / "camera.tsv")
    env["MIX_PCM"] = str(work / "mix.s32")
    if os.getenv("CINEMA") != "trace":
        env["CAM_PLAN"] = str(Path(os.environ["CINEMA"]).resolve())
if os.getenv("USEGPU"):
    env.update(
        GALLIUM_DRIVER="d3d12", MESA_D3D12_DEFAULT_ADAPTER_NAME="NVIDIA", LIBGL_DEBUG="verbose"
    )
log = work / "play.log"
last = None
t0 = time.monotonic()
with log.open("wb") as output:
    proc = subprocess.Popen(
        cmd, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        with log.open("r", errors="replace") as stream:
            lasttime = time.monotonic()
            while time.monotonic() - lasttime < 55:
                for line in stream:
                    if "[CURRENT_FRAME]" in line:
                        n = int(line.rsplit(" ", 1)[-1])
                        if n != last:
                            last = n
                            lasttime = time.monotonic()
                if audit and not scale:
                    done = False
                    for f in dest.glob("*.slp"):
                        with f.open("rb") as stream2:
                            header = stream2.read(15)
                        if len(header) == 15 and int.from_bytes(header[11:15], "big") > 0:
                            done = True
                    if done:
                        break
                if last is not None and (
                    last >= end or (last >= end - 3 and time.monotonic() - lasttime > 3)
                ):
                    # Preserve all 115 frames of the final Game! animation and
                    # drain the asynchronous image writers before shutting down.
                    if start == -123 and end == 5078 and scale and os.getenv("CINEMA"):
                        for _ in range(600):
                            if (
                                user / "Dump/Frames/framedump_5328.png"
                            ).exists() or proc.poll() is not None:
                                break
                            time.sleep(0.15)
                    else:
                        time.sleep(float(os.getenv("TAIL", "2")) if scale else 0.5)
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.12)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        # xvfb-run may exit a little before Dolphin saves its last config
        # file. Wait for the remaining processes before retiring a test dir.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.04)
print(
    "last",
    last,
    "pngs",
    len(list((user / "Dump/Frames").glob("*.png"))),
    "time",
    round(time.monotonic() - t0),
    flush=True,
)
if last is None or last < end - 3:
    raise RuntimeError(f"Playback ended early at {last}. See {log}")
if audit and not any(dest.glob("*.slp")):
    raise RuntimeError(f"Playback did not produce a recording. See {log}")
