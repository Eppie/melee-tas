"""An optional local Dolphin spectator with its own user directory and clock."""
import configparser
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time

from arena import HERE

DOLPHIN=Path(os.environ.get("TAS_DOLPHIN", "dolphin-emu-nogui"))
ISO=Path(os.environ.get("TAS_ISO", "SSBM.iso"))


def graphics_env(env):
    """Configure only the spectator subprocess, preserving global GL settings."""
    env["LIBGL_ALWAYS_SOFTWARE"]="1"
    env["LP_NUM_THREADS"]="6"
    driver=env.get("TAS_GL","d3d12") if Path("/dev/dxg").exists() else "llvmpipe"
    env["GALLIUM_DRIVER"]=driver
    if driver=="d3d12":
        env["MESA_D3D12_DEFAULT_ADAPTER_NAME"]="NVIDIA"
        # WSL's Mesa D3D12 driver advertises GL_ARB_clip_control, but
        # Ishiiruka's reversed depth range then loses models and terrain.
        # Its normal GL fallback matches the software renderer.
        key="MESA_EXTENSION_OVERRIDE"
        other=[t for t in env.get(key,"").split() if t.lstrip("+-")!="GL_ARB_clip_control"]
        env[key]=" ".join([*other,"-GL_ARB_clip_control"])
    return driver


def settings(folder,*,display=True,buffered=False):
    user=folder/"User"
    (user/"Slippi").mkdir(parents=True)
    dest=folder/"generated"
    dest.mkdir()
    (user/"Config").mkdir()
    setup={
        "Dolphin.ini":{
            "Core":dict(GFXBackend="OGL" if display else "Null",
                        SlippiEnableSpectator="False",SlippiSpectatorLocalPort=str(53000+os.getpid()%2500),
                        SlippiRegenerateReplays="True",SlippiReplayRegenerateDir=str(dest),
                        SlippiReplayDir=str(dest),SlippiSaveReplays="False",
                        SlippiReplayMonthFolders="False",EmulationSpeed="0.0"),
            "Movie":dict(DumpFrames=str(buffered),DumpAudio="False"),
            "DSP":dict(Volume="0" if buffered else "100"),
            "Interface":dict(UsePanicHandlers="False",OnScreenDisplayMessages="False"),
            "Display":dict(RenderWindowWidth="640",RenderWindowHeight="480")},
        "GFX.ini":{
            "Settings": dict(EFBScale="1",ShowFPS="False",AspectRatio="0",DumpFramesAsImages=str(buffered),
                             InternalResolutionFrameDumps=str(buffered)),
            "Hardware": dict(VSync="False"),
            "Enhancements": dict(MaxAnisotropy="0")}}
    for name,sections in setup.items():
        cfg=configparser.ConfigParser(interpolation=None)
        cfg.optionxform=str
        file=user/"Config"/name
        cfg.read(file)
        for section,mapping in sections.items():
            if section not in cfg:
                cfg[section]={}
            cfg[section].update(mapping)
        with file.open("w") as f:
            cfg.write(f)
    return user


class Spectator:
    def __init__(self,folder,slp,*,display=True,realtime=True,binary=DOLPHIN,screens=None,focus=None):
        self.folder=Path(folder).resolve()
        self.stamps=[]
        self.repeat=0
        self.start=time.perf_counter_ns()
        user=settings(self.folder,display=display,buffered=screens is not None)
        control=self.folder/"spectate.json"
        control.write_text(json.dumps(dict(mode="normal",replay=str(Path(slp).resolve()),
                            isRealTimeMode=realtime,shouldResync=False,commandId=self.folder.name)))
        command=[str(binary),"-u",str(user),"-e",str(ISO),"-i",str(control)]
        env=dict(os.environ)
        env.pop("TAS_FOLLOW",None)
        env.pop("TAS_FOLLOW_TRACE",None)
        if focus is not None:
            env.pop("CAM_PLAN",None)
            env.update(TAS_FOLLOW=str(Path(focus).resolve()),TAS_FOLLOW_TRACE=str(self.folder/"focus.plan"))
        if screens is not None:
            env.update(TAS_SCREENS=str(screens.path),CAM_TRACE=str(self.folder/"camera.tsv"),
                       MIX_PCM=str(self.folder/"mix.s32"))
        self.driver="system"
        # macOS has no Xvfb; Dolphin runs there without an X display.
        headless=screens is not None or not display or not env.get("DISPLAY")
        if headless and sys.platform!="darwin":
            command=["xvfb-run","-a","-s","-screen 0 1024x768x24",*command]
            env["SDL_AUDIODRIVER"]="dummy"
            self.driver=graphics_env(env)
        self.p=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 start_new_session=True)
        self.thread=threading.Thread(target=self._read,daemon=True)
        self.thread.start()

    def _read(self):
        with (self.folder/"render.log").open("wb") as logs:
            for line in self.p.stdout:
                if b"[CURRENT_FRAME]" in line:
                    frame=int(line.rsplit(b" ",1)[-1])
                    stamp=time.perf_counter_ns()
                    if not self.stamps or frame!=self.stamps[-1][0]:
                        self.stamps.append((frame,stamp))
                    else:
                        self.repeat+=1
                else:
                    logs.write(line)
                    logs.flush()

    @property
    def frame(self):
        return self.stamps[-1][0] if self.stamps else -124

    def close(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid,signal.SIGTERM)
            try:
                self.p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid,signal.SIGKILL)
                self.p.wait()
        self.thread.join(2)
        if self.thread.is_alive():
            # xvfb-run may finish before its child drains the render queue.
            # Only this process's private viewer group owns the pipe.
            try:
                os.killpg(self.p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.thread.join(2)
        if not self.thread.is_alive():
            self.p.stdout.close()

    def timings(self):
        import numpy as np
        if len(self.stamps)<2:
            return {"frames":len(self.stamps),"error":"no playback"}
        frame,ticks=np.asarray(self.stamps).T
        duration=(ticks[-1]-ticks[0])*1e-9
        dt=np.diff(ticks)*1e-6
        error=(ticks-ticks[0])*1e-6-1000*(frame-frame[0])/60
        return dict(frames=len(frame),first=int(frame[0]),last=int(frame[-1]),
                    startup=round((ticks[0]-self.start)*1e-9,4),seconds=round(duration,4),
                    rate=round((len(ticks)-1)/duration,3),skipped=int((np.diff(frame)!=1).sum()),
                    repeated=self.repeat,max_clock_offset_ms=round(float(error.max()),2),
                    intervals_ms=np.round(np.percentile(dt,[50,99,100]),2).tolist(),
                    # This decoder pauses when the image queue fills.
                    # Measure presentation against the independent SDL
                    # clock, not the speed of the upstream render process.
                    behind_free_running_clock=int((error>1000/60).sum()),
                    pauses_over_33ms=int((dt>2*1000/60).sum()))


class Screens:
    """Single producer and consumer on the x86-64 host.
    Dolphin exports three startup images before the first camera sample
    (-123). The first controller advances to the second sample (-122).
    """
    skip=4
    def __init__(self,slots=224):
        import mmap
        import ctypes
        import tempfile
        self.file=tempfile.NamedTemporaryFile(prefix="tas-live-",dir="/dev/shm")
        self.path=Path(self.file.name)
        self.slots=slots
        self.capacity=4*768*576
        self.file.truncate(4096+slots*self.capacity)
        self.mem=mmap.mmap(self.file.fileno(),0)
        self.state=(ctypes.c_uint64*8).from_buffer(self.mem)
        self.credits=(ctypes.c_uint64*3).from_buffer(self.mem,64)
        self.credits[0]=slots
        self.state[4]=slots
        self.state[5]=self.capacity
        self.base=ctypes.addressof(self.state)+4096

    @property
    def produced(self):
        return self.state[0]

    def sample(self,index):
        if index<self.state[1] or index>=self.produced:
            raise IndexError(index)
        return self.base+self.capacity*(index%self.slots)

    def release(self,count):
        self.state[1]=count

    def allow(self,received,row,final):
        # Let through at least the currently due image even in an
        # emergency. Never wait for more data on the presentation thread.
        self.credits[0]=(1<<63) if final else self.skip+max(row+1,received-16)

    def close(self):
        del self.credits
        del self.state
        self.mem.close()
        self.file.close()


class GrowingReplay:
    """Expose only committed, complete Slippi records to a local spectator.
    A zero raw-stream length is Slippi's in-progress encoding. Close once,
    with the writer's actual result, length and metadata.
    """
    def __init__(self,match,file,*,focus=None):
        import copy
        from arena import sim
        from publish import slp,players_for
        if len(match.chars)!=2 or match.teams:
            raise ValueError("The live renderer currently accepts singles")
        self.sim=sim.EnvBatch(1,length=2,num_players=2,action_format="raw",
                              record_pre_frames=True,ucf_cardinals_1_0_enabled=False)
        self.sim.configure_matches([match.config()])
        self.sim.reset_all()
        self.w=slp.SlpWriter(sim.Stage[match.stage].value,players_for(match),
                              random_seed=int(self.sim.current_frame[0]["frame_pre_random_seed"]),
                              stadium_transformations=match.stadium_transformations)
        # Build the standard payload table once. The serializer keeps the
        # remaining event bytes in append order, including any live items.
        prefix=copy.deepcopy(self.w).finish(slp.END_NO_CONTEST,[0,1])
        table_end=16+prefix[16]
        self.stream=Path(file).open("xb",buffering=0)
        self.focus=Path(focus).open("xb") if focus is not None else None
        self.stream.write(prefix[:11]+bytes(4)+prefix[15:table_end])
        self.raw=table_end
        self.tail=0
        self.final=False
        self.frame=-123
        self._take()

    def _take(self):
        z=self.sim.current_frame[0]
        if int(z["frame_id"])!=self.frame:
            raise RuntimeError("Growing replay got a discontinuous frame")
        self.w.write_frame(frame=self.frame,random_seed=int(z["frame_pre_random_seed"]),
               pre_frame=self.sim.replay_pre_frames[0],post_frame=self.sim.replay_post_frames[0],
               post_slots=z["slots"][:2],
               followers=z["followers"][:2],items=z["items"],
               fod_platforms=z["stage"]["fod_platforms"],stadium=z["stage"])
        self.stocks=z["slots"]["stocks"][:2].tolist()
        if self.focus is not None and self.frame>=0:
            # One follow::Row per nonnegative Slippi frame. These are the
            # two committed leaders, never a speculative search continuation.
            a,b=z["slots"][:2]
            active=min(a["action_id"],b["action_id"])>=14
            lag=max(a["hitlag"],b["hitlag"])>0
            self.focus.write(struct.pack("<ffffI",a["pos_x"],a["pos_y"],b["pos_x"],b["pos_y"],
                                         1+int(lag) if active else 0))

    def append(self,tape):
        if self.final:
            raise RuntimeError("Frames submitted after Game")
        for row in tape:
            if not min(self.stocks):
                raise RuntimeError("Extra live input after a stockout")
            self.sim.current_action_frame["players"][0]=row
            reset,_=self.sim.step_and_reset()
            if reset[0]:
                raise RuntimeError("Unexpected game reset in live renderer")
            self.frame+=1
            self._take()
        if self.focus is not None:
            self.focus.flush()
        self.stream.write(self.w._events[self.tail:])
        self.tail=len(self.w._events)
        if not min(self.stocks):
            self.seal()

    def seal(self):
        from publish import slp
        winner=int(self.stocks[1]>0)
        raw=self.w.finish(slp.END_GAME,[winner,1-winner])
        self.stream.write(raw[self.raw+self.tail:])
        self.stream.seek(11)
        self.stream.write(raw[11:15])
        self.final=True
        if self.focus is not None:
            self.focus.close()
        self.stream.close()
        if Path(self.stream.name).read_bytes()!=raw:
            raise RuntimeError("Live replay differs from full serialization")

    def close(self):
        if self.focus is not None:
            self.focus.close()
        if not self.stream.closed:
            self.stream.close()
        self.sim.close()
