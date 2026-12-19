"""Build a private, offline Slippi camera viewer against the existing local CMake artifacts."""

import argparse
import os
import re
import shlex
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--frame-locked", action="store_true",
    help="Build play-60 separately for captures with one draw per input frame",
)
parser.add_argument("--stream", type=Path,
                    help="Build the frame-locked showmatch spectator in its own directory")
parser.add_argument("--film", type=Path, help="Build the offline multi-exposure camera here")
options = parser.parse_args()
if options.film and options.stream:
    parser.error("Pick one camera mode at a time")
here = Path(__file__).resolve().parent
dolphin = Path(os.environ["TAS_ISHIIRUKA"]).expanduser().resolve()
core = dolphin / "build/Source/Core"
out = options.stream.resolve() if options.stream else here / "viewer"
if options.stream:
    options.frame_locked = True
if options.film:
    options.frame_locked = True
    out = options.film.resolve()
out.mkdir(exist_ok=True, parents=True)
if not (out / "Sys").exists():
    (out / "Sys").symlink_to(dolphin / "build/Binaries/Sys", target_is_directory=True)
(out / "portable.txt").touch()
source = (dolphin / "Source/Core/Core/HLE/HLE.cpp").read_text()
if options.stream:
    source = "#define TAS_FOLLOW_CAMERA\n" + source
functions = {
    "CameraBegin": "0x80030214",
    "CameraEnd": "0x800304CC",
    "ReflectionBegin": "0x801CCF80",
    "BubbleDisplay": "0x802FBB28",
    "GameFrustum": "0x80080E44",
    "RenderFrustum": "0x80080E48",
    "HUDPosition": "0x802F368C",
    "TimerPosition": "0x802F3A1C",
}
if options.film:
    source = "#define TAS_FILM\n" + source
    functions.update(FilmStep="0x801a4de0", ShiftLens="0x803412bc")
patches = "".join(
    '\t{"%s", camera::%s, HLE_HOOK_START, HLE_TYPE_GENERIC},\n' % (k, k) for k in functions
)
install = "".join('\tPatch(%s, "%s");\n' % (v, k) for k, v in functions.items())
patches += (
    '\t{"NoMeterLabels", HLE_Misc::UnimplementedFunction, HLE_HOOK_REPLACE, HLE_TYPE_GENERIC},\n'
)
install += (
    '\tif(std::getenv("CAM_PLAN") && !std::getenv("LABELS")) Patch(0x802FCAA4,"NoMeterLabels");\n'
)
install += '\tif(std::getenv("CAM_PLAN")) Patch(0x802FDA4C,"NoMeterLabels");\n'
if options.film:
    # Hide the draw callback, preserving countdown events in simulation.
    install = install.replace("0x802FDA4C", "0x802F36B8")
source = source.replace("namespace HLE\n{", '#include "camera.h"\nnamespace HLE\n{', 1)
source = source.replace('\t{ "PanicAlert",', patches + '\t{ "PanicAlert",')
source = source.replace(
    "s_original_instructions.clear();", "s_original_instructions.clear();\n" + install
)
source = source.replace(
    "void Patch(u32 addr, const char *hle_func_name)\n{",
    "void Patch(u32 addr, const char *hle_func_name)\n{\n if (addr==0x800018a8) {\n"
    + install
    + "}\n",
)
assert "camera::CameraBegin" in source
flags = (core / "Core/CMakeFiles/core.dir/flags.make").read_text()
opts = shlex.split(" ".join(re.findall(r"^CXX_\w+ = (.*)$", flags, re.MULTILINE)))


def compile_object(name, source):
    obj = out / name
    subprocess.run(
        [
            "/usr/bin/c++",
            *opts,
            "-include",
            str(core.parent / "CMakeFiles/pch.dir/pch.h"),
            "-I" + str(here),
            "-x",
            "c++",
            "-c",
            "-",
            "-o",
            str(obj),
        ],
        input=source,
        text=True,
        check=True,
    )
    return str(obj)


obj = compile_object("Director.o", source)
# Save a stereo copy before the native 16-bit clamp. Leave the emulator buffers alone.
sound = (dolphin / "Source/Core/Core/HW/DSPHLE/UCodes/AX.cpp").read_text()
sound = (
    "#include <atomic>\n#include <cstdio>\n#include <cstdlib>\nstd::atomic<int> mixClock{0};\n"
    + sound
)
hook = "// Output samples clamped to 16 bits"
assert sound.count(hook) == 1
sound = sound.replace(
    hook,
    r"""
    static const char *output=std::getenv("MIX_PCM");
    static FILE *copy=output ? std::fopen(output,"wb") : nullptr;
    if (copy) {
        int samples[320];
        for (int i=0;i<160;i++) {
            samples[2*i]=m_samples_left[i];
            samples[2*i+1]=m_samples_right[i];
        }
        if (std::fwrite(samples,sizeof(int),320,copy)!=320) std::abort();
        std::fflush(copy);
    }
    mixClock+=160;
    """
    + hook,
)
audioobj = compile_object("WideMix.o", sound)
# Bypass the expensive adaptive PNG filter. Pixel data remains lossless.
image = (dolphin / "Source/Core/VideoCommon/ImageWrite.cpp").read_text()
image = image.replace(
    "png_write_info(png_ptr, info_ptr);",
    "png_set_filter(png_ptr, 0, PNG_FILTER_NONE); png_set_compression_level(png_ptr, 1); png_write_info(png_ptr, info_ptr);",
)
image = image.replace("bool TextureToPng(", "static bool WriteImage(")
image += r"""
#include <future>
#include <memory>
#include <deque>
#include <cstring>
bool TextureToPng(const u8* data,int stride,const std::string& file,int w,int h,
                  bool alpha,bool bgra)
{
    if (w<1280 || file.find("framedump_")==std::string::npos)
        return WriteImage(data,stride,file,w,h,alpha,bgra);
    // The video backend uses a single writer. Bound the number of pending images.
    static std::deque<std::future<bool>> pending;
    if (pending.size()>=6) {
        if (!pending.front().get()) std::abort();
        pending.pop_front();
    }
    auto frame=std::shared_ptr<u8>(new u8[4*w*h],std::default_delete<u8[]>());
    for (int i=0;i<h;i++) std::memcpy(frame.get()+4*w*i,data+i*stride,4*w);
    pending.push_back(std::async(std::launch::async,[=]{
        return WriteImage(frame.get(),4*w,file,w,h,alpha,bgra);
    }));
    return true;
}
"""
if options.stream:
    image = image.split("#include <future>",1)[0] + (here.parent/"showmatch/screen_sink.hpp").read_text()
imageobj = compile_object("FastPng.o", image)
objects = [obj, imageobj, audioobj]
if options.frame_locked:
    # NTSC normally advances by 15,444 CPU ticks per half-line. Melee runs
    # 60 updates/s and will occasionally process two updates between draws.
    # For this offline viewer use the closest integer period to 60 Hz at
    # 525 half-lines per field. Keep boot, PAL and other VI modes unchanged.
    video = (dolphin / "Source/Core/Core/HW/VideoInterface.cpp").read_text()
    key = "return GetTicksPerSample() * m_HTiming0.HLW;"
    if video.count(key) != 1:
        raise RuntimeError("Unexpected VideoInterface.cpp timing implementation")
    video = video.replace(key, """
    const u32 standard = GetTicksPerSample() * m_HTiming0.HLW;
    if (standard == 15444 && GetHalfLinesPerEvenField() == 525 &&
        GetHalfLinesPerOddField() == 525)
        return (SystemTimers::GetTicksPerSecond() + 15750) / 31500;
    return standard;
""")
    objects.append(compile_object("Clock60.o", video))
cwd = core / "DolphinNoGUI"
args = shlex.split((cwd / "CMakeFiles/dolphin-nogui.dir/link.txt").read_text())
idx = args.index("-o")
args[idx + 1] = str(out / ("spectate" if options.stream else
                           "play-60" if options.frame_locked else "play"))
args[idx:idx] = objects
subprocess.run(args, cwd=cwd, check=True)
