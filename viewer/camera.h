// Offline camera for GALE01 v1.02. The main render pass and Fountain's
// water reflection use the alternate lens. The simulation uses its own.
#include <vector>
#include <atomic>
#include <cstdio>
#include <cstring>
#ifdef TAS_FOLLOW_CAMERA
#include "../showmatch/camera/follow.hpp"
#endif
extern std::atomic<int> mixClock;
namespace camera {
using namespace PowerPC;

static float sample(u32 addr) {
  u32 val = HostRead_U32(addr);
  float f;
  std::memcpy(&f, &val, sizeof(f));
  return f;
}
static void put(u32 addr, float f) {
  u32 bits;
  std::memcpy(&bits, &f, sizeof(f));
  HostWrite_U32(bits, addr);
}
struct Pose {
  float xyz[7];
  int hide;
  float near_clip;
  unsigned cutaway;
};
static std::map<int, Pose> cuts;
static FILE *logfile;
static u32 cobj;
static u32 addresses[7], original[7];
static u32 old_near;
// In fn_800301D0 camera.x398_b2 hides the stage GX link and b3 hides
// particle effects. Only enable these in an isolated exposure.
static constexpr u32 view_flags = 0x80452c68 + 0x398;
static u8 original_view;
static Pose shot;
static bool moved = false, hide = false;
static int sequence = 0;
#ifdef TAS_FOLLOW_CAMERA
static follow::Guide guide;
static FILE *follow_trace;
// Fountain draws the reflection before the main pass. Consult the main
// lens once per update, whichever draw arrives first. At Game the timer
// freezes, so retain the final pose through the result animation.
static void Follow(int timer, u32 main_camera) {
  static int last = 0;
  if (guide.fd < 0 || timer <= last)
    return;
  last = timer;
  cuts.clear();
  float lens[7];
  for (int i = 0; i < 2; ++i) {
    u32 v = HostRead_U32(main_camera + 0x24 + 4 * i) + 12;
    for (int k = 0; k < 3; ++k)
      lens[3 * i + k] = sample(v + 4 * k);
  }
  lens[6] = sample(main_camera + 0x40);
  Pose pose{};
  if (!guide.frame(timer, lens, sample(main_camera + 0x44), pose.xyz, pose.near_clip))
    return;
  pose.hide = 1;
  cuts[timer] = pose;
  if (follow_trace) {
    std::fprintf(follow_trace, "%d", timer);
    for (float value : pose.xyz)
      std::fprintf(follow_trace, " %.9g", value);
    std::fprintf(follow_trace, " 1 %.9g 0\n", pose.near_clip);
    std::fflush(follow_trace);
  }
}
#endif
static void Init() {
#ifdef TAS_FOLLOW_CAMERA
  if (const char *path = std::getenv("TAS_FOLLOW")) {
    if (std::getenv("CAM_PLAN"))
      std::abort();
    guide.open(path);
    if (const char *dest = std::getenv("TAS_FOLLOW_TRACE")) {
      follow_trace = std::fopen(dest, "w");
      if (!follow_trace)
        std::abort();
    }
  }
#endif
  if (const char *dest = std::getenv("CAM_TRACE"))
    logfile = std::fopen(dest, "w");
  if (const char *input = std::getenv("CAM_PLAN")) {
    FILE *file = std::fopen(input, "r");
    int idx;
    if (!file)
      std::abort();
    char line[512];
    while (std::fgets(line, sizeof(line), file)) {
      Pose c{};
      if (std::sscanf(line, "%d %f %f %f %f %f %f %f %d %f %u", &idx, &c.xyz[0],
                      &c.xyz[1], &c.xyz[2], &c.xyz[3], &c.xyz[4], &c.xyz[5],
                      &c.xyz[6], &c.hide, &c.near_clip, &c.cutaway) < 9)
        std::abort();
      cuts[idx] = c;
    }
    std::fclose(file);
    std::fprintf(stderr, "Director loaded %zu poses\n", cuts.size());
  }
}
static void dirty() {
  HostWrite_U32(HostRead_U32(cobj + 8) | 0xc0000000, cobj + 8);
}
// Fountain constructs a separate camera before the normal camera pass.
// Set that reflected view just before HSD_CObjSetCurrent. The game still
// builds the reflection texture and its projection in the usual way.
static void ReflectionBegin() {
  const int timer = HostRead_U32(0x8046b6a0 + 0x24);
#ifdef TAS_FOLLOW_CAMERA
  if (guide.fd >= 0)
    Follow(timer, HostRead_U32(HostRead_U32(0x80452c68) + 0x28));
#endif
  auto cut = cuts.find(timer);
  if (cut == cuts.end())
    return;
  const u32 obj = GPR(3);
  const float *pose = cut->second.xyz;
  for (int k = 0; k < 2; ++k) {
    const u32 v = HostRead_U32(obj + 0x24 + 4 * k) + 12;
    put(v, pose[3 * k]);
    put(v + 4, -pose[3 * k + 1]);
    put(v + 8, pose[3 * k + 2]);
  }
  put(obj + 0x40, pose[6]);
  HostWrite_U32(HostRead_U32(obj + 8) | 0xc0000000, obj + 8);
}
#ifdef TAS_FILM
#include "film/hold.h"
#include "film/orbit.h"
#include "film/lens.h"
#include "film/retime.h"
#endif

static void CameraBegin() {
  if (sequence == 0)
    Init();
  const u32 game = 0x8046b6a0;
  const int timer = HostRead_U32(game + 0x24);
  const int frame = (int)HostRead_U32(0x804D7420);
  cobj = GPR(3);
  u32 eye = HostRead_U32(cobj + 0x24) + 12,
      look = HostRead_U32(cobj + 0x28) + 12;
  for (int i = 0; i < 3; i++) {
    addresses[i] = eye + i * 4;
    addresses[i + 3] = look + i * 4;
  }
  addresses[6] = cobj + 0x40;
  for (int i = 0; i < 7; i++)
    original[i] = HostRead_U32(addresses[i]);
  if (logfile) {
    std::fprintf(logfile, "%d %d %d %d %d", sequence, timer, frame,
                 (int)HostRead_U32(game + 0x28),
                 (int)HostRead_U16(game + 0x2C));
    for (auto addr : addresses)
      std::fprintf(logfile, " %.9g", sample(addr));
    for (auto addr : {cobj + 0x44, cobj + 0x38, cobj + 0x3C, 0x80452c68u + 0x84,
                      0x80452c68u + 0x88})
      std::fprintf(logfile, " %.9g", sample(addr));
    u32 p = HostRead_U32(0x804d6468);
    for (int k = 0; k < 2; k++) {
      if (p >= 0x80000000 && p < 0x81800000) {
        std::fprintf(logfile, " %d %.9g %.9g %.9g %.9g %.9g",
                     (int)HostRead_U32(p + 8), sample(p + 16), sample(p + 20),
                     sample(p + 28), sample(p + 32), sample(p + 36));
        p = HostRead_U32(p + 4);
      } else
        std::fprintf(logfile, " -1 0 0 0 0 0");
    }
    std::fprintf(logfile, " %d\n", mixClock.load());
    std::fflush(logfile);
  }
  sequence++;
#ifdef TAS_FOLLOW_CAMERA
  Follow(timer, cobj);
#endif
#ifdef TAS_FILM
  auto hit = cuts.find(film::select(timer ? timer : sequence - 124));
#else
  auto hit = cuts.find(timer);
#endif
  hide = (hit != cuts.end() && hit->second.hide != 0);
  if (hit == cuts.end())
    return;
  shot = hit->second;
#ifdef TAS_FILM
  shotrig::Begin(film::key);
#endif
  moved = true;
  if (shot.cutaway) {
    original_view = HostRead_U8(view_flags);
    const u8 mask = ((shot.cutaway & 1) ? 0x20 : 0) | ((shot.cutaway & 2) ? 0x10 : 0);
    HostWrite_U8(original_view | mask, view_flags);
  }
  old_near = HostRead_U32(cobj + 0x38);
  if (shot.near_clip > 0)
    put(cobj + 0x38, shot.near_clip);
  for (int i = 0; i < 7; i++)
    put(addresses[i], hit->second.xyz[i]);
  dirty();
}
// Compute screen visibility with the original lens, including all offscreen
// counters.
static void GameFrustum() {
  if (!moved)
    return;
  if (shot.near_clip > 0)
    HostWrite_U32(old_near, cobj + 0x38);
  for (int i = 0; i < 7; i++)
    HostWrite_U32(original[i], addresses[i]);
}
static void RenderFrustum() {
  if (!moved)
    return;
  if (shot.near_clip > 0)
    put(cobj + 0x38, shot.near_clip);
  for (int i = 0; i < 7; i++)
    put(addresses[i], shot.xyz[i]);
  // Draw the fighter even when they are outside the ordinary camera bounds.
  GPR(3) = 1;
}
static void HUDPosition() {
  const u32 p = 0x804a0fd8 + 12;
  if (const char *offset = std::getenv("HUD")) {
    float timer, marth, fy, ax;
    if (std::sscanf(offset, "%f,%f,%f,%f", &timer, &marth, &fy, &ax) != 4)
      std::abort();

    put(p + 12, sample(p + 12) + ax);
    put(p + 16, sample(p + 16) + fy);
    put(p + 24, sample(p + 24) + marth);
    put(p + 28, sample(p + 28) + fy);
  }
}
static void TimerPosition() {
  if (const char *offset = std::getenv("HUD")) {
    const u32 p = 0x804a0fd8 + 16;
    put(p, sample(p) + std::atof(offset));
  }
}
static void CameraEnd() {
#ifdef TAS_FILM
  SampleSkeleton();
  shotrig::End();
#endif
  if (!moved)
    return;
  if (shot.near_clip > 0)
    HostWrite_U32(old_near, cobj + 0x38);
  if (shot.cutaway)
    HostWrite_U8(original_view, view_flags);
  for (int i = 0; i < 7; i++)
    HostWrite_U32(original[i], addresses[i]);
  dirty();
  moved = false;
}
static void BubbleDisplay() {
  // Move the lens indicator outside the viewport. Preserve visibility tests and
  // counters.
  if (hide)
    put(HostRead_U32(GPR(3) + 0x28) + 0x38, 900.0f);
}
} // namespace camera
