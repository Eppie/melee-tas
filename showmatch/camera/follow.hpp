// Optional spectator correction. A record is one already committed state.
// Operate on copies of lenses. No writes to controller or gameplay state.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

namespace follow {
struct Row {
  float x0, y0, x1, y1;
  uint32_t state; // 0 absent, dead or respawning; 1 fighting; 2 in hitlag
};
static_assert(sizeof(Row) == 20, "unexpected camera row size");

inline float ease(float x, float a, float b) {
  float u = std::max(0.f, std::min(1.f, (x - a) / (b - a)));
  return u * u * (3 - 2 * u);
}

struct Guide {
  // The decoder usually has a 16-frame margin. Never block on future inputs.
  static constexpr int ahead = 12, past = 9;
  Guide() = default;
  Guide(const Guide &) = delete;
  Guide &operator=(const Guide &) = delete;
  int fd = -1;
  float amount = 0, low = 0, shift[3] = {};
  float cx = 0, cy = 0, depth = 0;
  int hold = 0;
  void open(const char *path) {
    fd = ::open(path, O_RDONLY);
    if (fd == -1)
      std::abort();
  }
  ~Guide() {
    if (fd >= 0)
      ::close(fd);
  }

  // 'base' is eye XYZ, point of interest XYZ, FOV. Return false for a
  // byte-for-byte ordinary render. The near plane is in eye coordinates.
  bool frame(int t, const float *base, float aspect, float *out,
             float &near_clip) {
    if (fd < 0 || t <= 0)
      return false;
    Row r[past + ahead + 1];
    const int at = t < past ? t : past;
    const auto bytes =
        ::pread(fd, r, sizeof(Row) * (at + 1 + ahead), sizeof(Row) * (t - at));
    if (bytes < 0 || size_t(bytes) < sizeof(Row) * (at + 1))
      std::abort();
    const int n = bytes / sizeof(Row);
    const float z = base[2] - base[5];
    const float h = z * std::tan(0.00872664626f * base[6]);
    if (h < 1 || aspect < 0.1f)
      return false;

    float risk = 0, under = 0, total = 0, x = 0, y = 0;
    // Impending hitlag can be damage, a clash or a shield contact.
    // Do not chase a lone launched fighter across the stage.
    for (int k = 0; k < n; ++k) {
      auto &f = r[k];
      if (!f.state)
        continue;
      const int dt = k - at;
      const float sx = std::abs(f.x1 - f.x0), sy = std::abs(f.y1 - f.y0);
      const float together = ease(std::max(sx, sy), 62, 39);
      if (!together)
        continue;
      const float mx = (f.x0 + f.x1) / 2, my = (f.y0 + f.y1) / 2 + 7;
      const float weight = together * ease(std::abs(dt), 10, 0);
      x += mx * weight;
      y += my * weight;
      total += weight;
      const float lead = together * ease(dt, 14, 1);
      const float bottom = std::min(f.y0, f.y1);
      const float near_floor = ease(std::max(f.y0, f.y1), 16, 5);
      under = std::max(under, lead * ease(dt, -10, -5) * near_floor *
                                  ease(bottom, -7, -16));
      if (dt < 0)
        continue;
      if (f.state == 2) {
        const float rx = (std::abs(mx - base[3]) + sx / 2) / (h * aspect);
        const float ry = (std::abs(my - base[4]) + sy / 2) / h;
        const float radius = std::max(rx - .05f, ry);
        const float margin =
            .52f * ease(radius, .82f, 1.15f) + .29f * ease(radius, 1.15f, 2.f);
        risk = std::max(risk, lead * margin);
      }
    }
    float wanted = std::max(risk, under);
    if (!r[at].state || total < .1f)
      wanted = 0;
    if (wanted >= amount && wanted > 0)
      hold = 4;
    if (wanted > amount)
      amount = std::min(wanted, amount + .095f);
    else if (hold > 0)
      --hold;
    else
      amount = std::max(wanted, amount - .035f);
    low = std::min(amount, std::min(low + .085f, std::max(under, low - .025f)));
    if (amount <= 0 && shift[0] == 0 && shift[1] == 0 && shift[2] == 0)
      return false;

    if (total > .1f && r[at].state) {
      auto &f = r[at];
      cx = x / total;
      cy = y / total;
      const float need =
          std::max(std::abs(f.x1 - f.x0) / aspect, std::abs(f.y1 - f.y0));
      depth = std::max(99.f, (need * .5f + 14) * 3.74f);
    }
    const float a = amount, b = ease(low, 0, 1);
    float dz = std::max(z, depth) - z;
    const float diff[3] = {cx - base[3], cy - base[4], dz};
    for (int i = 0; i < 3; i++) {
      float change = (a * diff[i] - shift[i]) * .45f;
      shift[i] += std::min(3.f, std::max(-3.f, change));
      if (!a && std::abs(shift[i]) < .05f)
        shift[i] = 0;
    }
    out[3] = base[3] + shift[0];
    out[4] = base[4] + shift[1];
    out[5] = base[5];
    out[0] = out[3] + (base[0] - base[3]) * (1 - b);
    out[1] = out[4] + (base[1] - base[4]) * (1 - b);
    out[2] = base[2] + shift[2];
    out[6] = base[6];
    // Look squarely through scenery in front of the fighting plane.
    // Avoid exposing a cross-section during shallow skirmishes.
    near_clip = b > .58f ? (out[2] - out[5] - 9) * ease(b, .58f, .9f) : 0;
    return true;
  }
};
} // namespace follow
