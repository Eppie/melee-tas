// Composite the eleven views on the lens and print RGB frames to stdout.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <png.h>
#include <vector>

namespace {
constexpr int W = 1928, H = 1584, Crop = 1188, Offset = (H - Crop) / 2;
using Bytes = std::vector<uint8_t>;
constexpr int count = W * Crop;

float smooth(float t) {
  t = std::clamp(t, 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

void expose(int f, int n, Bytes &out) {
  std::vector<uint32_t> flux(count * 3, 0);
  Bytes png(W * H * 4);
  // Accumulate with gamma 2 to retain the energy of specular highlights.
  for (int pass = 0; pass < n; ++pass) {
    char path[256];
    snprintf(path, sizeof(path), "lens%02d/User/Dump/Frames/framedump_%d.png",
             pass, 4 + f);
    png_image file{};
    file.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&file, path) || file.width != W ||
        file.height != H) {
      fprintf(stderr, "Bad frame %s\n", path);
      abort();
    }
    file.format = PNG_FORMAT_RGBA;
    if (!png_image_finish_read(&file, nullptr, png.data(), 0, nullptr)) {
      fprintf(stderr, "Bad pixels %s\n", path);
      abort();
    }
    png_image_free(&file);
    for (int i = 0; i < count; ++i) {
      const auto *src = png.data() + 4 * (i + Offset * W);
      for (int j = 0; j < 3; ++j)
        flux[i * 3 + j] += src[j] * src[j];
    }
  }
  // A gentle halation around the bright points in the sun and contact flashes.
  constexpr int span = 12, cols = W / span + 1, rows = Crop / span + 1;
  float lights[rows + 2][cols + 2] = {};
  float diffuse[rows + 2][cols + 2] = {};
  const float k = 1.f / n;
  for (int y = 0; y < Crop; ++y) {
    for (int x = 0; x < W; ++x) {
      const auto *p = flux.data() + 3 * (x + W * y);
      float high = k * (.26f * p[0] + .61f * p[1] + .13f * p[2]);
      lights[1 + y / span][1 + x / span] +=
          std::max(0.f, high - 39500.f) / (26000.f * span * span);
    }
  }
  for (int y = 1; y <= rows; ++y)
    for (int x = 1; x <= cols; ++x)
      for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
          diffuse[y][x] +=
              lights[y + i][x + j] * (i ? 1.f : 2.f) * (j ? 1.f : 2.f) / 16.f;
  float fade = smooth((1054.f - f) / 19.f);
  out.resize(3 * count);
  auto code = [](float v) {
    return static_cast<uint8_t>(std::clamp(v + .5f, 0.f, 255.f));
  };
  for (int y = 0; y < Crop; ++y) {
    float v = (y + .5f) / Crop * 2.f - 1.f;
    float by = .5f + (y + .5f) / span;
    int b = int(by);
    by -= b;
    for (int x = 0; x < W; ++x) {
      int id = (x + y * W) * 3;
      const auto *p = flux.data() + id;
      float u = (x + .5f) / W * 2.f - 1.f;
      float rr = u * u + .74f * v * v;
      float factor = fade * (1.032f - .053f * rr - .052f * rr * rr);
      float ax = .5f + (x + .5f) / span;
      int a = int(ax);
      ax -= a;
      float glow =
          21 *
          ((1 - by) * ((1 - ax) * diffuse[b][a] + ax * diffuse[b][a + 1]) +
           by * ((1 - ax) * diffuse[b + 1][a] + ax * diffuse[b + 1][a + 1]));
      float r = std::sqrt(k * p[0]), g = std::sqrt(k * p[1]),
            blue = std::sqrt(k * p[2]);
      float luma = .2126f * r + .7152f * g + .0722f * blue;
      float lum = luma * (1.f / 255.f);
      float sea = std::max(0.f, blue - (.45f * r + .55f * g));
      float base = .082f * luma + glow + (lum - .5f) * 13.f;
      out[id] = code(factor * (base + .937f * r + 2.f - .067f * sea));
      out[id + 1] = code(factor * (base + .908f * g + 5.f + .162f * sea));
      out[id + 2] =
          code(factor * (base + .877f * blue + 10.f - 9.f * lum - .026f * sea));
    }
  }
}
} // namespace
int main(int argc, char **argv) {
  if (argc < 4)
    return 1;
  int n = atoi(argv[1]), start = atoi(argv[2]), end = atoi(argv[3]);
#pragma omp parallel for schedule(dynamic, 1) ordered
  for (int i = start; i < end; ++i) {
    Bytes frame;
    expose(i, n, frame);
#pragma omp ordered
    {
      if (i % 60 == 0)
        fprintf(stderr, "%d\n", i);
      if (fwrite(frame.data(), 1, frame.size(), stdout) != frame.size())
        abort();
    }
  }
}
