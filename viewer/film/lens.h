// Camera shifts are in units of eye translation divided by focus distance.
// HSD uses an ordinary right-handed perspective matrix and looks down -Z.
static void ShiftLens() {
  static std::map<int, std::pair<float, float>> shifts;
  static bool setup = false;
  if (!setup) {
    if (auto file = std::getenv("APERTURE_SHIFTS")) {
      FILE* src = std::fopen(file, "r");
      if (!src) std::abort();
      int t;
      float h, v;
      while (std::fscanf(src, "%d %f %f", &t, &h, &v) == 3) shifts[t] = {h, v};
      std::fclose(src);
    }
    setup = true;
  }
  if (!moved || GPR(4) != 0) return;
  auto p = GPR(3);
  int t = slpT();
  auto it = shifts.find(film::key);
  if (it == shifts.end()) return;
  if (auto fname = std::getenv("LENS_LOG")) {
    static auto out = std::fopen(fname, "w");
    std::fprintf(out, "%d %08x %.7g %.7g %.7g %.7g\n", t, LR, sample(p), sample(p + 8),
                 sample(p + 20), sample(p + 24));
    std::fflush(out);
  }
  if (LR >= 0x80368458 && LR < 0x80368608) {
    put(p + 8, sample(p + 8) - sample(p) * it->second.first);
    put(p + 24, sample(p + 24) - sample(p + 20) * it->second.second);
  }
}
