
// Insert only while drawing the world. Each group holds a pose override
// for one draw. Restore the game's cached bone matrices before resuming.

namespace shotrig {
using namespace PowerPC;
struct Bone {
  float w[12];
};
struct Saved {
  u32 ptr, flags, prev[12];
};
static std::map<int, std::vector<Bone>> poses;
static std::vector<Saved> save;
static void LoadBones() {
  const char* path = std::getenv("SUBPOSE");
  if (!path) return;
  FILE* f = std::fopen(path, "rb");
  if (!f) std::abort();
  int t, count;
  while (std::fread(&t, 4, 1, f) == 1) {
    if (std::fread(&count, 4, 1, f) != 1 || count < 1 || count > 800) std::abort();
    auto& b = poses[t];
    b.resize(count);
    if (std::fread(&b[0], sizeof(Bone), count, f) != (size_t)count) std::abort();
  }
  std::fclose(f);
}
static void attach(u32 j, const std::vector<Bone>& bones) {
  while (valid(j)) {
    size_t i = save.size();
    static bool capeOnly = std::getenv("CAPE_ONLY") != nullptr;
    bool cape = (i >= 108 && i <= 111) || (i >= 113 && i <= 116) || (i >= 118 && i <= 121);
    bool enabled = (!capeOnly || cape);
    if (i >= bones.size()) std::abort();
    Saved s{};
    s.ptr = enabled ? j : 0;
    s.flags = HostRead_U32(j + 0x14);
    if (enabled)
      for (int k = 0; k < 12; k++) {
        const auto addr = j + 0x44 + k * 4;
        s.prev[k] = HostRead_U32(addr);
        put(addr, bones[i].w[k]);
      }
    // The world matrix is ready. Disable lazy recompute for the draw.
    if (enabled) HostWrite_U32((s.flags & ~0x40u) | 0x800000u, j + 0x14);
    save.push_back(s);
    attach(HostRead_U32(j + 0x10), bones);
    j = HostRead_U32(j + 8);
  }
}
static void Begin(int t) {
  static bool once = (LoadBones(), true);
  (void)once;
  auto it = poses.find(t);
  if (it == poses.end()) return;
  if (!save.empty()) std::abort();
  for (int p = 0; p < 2; p++) attach(root(p), it->second);
  if (save.size() != it->second.size()) std::abort();
}
static void End() {
  for (auto& s : save) {
    if (!s.ptr) continue;
    for (int k = 0; k < 12; k++) HostWrite_U32(s.prev[k], s.ptr + 0x44 + 4 * k);
    HostWrite_U32(s.flags, s.ptr + 0x14);
  }
  save.clear();
}
}  // namespace shotrig
