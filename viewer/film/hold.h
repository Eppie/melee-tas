// Extra camera exposures on the same simulation frame. The frame counter,
// arena, effects and input stream all keep their actual integer state.
// Only the virtual camera and temporary HSD draw matrices change.
namespace film {
static std::map<int, std::vector<int>> list;
static int draw = 0, key = -1, prev = -1;
static bool repeat = false;
static void init() {
  const char* path = std::getenv("EXPOSURES");
  if (!path) return;
  FILE* f = std::fopen(path, "r");
  if (!f) std::abort();
  int t, k;
  while (std::fscanf(f, "%d%d", &t, &k) == 2) list[t].push_back(k);
  std::fclose(f);
}
static int select(int t) {
  static bool started = (init(), true);
  (void)started;
  auto it = list.find(t);
  if (it == list.end()) {
    repeat = false;
    return key = t;
  }
  if (prev != t) {
    prev = t;
    draw = 0;
  }
  if (draw >= (int)it->second.size()) {
    // The game-end marker redraws the final tick while the replay is closed.
    repeat = false;
    return key = it->second.back();
  }
  key = it->second[draw++];
  repeat = draw < (int)it->second.size();
  return key;
}
}  // namespace film
// Drain the emulated VBlank pad queue while drawing extra exposures.
// Re-enter only the rendering part of the main loop on this vertical retrace.
static void FilmStep() {
  if (!film::repeat) return;
  constexpr u32 queue = 0x804c1f78;
  HostWrite_U8(HostRead_U8(queue + 2), queue + 1);
  HostWrite_U8(0, queue + 3);
  GPR(27) = 0;
}
