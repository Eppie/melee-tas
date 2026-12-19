static bool valid(u32 p) { return p >= 0x80000000 && p < 0x81800000; }
static int slpT() { return HostRead_U32(0x8046b6a0 + 0x24); }
static u32 root(int port) {
  const u32 gobj = HostRead_U32(0x80453080 + 0xe90 * port + 0xb0);
  return valid(gobj) ? HostRead_U32(gobj + 0x28) : 0;
}
static void RecordJoint(FILE* dest, int frame, int p, u32 ptr, int& counter, int parent) {
  while (valid(ptr) && counter < 1000) {
    int i = counter++;
    std::fprintf(dest, "%d %d %d %d %u %u", frame, p, i, parent, ptr, HostRead_U32(ptr + 0x14));
    for (int j = 0; j < 12; j++) std::fprintf(dest, " %.9g", sample(ptr + 0x44 + 4 * j));
    std::fprintf(dest, "\n");
    RecordJoint(dest, frame, p, HostRead_U32(ptr + 0x10), counter, i);
    ptr = HostRead_U32(ptr + 8);
  }
}
static void SampleSkeleton() {
  const char* path = std::getenv("BONES_LOG");
  if (!path) return;
  static FILE* out = std::fopen(path, "w");
  for (int p = 0; p < 2; p++) {
    int i = 0;
    auto j = root(p);
    if (!valid(j)) {
      std::fprintf(stderr, "no skeleton t%d p%d %x\n", slpT(), p, j);
      continue;
    }
    RecordJoint(out, slpT(), p, j, i, -1);
  }
  std::fflush(out);
}
