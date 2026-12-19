// Private offline spectator. Replace PNG encoding with a bounded shared
// memory queue. The writer sees only completed frame dumps, in draw order.
// Publication uses release ordering after the last pixel has been copied.
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {
struct ScreenHeader {
  std::atomic<uint64_t> produced, consumed, stopping, error;
  uint64_t slots, capacity, width, height;
  std::atomic<uint64_t> limit, pauses, waited_us;
};
static_assert(sizeof(ScreenHeader)==88,"Mismatched spectator header");

static ScreenHeader* connect_screen() {
  const char* file=std::getenv("TAS_SCREENS");
  if (!file || !*file) return nullptr;
  int fd=open(file,O_RDWR);
  struct stat meta{};
  if (fd<0 || fstat(fd,&meta) || meta.st_size<4096) std::abort();
  void* memory=mmap(nullptr,meta.st_size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
  close(fd);
  if (memory==MAP_FAILED) std::abort();
  auto* head=static_cast<ScreenHeader*>(memory);
  if (!head->slots || !head->capacity ||
      4096+head->slots*head->capacity>static_cast<uint64_t>(meta.st_size))
    std::abort();
  return head;
}
}  // namespace

bool TextureToPng(const u8* data,int stride,const std::string& file,int w,int h,
                  bool alpha,bool bgra) {
  static auto* head=connect_screen();
  if (!head || file.find("framedump_")==std::string::npos)
    return WriteImage(data,stride,file,w,h,alpha,bgra);
  const auto frame=head->produced.load(std::memory_order_relaxed);
  if (frame<=4) {
    head->width=w;
    head->height=h;
  }
  if (static_cast<uint64_t>(4*w*h)>head->capacity || bgra ||
      head->width!=static_cast<uint64_t>(w) || head->height!=static_cast<uint64_t>(h)) {
    head->error.store(static_cast<uint64_t>(w)*10000+h);
    return false;
  }
  while (frame>=head->consumed.load(std::memory_order_acquire)+head->slots) {
    if (head->stopping.load(std::memory_order_relaxed)) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
  // Slippi will keep polling for the same frame if it outruns a growing
  // file. Leave room for the game/graphics pipeline, even when the image
  // ring is not full. The independent presentation clock keeps running.
  if (frame>=head->limit.load(std::memory_order_acquire)) {
    const auto start=std::chrono::steady_clock::now();
    head->pauses.fetch_add(1,std::memory_order_relaxed);
    while (frame>=head->limit.load(std::memory_order_acquire)) {
      if (head->stopping.load(std::memory_order_relaxed)) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    const auto elapsed=std::chrono::steady_clock::now()-start;
    head->waited_us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(
        elapsed).count(),std::memory_order_relaxed);
  }
  u8* output=reinterpret_cast<u8*>(head)+4096+(frame%head->slots)*head->capacity;
  for (int i=0;i<h;i++)
    std::memcpy(output+4*w*i,data+stride*i,4*w);
  head->produced.store(frame+1,std::memory_order_release);
  return true;
}
