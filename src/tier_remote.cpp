#include "kvflow/tier_remote.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "kvflow/io_engine.h"
#include "kvflow/tier_util.h"

namespace kvflow {
namespace {

class ShmRemoteTier final : public RemoteTier {
 public:
  ShmRemoteTier(const RemoteTierOptions& opt, uint8_t* base, size_t bytes, bool owner)
      : opt_(opt),
        base_(base),
        bytes_(bytes),
        owner_(owner),
        bitmap_(opt.slots),
        queue_(opt.workers, opt.queue_depth) {}

  ~ShmRemoteTier() override {
    if (base_ != nullptr) munmap(base_, bytes_);
    if (owner_) shm_unlink(opt_.name.c_str());
  }

  TierKind kind() const override { return TierKind::Remote; }
  uint32_t slot_bytes() const override { return opt_.page_bytes; }
  uint64_t capacity_bytes() const override { return bytes_; }
  uint32_t slot_count() const override { return opt_.slots; }
  uint32_t slots_used() const override { return bitmap_.used(); }
  const char* mode() const override { return "mock-shm"; }
  const std::string& region() const override { return opt_.name; }

  uint64_t Acquire() override {
    uint32_t slot = bitmap_.Acquire();
    return slot == 0xFFFFFFFFu ? kInvalidLoc : slot;
  }

  void Release(uint64_t loc) override {
    if (loc == kInvalidLoc) return;
    bitmap_.Release(static_cast<uint32_t>(loc));
  }

  // The region is mapped locally, so a slot happens to be addressable. A real
  // transport would return nullptr here and force every access through a
  // one-sided operation; the engine never relies on Map() for this tier.
  void* Map(uint64_t) override { return nullptr; }

  Status Read(uint64_t loc, void* dst, size_t n) override {
    if (loc >= opt_.slots) return Status::Invalid("remote slot out of range");
    if (n > opt_.page_bytes) return Status::Invalid("read larger than a page");
    OneSidedRead(Address(loc), dst, n);
    ApplyThrottle(n, opt_.throttle_bw_mbps, opt_.throttle_latency_us);
    return Status::OK();
  }

  Status Write(uint64_t loc, const void* src, size_t n) override {
    if (loc >= opt_.slots) return Status::Invalid("remote slot out of range");
    if (n > opt_.page_bytes) return Status::Invalid("write larger than a page");
    OneSidedWrite(Address(loc), src, n);
    ApplyThrottle(n, opt_.throttle_bw_mbps, opt_.throttle_latency_us);
    return Status::OK();
  }

  void SubmitRead(uint64_t loc, void* dst, size_t n, Target target, IoDone done) override {
    (void)target;
    Post(new Op{this, loc, dst, nullptr, n, done, true});
  }

  void SubmitWrite(uint64_t loc, const void* src, size_t n, IoDone done) override {
    Post(new Op{this, loc, nullptr, src, n, done, false});
  }

  void Drain() override { queue_.Drain(); }

  std::string Describe() const override {
    std::string s = "remote (mock-shm one-sided region ";
    s += opt_.name;
    s += ") slots=" + std::to_string(opt_.slots);
    s += queue_.async() ? " async" : " inline";
    return s;
  }

 private:
  struct Op {
    ShmRemoteTier* self;
    uint64_t loc;
    void* dst;
    const void* src;
    size_t n;
    IoDone done;
    bool read;
  };

  // The remote address of a slot. With a verbs transport this is what gets
  // posted as the remote address of an RDMA READ/WRITE work request.
  uint8_t* Address(uint64_t loc) { return base_ + loc * opt_.page_bytes; }

  void OneSidedRead(const uint8_t* remote, void* dst, size_t n) {
    std::memcpy(dst, remote, n);
  }

  void OneSidedWrite(uint8_t* remote, const void* src, size_t n) {
    std::memcpy(remote, src, n);
  }

  static void RunOp(void* ctx) {
    Op* op = static_cast<Op*>(ctx);
    int status = 0;
    if (op->loc >= op->self->opt_.slots || op->n > op->self->opt_.page_bytes) {
      status = EINVAL;
    } else {
      if (op->read) {
        op->self->OneSidedRead(op->self->Address(op->loc), op->dst, op->n);
      } else {
        op->self->OneSidedWrite(op->self->Address(op->loc), op->src, op->n);
      }
      ApplyThrottle(op->n, op->self->opt_.throttle_bw_mbps, op->self->opt_.throttle_latency_us);
    }
    IoDone done = op->done;
    delete op;
    if (done.fn != nullptr) done.fn(done.ctx, status);
  }

  void Post(Op* op) {
    if (!queue_.async()) {
      RunOp(op);
      return;
    }
    queue_.Post(&ShmRemoteTier::RunOp, op);
  }

  RemoteTierOptions opt_;
  uint8_t* base_;
  size_t bytes_;
  bool owner_;
  SlotBitmap bitmap_;
  WorkQueue queue_;
};

}  // namespace

bool RdmaAvailable() { return false; }

std::unique_ptr<RemoteTier> MakeRemoteTier(const RemoteTierOptions& opt, Status* st) {
  if (opt.page_bytes == 0 || opt.slots == 0) {
    if (st != nullptr) *st = Status::Invalid("remote tier needs a page size and a slot count");
    return nullptr;
  }
  size_t bytes = static_cast<size_t>(opt.page_bytes) * opt.slots;

  bool owner = false;
  int fd = shm_open(opt.name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
  if (fd >= 0) {
    owner = true;
  } else if (errno == EEXIST) {
    fd = shm_open(opt.name.c_str(), O_RDWR, 0600);
  }
  if (fd < 0) {
    if (st != nullptr) {
      *st = Status::Io(std::string("shm_open ") + opt.name + ": " + strerror(errno));
    }
    return nullptr;
  }

  struct stat sb;
  if (fstat(fd, &sb) != 0) {
    close(fd);
    if (st != nullptr) *st = Status::Io("cannot stat the remote region");
    return nullptr;
  }
  if (static_cast<size_t>(sb.st_size) < bytes) {
    if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
      close(fd);
      if (owner) shm_unlink(opt.name.c_str());
      if (st != nullptr) *st = Status::Io("cannot size the remote region");
      return nullptr;
    }
  }

  void* map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (map == MAP_FAILED) {
    if (owner) shm_unlink(opt.name.c_str());
    if (st != nullptr) *st = Status::Io(std::string("mmap of the remote region failed: ") +
                                       strerror(errno));
    return nullptr;
  }

  RemoteTierOptions local = opt;
  local.unlink_on_close = owner;
  if (st != nullptr) *st = Status::OK();
  return std::make_unique<ShmRemoteTier>(local, static_cast<uint8_t*>(map), bytes, owner);
}

}  // namespace kvflow
