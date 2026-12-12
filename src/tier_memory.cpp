#include "kvflow/tier_memory.h"

#include <cstring>
#include <string>

#include "kvflow/arena.h"
#include "kvflow/io_engine.h"
#include "kvflow/tier_util.h"

#ifdef KVFLOW_WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace kvflow {
namespace {

class MemoryTier final : public Tier {
 public:
  MemoryTier(const MemoryTierOptions& opt, std::unique_ptr<PageArena> arena,
             std::unique_ptr<SlotPool> pool, uint8_t* device)
      : opt_(opt),
        arena_(std::move(arena)),
        pool_(std::move(pool)),
        device_(device),
        queue_(opt.workers, opt.queue_depth),
        bw_mbps_(opt.throttle_bw_mbps),
        latency_us_(opt.throttle_latency_us) {}

  ~MemoryTier() override {
#ifdef KVFLOW_WITH_CUDA
    if (device_ != nullptr) cudaFree(device_);
#endif
  }

  TierKind kind() const override { return opt_.kind; }
  uint32_t slot_bytes() const override { return opt_.slot_bytes; }
  uint64_t capacity_bytes() const override {
    return static_cast<uint64_t>(opt_.slot_bytes) * opt_.slots;
  }
  uint32_t slot_count() const override { return opt_.slots; }
  uint32_t slots_used() const override { return pool_->used(); }

  uint64_t Acquire() override {
    uint32_t slot = pool_->Acquire();
    return slot == kInvalidSlot ? kInvalidLoc : slot;
  }

  void Release(uint64_t loc) override {
    if (loc == kInvalidLoc) return;
    pool_->Release(static_cast<uint32_t>(loc));
  }

  void* Map(uint64_t loc) override {
    if (arena_ == nullptr) return nullptr;  // device memory is not host-visible
    if (loc == kInvalidLoc || loc >= opt_.slots) return nullptr;
    return arena_->Ptr(static_cast<uint32_t>(loc));
  }

  Status Read(uint64_t loc, void* dst, size_t n) override {
    if (loc >= opt_.slots) return Status::Invalid("slot out of range");
    if (n > opt_.slot_bytes) return Status::Invalid("read larger than a slot");
    CopyOut(SlotPtr(loc), dst, n);
    ApplyThrottle(n, bw_mbps_, latency_us_);
    return Status::OK();
  }

  Status Write(uint64_t loc, const void* src, size_t n) override {
    if (loc >= opt_.slots) return Status::Invalid("slot out of range");
    if (n > opt_.slot_bytes) return Status::Invalid("write larger than a slot");
    CopyIn(SlotPtr(loc), src, n);
    ApplyThrottle(n, bw_mbps_, latency_us_);
    return Status::OK();
  }

  void SubmitRead(uint64_t loc, void* dst, size_t n, Target target, IoDone done) override {
    (void)target;  // the copy direction is decided by the tier, not the caller
    Post(new Op{this, loc, dst, nullptr, n, done, true});
  }

  void SubmitWrite(uint64_t loc, const void* src, size_t n, IoDone done) override {
    Post(new Op{this, loc, nullptr, src, n, done, false});
  }

  void Drain() override { queue_.Drain(); }

  std::string Describe() const override {
    std::string s = TierName(opt_.kind);
    if (opt_.kind == TierKind::Gpu) {
      s += device_ != nullptr ? " (cuda device memory)" : " (mock: aligned host memory)";
    }
    s += " slots=" + std::to_string(opt_.slots);
    if (device_ == nullptr) {
      s += arena_->hugepage_active() ? " hugepage" : " 4k-pages";
      if (arena_->mlocked()) s += " mlocked";
    }
    s += queue_.async() ? " async" : " inline";
    return s;
  }

  void MemoryInfo(TierMemoryInfo* out) const override {
    if (arena_ == nullptr) {
      out->arena_bytes = capacity_bytes();
      out->slots_total = opt_.slots;
      out->slots_used = pool_->used();
      out->free_list_reuse = pool_->reuse();
      return;
    }
    out->hugepage = arena_->hugepage_active();
    out->mlocked = arena_->mlocked();
    out->arena_bytes = arena_->bytes();
    out->slots_total = opt_.slots;
    out->slots_used = pool_->used();
    out->free_list_reuse = pool_->reuse();
  }

 private:
  struct Op {
    MemoryTier* self;
    uint64_t loc;
    void* dst;
    const void* src;
    size_t n;
    IoDone done;
    bool read;
  };

  static void RunOp(void* ctx) {
    Op* op = static_cast<Op*>(ctx);
    int status = 0;
    if (op->loc >= op->self->opt_.slots || op->n > op->self->opt_.slot_bytes) {
      status = -1;
    } else {
      uint8_t* base = op->self->SlotPtr(op->loc);
      if (op->read) {
        op->self->CopyOut(base, op->dst, op->n);
      } else {
        op->self->CopyIn(base, op->src, op->n);
      }
      ApplyThrottle(op->n, op->self->bw_mbps_, op->self->latency_us_);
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
    queue_.Post(&MemoryTier::RunOp, op);
  }

  uint8_t* SlotPtr(uint64_t loc) {
    if (arena_ == nullptr) return device_ + loc * opt_.slot_bytes;
    return arena_->Ptr(static_cast<uint32_t>(loc));
  }

  void CopyOut(const uint8_t* src, void* dst, size_t n) {
#ifdef KVFLOW_WITH_CUDA
    if (device_ != nullptr) {
      cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost);
      return;
    }
#endif
    std::memcpy(dst, src, n);
  }

  void CopyIn(uint8_t* dst, const void* src, size_t n) {
#ifdef KVFLOW_WITH_CUDA
    if (device_ != nullptr) {
      cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice);
      return;
    }
#endif
    std::memcpy(dst, src, n);
  }

  MemoryTierOptions opt_;
  std::unique_ptr<PageArena> arena_;  // null when the slots live in device memory
  std::unique_ptr<SlotPool> pool_;
  uint8_t* device_ = nullptr;
  WorkQueue queue_;
  uint64_t bw_mbps_;
  uint64_t latency_us_;
};

}  // namespace

bool CudaAvailable() {
#ifdef KVFLOW_WITH_CUDA
  int devices = 0;
  return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
#else
  return false;
#endif
}

std::unique_ptr<Tier> MakeMemoryTier(const MemoryTierOptions& opt, Status* st) {
  if (opt.slot_bytes == 0 || opt.slots == 0) {
    if (st != nullptr) *st = Status::Invalid("memory tier needs a slot size and a slot count");
    return nullptr;
  }

  std::unique_ptr<PageArena> arena;
  std::unique_ptr<SlotPool> pool;
  uint8_t* device = nullptr;
  if (opt.device_memory) {
    pool = std::make_unique<SlotPool>(opt.slots);
#ifdef KVFLOW_WITH_CUDA
    void* p = nullptr;
    if (cudaMalloc(&p, static_cast<size_t>(opt.slot_bytes) * opt.slots) != cudaSuccess) {
      if (st != nullptr) *st = Status::NoMem("cudaMalloc failed for the gpu tier");
      return nullptr;
    }
    device = static_cast<uint8_t*>(p);
#else
    if (st != nullptr) *st = Status::Unsupported("device memory needs a CUDA build");
    return nullptr;
#endif
  } else {
    PageArena::Options ao;
    ao.slot_bytes = opt.slot_bytes;
    ao.slots = opt.slots;
    ao.hugepage = opt.hugepage;
    ao.pin = opt.pin;
    ao.populate = opt.populate;
    Status local;
    arena = PageArena::Create(ao, &local);
    if (arena == nullptr) {
      if (st != nullptr) *st = local;
      return nullptr;
    }
    pool = std::make_unique<SlotPool>(opt.slots);
  }

  if (st != nullptr) *st = Status::OK();
  return std::make_unique<MemoryTier>(opt, std::move(arena), std::move(pool), device);
}

}  // namespace kvflow
