// Storage tiers and the IO engine underneath them. Every tier is exercised
// through the same contract: acquire a slot, move bytes in and out, release it.
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "kvflow/io_engine.h"
#include "kvflow/tier_memory.h"
#include "kvflow/tier_remote.h"
#include "kvflow/tier_ssd.h"
#include "kvflow/tier_util.h"
#include "testing.h"

using namespace kvflow;

namespace {

struct TempDir {
  std::string path;
  TempDir() {
    char tmpl[] = "/tmp/kvflow-test-XXXXXX";
    const char* p = mkdtemp(tmpl);
    path = p != nullptr ? p : "";
  }
  ~TempDir() {
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void FillPattern(uint8_t* p, size_t n, uint32_t seed) {
  uint32_t x = seed * 2654435761u + 1;
  for (size_t i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    p[i] = static_cast<uint8_t>(x >> 24);
  }
}

// Counts completions so an asynchronous path can be waited on and checked.
struct Waiter {
  std::atomic<int> pending{0};
  std::atomic<int> bad{0};
  static void Done(void* ctx, int status) {
    Waiter* w = static_cast<Waiter*>(ctx);
    if (status != 0) w->bad.fetch_add(1, std::memory_order_relaxed);
    w->pending.fetch_sub(1, std::memory_order_relaxed);
  }
};

constexpr uint32_t kPage = 4096;

}  // namespace

TEST(memory_tier_round_trips_pages_inline) {
  MemoryTierOptions opt;
  opt.kind = TierKind::Host;
  opt.slot_bytes = kPage;
  opt.slots = 8;
  opt.workers = 0;  // inline
  Status st;
  std::unique_ptr<Tier> tier = MakeMemoryTier(opt, &st);
  CHECK(st.ok());
  if (tier == nullptr) return;

  CHECK_EQ(tier->kind(), TierKind::Host);
  CHECK_EQ(tier->slot_count(), 8u);
  CHECK_EQ(tier->capacity_bytes(), static_cast<uint64_t>(kPage) * 8);
  CHECK_EQ(tier->slots_used(), 0u);

  uint64_t loc = tier->Acquire();
  CHECK(loc != kInvalidLoc);
  CHECK_EQ(tier->slots_used(), 1u);

  std::vector<uint8_t> page(kPage), back(kPage);
  FillPattern(page.data(), kPage, 7);
  CHECK(tier->Write(loc, page.data(), kPage).ok());
  CHECK(tier->Read(loc, back.data(), kPage).ok());
  CHECK(std::memcmp(page.data(), back.data(), kPage) == 0);

  // The host tier is directly addressable, which is what lets the engine copy
  // a page straight into the caller's blocks.
  void* mapped = tier->Map(loc);
  CHECK(mapped != nullptr);
  if (mapped != nullptr) CHECK(std::memcmp(mapped, page.data(), kPage) == 0);
  CHECK(tier->Map(999) == nullptr);

  CHECK(!tier->Read(999, back.data(), kPage).ok());
  CHECK(!tier->Read(loc, back.data(), kPage * 2).ok());

  tier->Release(loc);
  CHECK_EQ(tier->slots_used(), 0u);

  TierMemoryInfo info;
  tier->MemoryInfo(&info);
  CHECK_EQ(info.slots_total, 8u);
  CHECK_EQ(info.arena_bytes, static_cast<uint64_t>(kPage) * 8);
}

TEST(memory_tier_completes_async_transfers_on_workers) {
  MemoryTierOptions opt;
  opt.kind = TierKind::Gpu;  // the mock GPU tier is host memory behind the same API
  opt.slot_bytes = kPage;
  opt.slots = 16;
  opt.workers = 3;
  Status st;
  std::unique_ptr<Tier> tier = MakeMemoryTier(opt, &st);
  CHECK(st.ok());
  if (tier == nullptr) return;
  CHECK(tier->Describe().find("mock") != std::string::npos);

  std::vector<uint64_t> locs;
  std::vector<std::vector<uint8_t>> pages(8, std::vector<uint8_t>(kPage));
  for (uint32_t i = 0; i < 8; ++i) {
    locs.push_back(tier->Acquire());
    FillPattern(pages[i].data(), kPage, i);
  }

  Waiter w;
  w.pending.store(8);
  for (uint32_t i = 0; i < 8; ++i) {
    tier->SubmitWrite(locs[i], pages[i].data(), kPage, IoDone{&Waiter::Done, &w});
  }
  tier->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);

  std::vector<std::vector<uint8_t>> back(8, std::vector<uint8_t>(kPage, 0));
  w.pending.store(8);
  for (uint32_t i = 0; i < 8; ++i) {
    tier->SubmitRead(locs[i], back[i].data(), kPage, Target::Device,
                     IoDone{&Waiter::Done, &w});
  }
  tier->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);
  for (uint32_t i = 0; i < 8; ++i) {
    CHECK(std::memcmp(pages[i].data(), back[i].data(), kPage) == 0);
  }

  // A batch is the same contract with one submission.
  w.pending.store(8);
  std::vector<void*> dsts;
  for (uint32_t i = 0; i < 8; ++i) dsts.push_back(back[i].data());
  std::vector<IoDone> dones(8, IoDone{&Waiter::Done, &w});
  std::fill(back.begin(), back.end(), std::vector<uint8_t>(kPage, 0));
  tier->SubmitReadBatch(locs.data(), dsts.data(), dones.data(), locs.size(), Target::Host);
  tier->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);
  for (uint32_t i = 0; i < 8; ++i) {
    CHECK(std::memcmp(pages[i].data(), back[i].data(), kPage) == 0);
  }
}

TEST(memory_tier_refuses_device_memory_without_cuda) {
  if (CudaAvailable()) return;  // nothing to refuse on a CUDA build
  MemoryTierOptions opt;
  opt.kind = TierKind::Gpu;
  opt.slot_bytes = kPage;
  opt.slots = 4;
  opt.device_memory = true;
  Status st;
  std::unique_ptr<Tier> tier = MakeMemoryTier(opt, &st);
  CHECK(tier == nullptr);
  CHECK(st.code == StatusCode::Unsupported);
}

TEST(slot_bitmap_hands_out_every_slot_once) {
  SlotBitmap bitmap(10);
  std::set<uint32_t> got;
  for (int i = 0; i < 10; ++i) {
    uint32_t s = bitmap.Acquire();
    CHECK(s != 0xFFFFFFFFu);
    got.insert(s);
  }
  CHECK_EQ(got.size(), 10u);
  CHECK_EQ(bitmap.Acquire(), 0xFFFFFFFFu);
  CHECK_EQ(bitmap.used(), 10u);

  bitmap.Release(3);
  bitmap.Release(7);
  CHECK_EQ(bitmap.used(), 8u);
  CHECK(bitmap.IsFree(3));
  uint32_t a = bitmap.Acquire();
  uint32_t b = bitmap.Acquire();
  CHECK(a == 3u || a == 7u);
  CHECK(b == 3u || b == 7u);
  CHECK(a != b);
  CHECK_EQ(bitmap.Acquire(), 0xFFFFFFFFu);

  // Recovery adopts slots that were never handed out by this process.
  SlotBitmap recovered(4);
  recovered.Occupy(1);
  recovered.Occupy(2);
  CHECK(!recovered.IsFree(1));
  CHECK_EQ(recovered.used(), 2u);
  CHECK(recovered.Acquire() == 0u || recovered.Acquire() == 3u);
  CHECK_EQ(recovered.used(), 3u);
}

TEST(ssd_tier_persists_pages_and_recovers_them) {
  TempDir dir;
  IoEngineOptions iopt;
  iopt.prefer_uring = false;
  iopt.workers = 2;
  Status st;
  std::unique_ptr<IoEngine> io = MakeIoEngine(iopt, &st);
  CHECK(st.ok());

  SsdTierOptions opt;
  opt.dir = dir.path;
  opt.page_bytes = kPage;
  opt.slots = 5;
  opt.slots_per_segment = 2;
  opt.o_direct = false;
  opt.io = io.get();
  opt.bounce_buffers = 4;

  std::vector<Key128> keys;
  std::vector<uint64_t> locs;
  {
    std::unique_ptr<SsdTier> tier = MakeSsdTier(opt, &st);
    CHECK(st.ok());
    if (tier == nullptr) return;
    CHECK_EQ(tier->segments(), 3u);
    CHECK(tier->Map(0) == nullptr);
    CHECK(!tier->o_direct());

    std::vector<uint8_t> page(kPage), back(kPage);
    for (uint32_t i = 0; i < 3; ++i) {
      PageMeta meta;
      meta.key = Key128{0x1000 + i, 0x2000 + i};
      meta.parent = i == 0 ? kZeroKey : Key128{0x1000 + i - 1, 0x2000 + i - 1};
      meta.tick = 100 + i;
      FillPattern(page.data(), kPage, 100 + i);

      uint64_t loc = tier->Acquire();
      CHECK(loc != kInvalidLoc);
      CHECK(tier->WritePage(loc, meta, page.data(), kPage).ok());
      CHECK(tier->Read(loc, back.data(), kPage).ok());
      CHECK(std::memcmp(page.data(), back.data(), kPage) == 0);
      keys.push_back(meta.key);
      locs.push_back(loc);
    }
    CHECK_EQ(tier->slots_used(), 3u);

    std::vector<SsdRecord> records;
    CHECK(tier->Scan(&records).ok());
    CHECK_EQ(records.size(), 3u);
    for (size_t i = 0; i < records.size(); ++i) {
      CHECK(records[i].key == keys[i]);
      CHECK_EQ(records[i].tick, 100 + i);
      CHECK_EQ(records[i].payload_bytes, kPage);
      CHECK_EQ(records[i].loc, locs[i]);
    }
  }

  // A fresh process over the same directory rebuilds everything from the
  // headers alone, and must not hand out a slot that already holds a page.
  {
    std::unique_ptr<SsdTier> tier = MakeSsdTier(opt, &st);
    CHECK(st.ok());
    if (tier == nullptr) return;
    std::vector<SsdRecord> records;
    CHECK(tier->Scan(&records).ok());
    CHECK_EQ(records.size(), 3u);
    CHECK_EQ(tier->slots_used(), 3u);

    std::set<uint64_t> taken;
    for (const SsdRecord& r : records) taken.insert(r.loc);
    for (int i = 0; i < 2; ++i) {
      uint64_t loc = tier->Acquire();
      CHECK(loc != kInvalidLoc);
      CHECK(taken.count(loc) == 0);
    }
    CHECK_EQ(tier->Acquire(), kInvalidLoc);

    std::vector<uint8_t> back(kPage), want(kPage);
    FillPattern(want.data(), kPage, 102);
    CHECK(tier->Read(locs[2], back.data(), kPage).ok());
    CHECK(std::memcmp(want.data(), back.data(), kPage) == 0);
  }
}

TEST(ssd_tier_detects_corruption) {
  TempDir dir;
  SsdTierOptions opt;
  opt.dir = dir.path;
  opt.page_bytes = kPage;
  opt.slots = 4;
  opt.slots_per_segment = 4;
  opt.o_direct = false;
  opt.bounce_buffers = 2;
  Status st;
  std::unique_ptr<SsdTier> tier = MakeSsdTier(opt, &st);
  CHECK(st.ok());
  if (tier == nullptr) return;

  std::vector<uint8_t> page(kPage), back(kPage);
  FillPattern(page.data(), kPage, 42);
  for (uint32_t i = 0; i < 2; ++i) {
    PageMeta meta;
    meta.key = Key128{1 + i, 2 + i};
    uint64_t loc = tier->Acquire();
    CHECK(tier->WritePage(loc, meta, page.data(), kPage).ok());
  }

  const uint32_t record_bytes = kSsdHeaderBytes + kPage;
  std::string seg = dir.path + "/seg-000000.kvf";
  int fd = open(seg.c_str(), O_RDWR);
  CHECK(fd >= 0);
  if (fd < 0) return;

  // Flip one payload byte of slot 0: the payload CRC must catch it.
  uint8_t b = 0;
  CHECK_EQ(pread(fd, &b, 1, record_bytes * 0 + kSsdHeaderBytes + 17), 1);
  b = static_cast<uint8_t>(b ^ 0xFF);
  CHECK_EQ(pwrite(fd, &b, 1, record_bytes * 0 + kSsdHeaderBytes + 17), 1);

  // Flip one header byte of slot 1: the header CRC must catch it.
  CHECK_EQ(pread(fd, &b, 1, record_bytes * 1 + 12), 1);
  b = static_cast<uint8_t>(b ^ 0xFF);
  CHECK_EQ(pwrite(fd, &b, 1, record_bytes * 1 + 12), 1);
  close(fd);

  Status payload = tier->Read(0, back.data(), kPage);
  CHECK(!payload.ok());
  CHECK(payload.code == StatusCode::Checksum);

  Status header = tier->Read(1, back.data(), kPage);
  CHECK(!header.ok());
  CHECK(header.code == StatusCode::Checksum);

  // The asynchronous path reports the same corruption with its own status code.
  Waiter w;
  w.pending.store(1);
  struct Ctx {
    Waiter* w;
    std::atomic<int> status{-1};
  } ctx{&w};
  tier->SubmitRead(0, back.data(), kPage, Target::Host,
                   IoDone{[](void* c, int status) {
                            Ctx* x = static_cast<Ctx*>(c);
                            x->status.store(status);
                            x->w->pending.fetch_sub(1);
                          },
                          &ctx});
  tier->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(ctx.status.load(), kSsdChecksumError);

  // A record that was never written is refused rather than read as zeros.
  Status missing = tier->Read(3, back.data(), kPage);
  CHECK(!missing.ok());
}

TEST(ssd_tier_restores_a_batch_in_one_submission) {
  TempDir dir;
  IoEngineOptions iopt;
  iopt.prefer_uring = false;
  iopt.workers = 4;
  Status st;
  std::unique_ptr<IoEngine> io = MakeIoEngine(iopt, &st);
  CHECK(st.ok());

  SsdTierOptions opt;
  opt.dir = dir.path;
  opt.page_bytes = kPage;
  opt.slots = 8;
  opt.slots_per_segment = 8;
  opt.o_direct = false;
  opt.io = io.get();
  opt.bounce_buffers = 8;
  std::unique_ptr<SsdTier> tier = MakeSsdTier(opt, &st);
  CHECK(st.ok());
  if (tier == nullptr) return;

  const uint32_t n = 6;
  std::vector<uint64_t> locs;
  std::vector<std::vector<uint8_t>> pages(n, std::vector<uint8_t>(kPage));
  for (uint32_t i = 0; i < n; ++i) {
    PageMeta meta;
    meta.key = Key128{i, i};
    FillPattern(pages[i].data(), kPage, 500 + i);
    uint64_t loc = tier->Acquire();
    CHECK(tier->WritePage(loc, meta, pages[i].data(), kPage).ok());
    locs.push_back(loc);
  }

  std::vector<std::vector<uint8_t>> back(n, std::vector<uint8_t>(kPage, 0));
  std::vector<void*> dsts;
  for (uint32_t i = 0; i < n; ++i) dsts.push_back(back[i].data());
  Waiter w;
  w.pending.store(static_cast<int>(n));
  std::vector<IoDone> dones(n, IoDone{&Waiter::Done, &w});
  tier->SubmitReadBatch(locs.data(), dsts.data(), dones.data(), n, Target::Host);
  io->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);
  for (uint32_t i = 0; i < n; ++i) {
    CHECK(std::memcmp(pages[i].data(), back[i].data(), kPage) == 0);
  }

  // Write-behind: the caller's buffer is free as soon as SubmitWritePage
  // returns, because the record is assembled before the device write starts.
  std::vector<uint8_t> scratch(kPage);
  FillPattern(scratch.data(), kPage, 999);
  PageMeta meta;
  meta.key = Key128{77, 78};
  uint64_t loc = tier->Acquire();
  w.pending.store(1);
  tier->SubmitWritePage(loc, meta, scratch.data(), kPage, IoDone{&Waiter::Done, &w});
  std::fill(scratch.begin(), scratch.end(), 0);
  io->Drain();
  CHECK_EQ(w.bad.load(), 0);
  std::vector<uint8_t> check(kPage);
  CHECK(tier->Read(loc, check.data(), kPage).ok());
  std::vector<uint8_t> want(kPage);
  FillPattern(want.data(), kPage, 999);
  CHECK(std::memcmp(want.data(), check.data(), kPage) == 0);
}

TEST(remote_tier_moves_pages_through_shared_memory) {
  char name[64];
  std::snprintf(name, sizeof(name), "/kvflow-test-%d", static_cast<int>(getpid()));

  RemoteTierOptions opt;
  opt.name = name;
  opt.page_bytes = kPage;
  opt.slots = 8;
  opt.workers = 2;
  Status st;
  std::unique_ptr<RemoteTier> tier = MakeRemoteTier(opt, &st);
  CHECK(st.ok());
  if (tier == nullptr) return;
  CHECK_EQ(std::string(tier->mode()), std::string("mock-shm"));
  CHECK_EQ(tier->region(), std::string(name));
  CHECK(tier->Map(0) == nullptr);  // one-sided only, like a real transport
  CHECK(!RdmaAvailable());

  std::vector<uint8_t> page(kPage), back(kPage);
  FillPattern(page.data(), kPage, 31);
  uint64_t loc = tier->Acquire();
  CHECK(loc != kInvalidLoc);
  CHECK(tier->Write(loc, page.data(), kPage).ok());
  CHECK(tier->Read(loc, back.data(), kPage).ok());
  CHECK(std::memcmp(page.data(), back.data(), kPage) == 0);

  Waiter w;
  w.pending.store(2);
  tier->SubmitWrite(loc, page.data(), kPage, IoDone{&Waiter::Done, &w});
  std::fill(back.begin(), back.end(), 0);
  tier->SubmitRead(loc, back.data(), kPage, Target::Host, IoDone{&Waiter::Done, &w});
  tier->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);
  CHECK(std::memcmp(page.data(), back.data(), kPage) == 0);

  // A second endpoint over the same region sees the bytes the first one wrote,
  // which is what "one-sided" means here: no cooperation from the peer.
  std::unique_ptr<RemoteTier> peer = MakeRemoteTier(opt, &st);
  CHECK(st.ok());
  if (peer != nullptr) {
    std::vector<uint8_t> seen(kPage, 0);
    CHECK(peer->Read(loc, seen.data(), kPage).ok());
    CHECK(std::memcmp(page.data(), seen.data(), kPage) == 0);
  }

  CHECK(!tier->Read(999, back.data(), kPage).ok());
  tier->Release(loc);
  CHECK_EQ(tier->slots_used(), 0u);
}

TEST(io_engine_completes_every_submitted_operation) {
  TempDir dir;
  std::string path = dir.path + "/io.bin";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  CHECK(fd >= 0);
  if (fd < 0) return;

  IoEngineOptions opt;
  opt.prefer_uring = false;
  opt.workers = 4;
  opt.queue_depth = 64;
  Status st;
  std::unique_ptr<IoEngine> io = MakeIoEngine(opt, &st);
  CHECK(st.ok());
  if (io == nullptr) return;
  CHECK_EQ(std::string(io->name()), std::string("posix-pool"));
  CHECK(!io->uring());

  const uint32_t n = 32;
  std::vector<std::vector<uint8_t>> bufs(n, std::vector<uint8_t>(kPage));
  Waiter w;
  w.pending.store(static_cast<int>(n));
  for (uint32_t i = 0; i < n; ++i) {
    FillPattern(bufs[i].data(), kPage, 1000 + i);
    IoOp op;
    op.kind = IoOp::kWrite;
    op.fd = fd;
    op.buf = bufs[i].data();
    op.offset = static_cast<uint64_t>(i) * kPage;
    op.len = kPage;
    op.tier = static_cast<uint32_t>(TierKind::Ssd);
    op.done = IoDone{&Waiter::Done, &w};
    io->Submit(op);
  }
  io->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);
  CHECK_EQ(io->ops(), static_cast<uint64_t>(n));

  std::vector<std::vector<uint8_t>> back(n, std::vector<uint8_t>(kPage, 0));
  std::vector<IoOp> ops(n);
  w.pending.store(static_cast<int>(n));
  for (uint32_t i = 0; i < n; ++i) {
    ops[i].kind = IoOp::kRead;
    ops[i].fd = fd;
    ops[i].buf = back[i].data();
    ops[i].offset = static_cast<uint64_t>(i) * kPage;
    ops[i].len = kPage;
    ops[i].tier = static_cast<uint32_t>(TierKind::Ssd);
    ops[i].done = IoDone{&Waiter::Done, &w};
  }
  io->SubmitBatch(ops.data(), ops.size());
  io->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);
  for (uint32_t i = 0; i < n; ++i) {
    CHECK(std::memcmp(bufs[i].data(), back[i].data(), kPage) == 0);
  }

  // A read past the end of the file completes with an error instead of
  // hanging or reading garbage.
  std::vector<uint8_t> extra(kPage, 0);
  w.pending.store(1);
  IoOp bad;
  bad.kind = IoOp::kRead;
  bad.fd = fd;
  bad.buf = extra.data();
  bad.offset = static_cast<uint64_t>(n + 8) * kPage;
  bad.len = kPage;
  bad.done = IoDone{&Waiter::Done, &w};
  io->Submit(bad);
  io->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 1);

  io->Shutdown();
  close(fd);
}

TEST(io_uring_engine_round_trips_when_the_kernel_allows_it) {
  std::string why;
  if (!IoUringProbe(&why)) {
    std::printf("  (skipped: %s)\n", why.c_str());
    return;
  }
  TempDir dir;
  std::string path = dir.path + "/uring.bin";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  CHECK(fd >= 0);
  if (fd < 0) return;

  IoEngineOptions opt;
  opt.queue_depth = 64;
  Status st;
  std::unique_ptr<IoEngine> io = MakeUringIoEngine(opt, &st);
  CHECK(io != nullptr);
  if (io == nullptr) {
    std::printf("  (skipped: %s)\n", st.msg.c_str());
    close(fd);
    return;
  }
  CHECK(io->uring());
  CHECK(io->RegisterFiles({fd}));

  const uint32_t n = 16;
  std::vector<std::vector<uint8_t>> bufs(n, std::vector<uint8_t>(kPage));
  Waiter w;
  w.pending.store(static_cast<int>(n));
  for (uint32_t i = 0; i < n; ++i) {
    FillPattern(bufs[i].data(), kPage, 2000 + i);
    IoOp op;
    op.kind = IoOp::kWrite;
    op.fd = fd;
    op.buf = bufs[i].data();
    op.offset = static_cast<uint64_t>(i) * kPage;
    op.len = kPage;
    op.done = IoDone{&Waiter::Done, &w};
    io->Submit(op);
  }
  io->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);

  std::vector<std::vector<uint8_t>> back(n, std::vector<uint8_t>(kPage, 0));
  w.pending.store(static_cast<int>(n));
  for (uint32_t i = 0; i < n; ++i) {
    IoOp op;
    op.kind = IoOp::kRead;
    op.fd = fd;
    op.buf = back[i].data();
    op.offset = static_cast<uint64_t>(i) * kPage;
    op.len = kPage;
    op.done = IoDone{&Waiter::Done, &w};
    io->Submit(op);
  }
  io->Drain();
  CHECK_EQ(w.pending.load(), 0);
  CHECK_EQ(w.bad.load(), 0);
  for (uint32_t i = 0; i < n; ++i) {
    CHECK(std::memcmp(bufs[i].data(), back[i].data(), kPage) == 0);
  }

  io->Shutdown();
  close(fd);
}
