// Core primitives: keys, chunking, the ring, the slot pool, the arena and the
// seqlock index.
#include <atomic>
#include <thread>
#include <vector>

#include "kvflow/arena.h"
#include "kvflow/chunking.h"
#include "kvflow/common.h"
#include "kvflow/hash.h"
#include "kvflow/ring.h"
#include "kvflow/seqlock_index.h"
#include "testing.h"

using namespace kvflow;

TEST(keys_are_deterministic_and_prefix_sensitive) {
  NamespaceHash ns = HashNamespace("demo-model");
  std::vector<uint32_t> a = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<uint32_t> b = {1, 2, 3, 4, 5, 6, 7, 9};
  // a and b differ only in their last token, so only a whole-vector key can
  // tell them apart.
  Key128 ka = DeriveKey(ns, kZeroKey, a.data(), a.size());
  Key128 kb = DeriveKey(ns, kZeroKey, b.data(), b.size());
  CHECK(ka != kb);

  Key128 ka2 = DeriveKey(ns, kZeroKey, a.data(), a.size());
  CHECK(ka == ka2);

  // A different parent must change the key even with identical tokens.
  Key128 parent = DeriveKey(ns, kZeroKey, a.data(), 2);
  Key128 child_a = DeriveKey(ns, parent, a.data() + 2, 2);
  Key128 child_b = DeriveKey(ns, kZeroKey, a.data() + 2, 2);
  CHECK(child_a != child_b);

  // A different namespace must change the key too.
  NamespaceHash other = HashNamespace("other-model");
  CHECK(DeriveKey(other, kZeroKey, a.data(), a.size()) != ka);

  // Hex round-trip.
  std::string hex = KeyToHex(ka);
  CHECK_EQ(hex.size(), 32u);
  CHECK(KeyFromHex(hex) == ka);
  CHECK_EQ(KeyShort(ka).size(), 16u);
}

TEST(chain_derivation_only_covers_complete_pages) {
  NamespaceHash ns = HashNamespace("ns");
  std::vector<uint32_t> tokens(40);
  for (uint32_t i = 0; i < tokens.size(); ++i) tokens[i] = i;

  KeyChain chain = DeriveChain(tokens, 16, ns);
  CHECK_EQ(chain.complete_pages, 2u);
  CHECK_EQ(chain.total_pages, 3u);
  CHECK_EQ(chain.tail_tokens, 8u);
  CHECK(chain.has_tail());

  // The chain is prefix-stable: a longer prompt shares the first keys.
  std::vector<uint32_t> longer(64);
  for (uint32_t i = 0; i < longer.size(); ++i) longer[i] = i;
  KeyChain chain2 = DeriveChain(longer, 16, ns);
  CHECK_EQ(chain2.complete_pages, 4u);
  CHECK(chain.keys[0] == chain2.keys[0]);
  CHECK(chain.keys[1] == chain2.keys[1]);
  CHECK(chain2.keys[2] != chain.keys[1]);

  // An exact multiple has no tail.
  std::vector<uint32_t> exact(32);
  for (uint32_t i = 0; i < exact.size(); ++i) exact[i] = i;
  KeyChain chain3 = DeriveChain(exact, 16, ns);
  CHECK_EQ(chain3.complete_pages, 2u);
  CHECK_EQ(chain3.total_pages, 2u);
  CHECK(!chain3.has_tail());
}

TEST(ring_is_bounded_and_lossless) {
  MpmcRing<uint64_t> ring(4);
  CHECK_EQ(ring.capacity(), 4u);
  for (uint64_t i = 0; i < 4; ++i) CHECK(ring.TryPush(i));
  CHECK(!ring.TryPush(5));
  for (uint64_t i = 0; i < 4; ++i) {
    uint64_t v = 0;
    CHECK(ring.TryPop(&v));
    CHECK_EQ(v, i);
  }
  uint64_t v = 0;
  CHECK(!ring.TryPop(&v));
}

TEST(ring_survives_concurrent_producers_and_consumers) {
  MpmcRing<uint64_t> ring(1024);
  const int producers = 4;
  const int per_producer = 20000;
  std::atomic<uint64_t> consumed{0};
  std::atomic<uint64_t> sum{0};

  std::vector<std::thread> threads;
  for (int p = 0; p < producers; ++p) {
    threads.emplace_back([&, p] {
      for (int i = 0; i < per_producer; ++i) {
        while (!ring.TryPush(static_cast<uint64_t>(p) * per_producer + i)) {
          std::this_thread::yield();
        }
      }
    });
  }
  std::vector<std::thread> consumers;
  for (int c = 0; c < 4; ++c) {
    consumers.emplace_back([&] {
      uint64_t v = 0;
      while (consumed.load(std::memory_order_relaxed) < producers * per_producer) {
        if (ring.TryPop(&v)) {
          sum.fetch_add(v, std::memory_order_relaxed);
          consumed.fetch_add(1, std::memory_order_relaxed);
        } else {
          std::this_thread::yield();
        }
      }
    });
  }
  for (std::thread& t : threads) t.join();
  for (std::thread& t : consumers) t.join();

  uint64_t expected = 0;
  for (uint64_t i = 0; i < static_cast<uint64_t>(producers) * per_producer; ++i) expected += i;
  CHECK_EQ(sum.load(), expected);
}

TEST(slot_pool_hands_out_every_slot_once) {
  SlotPool pool(8);
  CHECK_EQ(pool.used(), 0u);
  std::vector<uint32_t> got;
  for (int i = 0; i < 8; ++i) {
    uint32_t s = pool.Acquire();
    CHECK(s != kInvalidSlot);
    got.push_back(s);
  }
  CHECK_EQ(pool.Acquire(), kInvalidSlot);
  CHECK_EQ(pool.used(), 8u);

  for (uint32_t s : got) pool.Release(s);
  CHECK_EQ(pool.used(), 0u);
  CHECK_EQ(pool.reuse(), 0u);  // nothing has been reused yet

  uint32_t again = pool.Acquire();
  CHECK(again != kInvalidSlot);
  CHECK_EQ(pool.reuse(), 1u);
  pool.Release(again);
}

TEST(arena_maps_slots_and_reports_hugepages) {
  PageArena::Options opt;
  opt.slot_bytes = 4096;
  opt.slots = 16;
  opt.hugepage = true;
  opt.pin = false;
  opt.populate = true;
  Status st;
  std::unique_ptr<PageArena> arena = PageArena::Create(opt, &st);
  CHECK(st.ok());
  CHECK(arena != nullptr);
  if (arena == nullptr) return;

  CHECK_EQ(arena->bytes(), 4096u * 16u);
  for (uint32_t i = 0; i < 16; ++i) {
    uint8_t* p = arena->Ptr(i);
    CHECK(p != nullptr);
    std::memset(p, static_cast<int>(i), 4096);
  }
  for (uint32_t i = 0; i < 16; ++i) {
    CHECK_EQ(static_cast<int>(arena->Ptr(i)[0]), static_cast<int>(i));
  }
  // Hugepage support depends on the kernel; the arena must work either way.
  (void)arena->hugepage_active();
  (void)arena->HugepageBytes();
}

TEST(seqlock_index_reads_what_was_written) {
  SeqlockIndex index(1024, 16);
  std::vector<Key128> keys;
  for (uint32_t i = 0; i < 2000; ++i) {
    Key128 k{MixA(i + 1), MixB(i + 1)};
    keys.push_back(k);
    CHECK(index.Insert(k, i));
  }
  CHECK_EQ(index.Size(), 2000u);

  for (uint32_t i = 0; i < 2000; ++i) {
    uint32_t v = 0xFFFFFFFFu;
    CHECK(index.Find(keys[i], &v));
    CHECK_EQ(v, i);
  }

  Key128 missing{MixA(999999), MixB(999999)};
  uint32_t v = 0;
  CHECK(!index.Find(missing, &v));

  CHECK(index.Erase(keys[0]));
  CHECK(!index.Find(keys[0], &v));
  CHECK(!index.Erase(keys[0]));
  CHECK_EQ(index.Size(), 1999u);

  // Re-inserting a removed key must work.
  CHECK(index.Insert(keys[0], 4242));
  CHECK(index.Find(keys[0], &v));
  CHECK_EQ(v, 4242u);
}

TEST(seqlock_index_survives_concurrent_readers_and_a_writer) {
  SeqlockIndex index(256, 8);
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> reads{0};
  std::atomic<uint64_t> bad{0};

  std::vector<std::thread> readers;
  for (int r = 0; r < 4; ++r) {
    readers.emplace_back([&, r] {
      uint32_t i = static_cast<uint32_t>(r);
      while (!stop.load(std::memory_order_relaxed)) {
        Key128 k{MixA(i + 1), MixB(i + 1)};
        uint32_t v = 0;
        if (index.Find(k, &v)) {
          reads.fetch_add(1, std::memory_order_relaxed);
          if (v != i) bad.fetch_add(1, std::memory_order_relaxed);
        }
        i = (i + 1) % 64;
      }
    });
  }

  for (uint32_t round = 0; round < 200; ++round) {
    for (uint32_t i = 0; i < 64; ++i) {
      Key128 k{MixA(i + 1), MixB(i + 1)};
      index.Insert(k, i);
      if ((round + i) % 3 == 0) index.Erase(k);
    }
  }
  stop.store(true, std::memory_order_relaxed);
  for (std::thread& t : readers) t.join();

  CHECK_EQ(bad.load(), 0u);
  CHECK(reads.load() > 0);
}

TEST(crc32c_matches_known_vector) {
  // CRC32C of "123456789" is 0xe3069283.
  const char* s = "123456789";
  CHECK_EQ(Crc32c(s, 9), 0xe3069283u);
  CHECK_EQ(Crc32c(s, 9, 0), 0xe3069283u);
}
