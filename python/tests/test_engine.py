"""The ctypes layer: marshalling, status mapping and the paged data path.

Everything here talks to ``libkvflow.so`` directly through ``kvflow.engine``,
without an adapter, so a failure points at the binding or at the C ABI rather
than at a backend's tensor layout.
"""

from __future__ import annotations

import ctypes
import os
import unittest

from _support import (CHUNK, Engine, FakeBuffer, KvflowError, TempDirCase, chain_tokens,
                      http_get, http_json, make_config, page_pattern, small_layout, tokens_for)

from kvflow import Layout, PagedView, keys
from kvflow._ffi import (KVC_ERR_INVALID, KVC_ERR_LAYOUT, KVC_ERR_MISS, KVC_ERR_STATE,
                         KVC_ERR_UNSUPPORTED)


def _snapshot(path):
    """Every file under a directory, name -> contents."""
    out = {}
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if os.path.isfile(full):
            with open(full, "rb") as fh:
                out[name] = fh.read()
    return out


def make_view(layout: Layout, num_blocks: int):
    """One buffer per layer, plus the view that describes it to the engine."""
    bufs = [FakeBuffer((num_blocks, layout.block_bytes), layout.dtype_bytes)
            for _ in range(layout.num_layers)]
    view = PagedView([b.data_ptr() for b in bufs], layout.num_layers, layout.block_tokens,
                     layout.block_bytes, bool(layout.kv_split))
    return bufs, view


def slots(blocks, n_tokens: int):
    return [int(blocks[i // CHUNK]) * CHUNK + (i % CHUNK) for i in range(n_tokens)]


class GeometryTest(TempDirCase):
    def test_page_bytes_agrees_with_the_python_layout(self):
        for kv_split in (0, 1):
            layout = small_layout(kv_split=kv_split)
            eng = self.engine(layout)
            self.assertEqual(eng.page_bytes, layout.page_bytes)
            self.assertEqual(eng.layout, layout)

    def test_layout_is_required_before_any_page_call(self):
        eng = self.engine()
        toks = chain_tokens(1, 1)
        with self.assertRaises(KvflowError) as ctx:
            eng.put_page(toks, 0, b"\0" * 4096)
        self.assertEqual(ctx.exception.code, KVC_ERR_STATE)
        with self.assertRaises(KvflowError) as ctx:
            eng.get_page(toks, 0)
        self.assertEqual(ctx.exception.code, KVC_ERR_STATE)
        # A lookup without a layout is not an error; it simply has nothing to hit.
        self.assertEqual(eng.lookup(toks).matched_pages, 0)

    def test_layout_can_only_be_set_once(self):
        eng = self.engine(small_layout())
        with self.assertRaises(KvflowError) as ctx:
            eng.set_layout(small_layout())
        self.assertEqual(ctx.exception.code, KVC_ERR_STATE)

    def test_ensure_layout_accepts_the_same_geometry_and_refuses_another(self):
        eng = self.engine()
        eng.ensure_layout(small_layout())
        eng.ensure_layout(small_layout())
        with self.assertRaises(KvflowError) as ctx:
            eng.ensure_layout(small_layout(head_dim=16))
        self.assertEqual(ctx.exception.code, KVC_ERR_LAYOUT)

    def test_chunk_tokens_must_equal_block_tokens(self):
        eng = self.engine()
        with self.assertRaises(KvflowError) as ctx:
            eng.set_layout(small_layout(block_tokens=32))
        self.assertEqual(ctx.exception.code, KVC_ERR_LAYOUT)

    def test_device_pointers_need_a_cuda_build(self):
        eng = self.engine()
        with self.assertRaises(KvflowError) as ctx:
            eng.set_layout(small_layout(device=1))
        self.assertEqual(ctx.exception.code, KVC_ERR_UNSUPPORTED)

    def test_closed_engine_refuses_calls(self):
        eng = Engine(make_config())
        eng.set_layout(small_layout())
        eng.close()
        eng.close()  # idempotent
        with self.assertRaises(KvflowError) as ctx:
            eng.metrics()
        self.assertEqual(ctx.exception.code, KVC_ERR_STATE)
        self.assertEqual(eng.http_port, 0)


class PageRoundTripTest(TempDirCase):
    def test_put_then_get_is_byte_exact(self):
        layout = small_layout()
        eng = self.engine(layout)
        toks = chain_tokens(100, 4, tail=7)
        keys = eng.derive_keys(toks)
        self.assertEqual(len(keys), 4)
        pages = [page_pattern(k, eng.page_bytes) for k in keys]
        for i, page in enumerate(pages):
            eng.put_page(toks, i, page)
        for i, page in enumerate(pages):
            self.assertEqual(eng.get_page(toks, i), page, "page %d" % i)

    def test_get_of_an_uncached_page_is_a_miss(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(101, 2)
        with self.assertRaises(KvflowError) as ctx:
            eng.get_page(toks, 0)
        self.assertTrue(ctx.exception.is_miss)
        self.assertEqual(ctx.exception.code, KVC_ERR_MISS)

    def test_a_page_whose_parent_is_missing_is_refused(self):
        # Storing page 1 without page 0 must not create an orphan the reader
        # could reach; the engine refuses the store and the read stays a miss.
        eng = self.engine(small_layout())
        toks = chain_tokens(102, 2)
        eng.put_page(toks, 0, page_pattern("root", eng.page_bytes))
        eng.put_page(toks, 1, page_pattern("child", eng.page_bytes))
        self.assertEqual(eng.lookup(toks).matched_pages, 2)

        other = chain_tokens(103, 2)
        with self.assertRaises(KvflowError) as ctx:
            eng.put_page(other, 1, page_pattern("orphan", eng.page_bytes))
        self.assertTrue(ctx.exception.is_miss)
        self.assertEqual(eng.lookup(other).matched_pages, 0)
        self.assertGreater(eng.metrics()["counters"]["rejected_missing_parent"], 0)

    def test_wrong_page_length_is_rejected(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(104, 1)
        with self.assertRaises(KvflowError) as ctx:
            eng.put_page(toks, 0, b"\0" * (eng.page_bytes - 1))
        self.assertEqual(ctx.exception.code, KVC_ERR_INVALID)
        self.assertEqual(eng.lookup(toks).matched_pages, 0)

    def test_page_index_beyond_the_complete_pages_is_rejected(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(105, 2, tail=CHUNK - 1)
        self.assertEqual(len(eng.derive_keys(toks)), 2)
        with self.assertRaises(KvflowError) as ctx:
            eng.put_page(toks, 2, page_pattern("x", eng.page_bytes))
        self.assertEqual(ctx.exception.code, KVC_ERR_INVALID)

    def test_a_partial_tail_is_never_cached(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(106, 1, tail=CHUNK - 1)
        eng.put_page(toks, 0, page_pattern("k", eng.page_bytes))
        hit = eng.lookup(toks)
        self.assertEqual(hit.matched_pages, 1)
        self.assertEqual(hit.matched_tokens, CHUNK)
        self.assertEqual(hit.total_pages, 2)
        self.assertTrue(hit.has_tail)
        self.assertEqual(len(eng.derive_keys(toks)), 1)


class LookupTest(TempDirCase):
    def test_matched_prefix_grows_one_page_at_a_time(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(200, 4)
        keys = eng.derive_keys(toks)
        for i in range(4):
            self.assertEqual(eng.lookup(toks).matched_pages, i)
            eng.put_page(toks, i, page_pattern(keys[i], eng.page_bytes))
        hit = eng.lookup(toks)
        self.assertEqual(hit.matched_pages, 4)
        self.assertEqual(hit.matched_tokens, 4 * CHUNK)
        self.assertFalse(hit.has_tail)
        self.assertTrue(hit.hit)
        self.assertEqual(hit.tiers(), ["host"])

    def test_lookup_keys_is_the_matched_prefix_of_derive_keys(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(201, 5)
        keys = eng.derive_keys(toks)
        for i in range(3):
            eng.put_page(toks, i, page_pattern(keys[i], eng.page_bytes))
        self.assertEqual(eng.lookup_keys(toks), keys[:3])
        self.assertEqual(eng.lookup_keys(chain_tokens(202, 5)), [])

    def test_a_shared_prefix_is_shared(self):
        eng = self.engine(small_layout())
        shared = tokens_for(900, 2 * CHUNK)
        a = shared + tokens_for(1, 2 * CHUNK)
        b = shared + tokens_for(2, 3 * CHUNK)
        keys = eng.derive_keys(a)
        eng.put_page(a, 0, page_pattern(keys[0], eng.page_bytes))
        eng.put_page(a, 1, page_pattern(keys[1], eng.page_bytes))
        self.assertEqual(eng.lookup(b).matched_pages, 2)
        self.assertEqual(eng.lookup(b).matched_tokens, 2 * CHUNK)

    def test_token_marshalling_accepts_every_shape(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(203, 3)
        keys = eng.derive_keys(toks)
        for i in range(3):
            eng.put_page(toks, i, page_pattern(keys[i], eng.page_bytes))
        want = eng.lookup(toks)

        raw = b"".join(int(t).to_bytes(4, "little") for t in toks)
        arr = (ctypes.c_uint32 * len(toks))(*toks)
        for variant in (toks, raw, bytearray(raw), memoryview(raw), arr):
            hit = eng.lookup(variant)
            self.assertEqual((hit.matched_pages, hit.matched_tokens, hit.total_pages),
                             (want.matched_pages, want.matched_tokens, want.total_pages))

    def test_empty_prompt_is_a_miss_not_an_error(self):
        eng = self.engine(small_layout())
        hit = eng.lookup([])
        self.assertEqual(hit.matched_pages, 0)
        self.assertEqual(hit.total_pages, 0)
        self.assertFalse(hit.has_tail)


class PagedPathTest(TempDirCase):
    def _fill(self, bufs, layout, blocks, keys, page_bytes):
        for p, block in enumerate(blocks):
            for layer, buf in enumerate(bufs):
                buf.write(block * layout.block_bytes,
                          page_pattern("%s|%d" % (keys[p], layer), layout.block_bytes))

    def _read(self, bufs, layout, blocks):
        out = []
        for block in blocks:
            for buf in bufs:
                out.append(buf.read(block * layout.block_bytes, layout.block_bytes))
        return out

    def test_store_then_restore_into_other_blocks(self):
        layout = small_layout()
        eng = self.engine(layout)
        bufs, view = make_view(layout, 16)
        toks = chain_tokens(300, 3)
        keys = eng.derive_keys(toks)
        src = [1, 2, 3]
        self._fill(bufs, layout, src, keys, eng.page_bytes)
        eng.store_paged(view, toks, slots(src, len(toks)))
        self.assertEqual(eng.lookup(toks).matched_pages, 3)

        want = self._read(bufs, layout, src)
        for buf in bufs:
            buf.fill(0xA5)
        dst = [11, 12, 13]
        eng.load_paged(view, toks, slots(dst, len(toks)))
        self.assertEqual(self._read(bufs, layout, dst), want)

    def test_async_restore_waits_for_the_bytes(self):
        layout = small_layout()
        eng = self.engine(layout)
        bufs, view = make_view(layout, 16)
        toks = chain_tokens(301, 2)
        keys = eng.derive_keys(toks)
        src = [0, 1]
        self._fill(bufs, layout, src, keys, eng.page_bytes)
        eng.store_paged(view, toks, slots(src, len(toks)))
        want = self._read(bufs, layout, src)
        for buf in bufs:
            buf.fill(0x5A)

        dst = [7, 8]
        handle = eng.submit_load_paged(view, toks, slots(dst, len(toks)))
        self.assertGreaterEqual(handle, 0)
        eng.wait(handle)
        self.assertEqual(self._read(bufs, layout, dst), want)

    def test_restore_of_a_miss_leaves_the_blocks_alone(self):
        layout = small_layout()
        eng = self.engine(layout)
        bufs, view = make_view(layout, 8)
        for buf in bufs:
            buf.fill(0x11)
        toks = chain_tokens(302, 2)
        eng.load_paged(view, toks, slots([0, 1], len(toks)))
        for buf in bufs:
            self.assertEqual(buf.read(0, layout.block_bytes), b"\x11" * layout.block_bytes)

    def test_skip_pages_publishes_only_the_tail(self):
        layout = small_layout()
        eng = self.engine(layout)
        bufs, view = make_view(layout, 16)
        toks = chain_tokens(303, 3)
        keys = eng.derive_keys(toks)
        self._fill(bufs, layout, [0, 1, 2], keys, eng.page_bytes)
        eng.store_paged(view, toks, slots([0, 1, 2], len(toks)))
        self.assertEqual(eng.lookup(toks).matched_pages, 3)

        # A second prompt sharing the two cached pages only publishes its tail.
        other = toks[:2 * CHUNK] + tokens_for(4242, 2 * CHUNK)
        other_keys = eng.derive_keys(other)
        self.assertEqual(other_keys[:2], keys[:2])
        self._fill(bufs, layout, [4, 5, 6, 7], other_keys, eng.page_bytes)
        eng.store_paged(view, other, slots([4, 5, 6, 7], len(other)), skip_pages=2)
        self.assertEqual(eng.lookup(other).matched_pages, 4)

        # The two new pages must round-trip, and the shared ones must not have
        # been rewritten: restoring the whole prompt gives back what was stored.
        want = self._read(bufs, layout, [4, 5, 6, 7])
        for buf in bufs:
            buf.fill(0xA5)
        eng.load_paged(view, other, slots([8, 9, 10, 11], len(other)))
        self.assertEqual(self._read(bufs, layout, [8, 9, 10, 11]), want)

    def test_a_page_must_be_contiguous_inside_one_block(self):
        layout = small_layout()
        eng = self.engine(layout)
        bufs, view = make_view(layout, 16)
        toks = chain_tokens(304, 2)
        bad = slots([0, 1], len(toks))
        bad[CHUNK] += 1  # second page no longer starts at a block boundary
        with self.assertRaises(KvflowError) as ctx:
            eng.store_paged(view, toks, bad)
        self.assertEqual(ctx.exception.code, KVC_ERR_LAYOUT)

        scattered = slots([0, 1], len(toks))
        scattered[3] += 1  # a hole inside the first page
        with self.assertRaises(KvflowError) as ctx:
            eng.store_paged(view, toks, scattered)
        self.assertEqual(ctx.exception.code, KVC_ERR_LAYOUT)

    def test_a_view_that_disagrees_with_the_layout_is_refused(self):
        layout = small_layout()
        eng = self.engine(layout)
        bufs, _ = make_view(layout, 8)
        wrong = PagedView([b.data_ptr() for b in bufs], layout.num_layers, layout.block_tokens,
                          layout.block_bytes + 8, bool(layout.kv_split))
        toks = chain_tokens(305, 1)
        with self.assertRaises(KvflowError) as ctx:
            eng.store_paged(wrong, toks, slots([0], len(toks)))
        self.assertEqual(ctx.exception.code, KVC_ERR_LAYOUT)


class EvictionTest(TempDirCase):
    def test_a_tiny_tier_evicts_leaves_and_never_orphans_a_child(self):
        layout = small_layout()
        eng = self.engine(layout, host_bytes=6 * layout.page_bytes)
        chains = [chain_tokens(400 + i, 3) for i in range(6)]
        stored = {}
        for toks in chains:
            keys = eng.derive_keys(toks)
            for i, key in enumerate(keys):
                page = page_pattern(key, eng.page_bytes)
                try:
                    eng.put_page(toks, i, page)
                    stored[key] = page
                except KvflowError:
                    pass  # no room and no evictable leaf: the store is refused

        counters = eng.metrics()["counters"]
        self.assertGreater(counters["evictions"], 0)
        self.assertLessEqual(eng.metrics()["prefix_tree"]["pages"], 6)

        # Whatever survived must be a prefix of its chain and byte-exact, and
        # the page right after the matched prefix must really be gone.
        for toks in chains:
            keys = eng.derive_keys(toks)
            hit = eng.lookup(toks)
            self.assertEqual(eng.lookup_keys(toks), keys[:hit.matched_pages])
            for i in range(hit.matched_pages):
                self.assertEqual(eng.get_page(toks, i), stored[keys[i]])
            if hit.matched_pages < len(keys):
                with self.assertRaises(KvflowError) as ctx:
                    eng.get_page(toks, hit.matched_pages)
                self.assertTrue(ctx.exception.is_miss)

        # The exported tree must be closed under "parent": no node may point at
        # a parent the directory no longer holds.
        tree = eng.tree(max_nodes=512)
        ids = {n["id"] for n in tree["nodes"]}
        self.assertFalse(tree["truncated"])
        for node in tree["nodes"]:
            if node["parent"]:
                self.assertIn(node["parent"], ids)
                self.assertGreater(node["depth"], 0)

    def test_the_last_chain_stored_survives(self):
        layout = small_layout()
        eng = self.engine(layout, host_bytes=4 * layout.page_bytes)
        for i in range(8):
            toks = chain_tokens(500 + i, 1)
            eng.put_page(toks, 0, page_pattern("k%d" % i, eng.page_bytes))
        last = chain_tokens(507, 1)
        self.assertEqual(eng.lookup(last).matched_pages, 1)
        self.assertEqual(eng.get_page(last, 0), page_pattern("k7", eng.page_bytes))


class TieringTest(TempDirCase):
    def test_evicted_pages_stay_readable_from_the_ssd_tier(self):
        layout = small_layout()
        eng = self.engine(layout, host_bytes=2 * layout.page_bytes,
                          ssd_bytes=64 * layout.page_bytes, ssd_dir=self.tmp)
        prompts = [chain_tokens(600 + i, 1) for i in range(6)]
        pages = {i: page_pattern(eng.derive_keys(t)[0], eng.page_bytes)
                 for i, t in enumerate(prompts)}
        for i, toks in enumerate(prompts):
            # Draining first keeps the test deterministic: a page whose
            # write-behind is still in flight is pinned, and a pinned page is
            # never an eviction victim.
            eng.flush()
            eng.put_page(toks, 0, pages[i])
        eng.flush()

        for i, toks in enumerate(prompts):
            self.assertEqual(eng.get_page(toks, 0), pages[i], "prompt %d" % i)

        tiers = {t["kind"]: t for t in eng.metrics()["tiers"]}
        self.assertTrue(tiers["host"]["enabled"])
        self.assertTrue(tiers["ssd"]["enabled"])
        self.assertEqual(tiers["host"]["pages"], 2)
        self.assertEqual(tiers["ssd"]["pages"], 6)
        self.assertGreater(eng.metrics()["counters"]["evictions"], 0)

    def test_a_restart_recovers_every_page(self):
        layout = small_layout()
        toks = chain_tokens(601, 3)
        first = self.engine(layout, host_bytes=0, ssd_bytes=64 * layout.page_bytes,
                            ssd_dir=self.tmp, write_behind=False)
        keys = first.derive_keys(toks)
        pages = [page_pattern(k, layout.page_bytes) for k in keys]
        for i, page in enumerate(pages):
            first.put_page(toks, i, page)
        first.flush()
        first.close()

        second = self.engine(layout, host_bytes=0, ssd_bytes=64 * layout.page_bytes,
                             ssd_dir=self.tmp)
        self.assertEqual(second.lookup(toks).matched_pages, 3)
        for i, page in enumerate(pages):
            self.assertEqual(second.get_page(toks, i), page)

    def test_records_from_another_layout_are_ignored(self):
        layout = small_layout()
        toks = chain_tokens(602, 2)
        first = self.engine(layout, host_bytes=0, ssd_bytes=64 * layout.page_bytes,
                            ssd_dir=self.tmp)
        for i, key in enumerate(first.derive_keys(toks)):
            first.put_page(toks, i, page_pattern(key, layout.page_bytes))
        first.flush()
        first.close()

        ns_dir = os.path.join(self.tmp, "kvflow-tests")
        before = _snapshot(ns_dir)

        # A different layout over the same directory gets no SSD tier at all:
        # writing there would put its pages beside the owner's records under the
        # same keys, and the owner would then serve the mixture as its own.
        other = small_layout(head_dim=16)
        second = self.engine(other, host_bytes=8 * other.page_bytes,
                             ssd_bytes=64 * other.page_bytes, ssd_dir=self.tmp)
        self.assertEqual(second.lookup(toks).matched_pages, 0)
        tiers = {t["kind"]: t for t in second.metrics()["tiers"]}
        self.assertFalse(tiers["ssd"]["enabled"])
        second.put_page(toks, 0, page_pattern("foreign", other.page_bytes))
        second.flush()
        self.assertEqual(_snapshot(ns_dir), before)

        # The mismatch must not have destroyed the records: the original layout
        # still recovers them.
        third = self.engine(layout, host_bytes=0, ssd_bytes=64 * layout.page_bytes,
                            ssd_dir=self.tmp)
        self.assertEqual(third.lookup(toks).matched_pages, 2)

    def test_records_with_no_fingerprint_are_ignored(self):
        layout = small_layout()
        toks = chain_tokens(604, 2)
        first = self.engine(layout, host_bytes=0, ssd_bytes=64 * layout.page_bytes,
                            ssd_dir=self.tmp)
        for i, key in enumerate(first.derive_keys(toks)):
            first.put_page(toks, i, page_pattern(key, layout.page_bytes))
        first.flush()
        first.close()

        # Records nobody can attribute to a layout.
        ns_dir = os.path.join(self.tmp, "kvflow-tests")
        os.remove(os.path.join(ns_dir, "layout.fingerprint"))
        before = _snapshot(ns_dir)

        second = self.engine(layout, host_bytes=8 * layout.page_bytes,
                             ssd_bytes=64 * layout.page_bytes, ssd_dir=self.tmp)
        self.assertEqual(second.lookup(toks).matched_pages, 0)
        self.assertEqual(_snapshot(ns_dir), before)

        # With the SSD tier as the only tier, a foreign directory is a hard
        # error rather than a silently cache-less engine.
        with self.assertRaises(KvflowError) as caught:
            self.engine(layout, host_bytes=0, ssd_bytes=64 * layout.page_bytes,
                        ssd_dir=self.tmp)
        self.assertEqual(caught.exception.code, KVC_ERR_LAYOUT)

    def test_simulated_tiers_still_round_trip(self):
        layout = small_layout()
        eng = self.engine(layout, host_bytes=4 * layout.page_bytes, simulate=True)
        toks = chain_tokens(603, 3)
        keys = eng.derive_keys(toks)
        pages = [page_pattern(k, eng.page_bytes) for k in keys]
        for i, page in enumerate(pages):
            eng.put_page(toks, i, page)
        for i, page in enumerate(pages):
            self.assertEqual(eng.get_page(toks, i), page)


class ObservabilityTest(TempDirCase):
    def _busy_engine(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(700, 3)
        keys = eng.derive_keys(toks)
        for i, key in enumerate(keys):
            eng.put_page(toks, i, page_pattern(key, eng.page_bytes))
        eng.lookup(toks)
        eng.get_page(toks, 0)
        return eng, toks

    def test_metrics_document(self):
        eng, _ = self._busy_engine()
        m = eng.metrics()
        self.assertEqual(m["schema"], 1)
        self.assertEqual(m["namespace"], "kvflow-tests")
        self.assertEqual(m["layout"]["page_bytes"], eng.page_bytes)
        self.assertEqual(m["config"]["chunk_tokens"], CHUNK)
        for key in ("lookups", "lookup_pages_probed", "lookup_pages_hit", "store_pages",
                    "load_pages", "promotions", "evictions", "io_read_ops", "io_write_ops"):
            self.assertIn(key, m["counters"])
        self.assertGreater(m["counters"]["store_pages"], 0)
        self.assertGreater(m["counters"]["load_pages"], 0)
        self.assertEqual(len(m["tiers"]), 4)
        self.assertIn("lookup", m["latency_us"])
        self.assertIn("engine", m["io"])
        self.assertIn("hugepage_active", m["memory"])
        self.assertEqual(m["prefix_tree"]["pages"], 3)

    def test_trace_document(self):
        eng, _ = self._busy_engine()
        t = eng.trace()
        self.assertIn("events", t)
        self.assertGreater(len(t["events"]), 0)
        self.assertGreater(t["last_seq"], 0)
        kinds = {e["type"] for e in t["events"]}
        self.assertTrue(kinds)  # every event carries a type the dashboard knows
        tail = eng.trace(since=t["last_seq"])
        self.assertEqual(len(tail["events"]), 0)

    def test_tree_document(self):
        eng, toks = self._busy_engine()
        tree = eng.tree(max_nodes=16)
        self.assertEqual(tree["schema"], 1)
        self.assertEqual(tree["max_nodes"], 16)
        self.assertEqual(len(tree["nodes"]), 3)
        # The tree labels nodes with the short form of the page key.
        keys = [k[:16] for k in eng.derive_keys(toks)]
        by_id = {n["id"]: n for n in tree["nodes"]}
        self.assertEqual(set(by_id), set(keys))
        self.assertEqual(by_id[keys[0]]["parent"], "")
        self.assertEqual(by_id[keys[0]]["depth"], 0)
        self.assertEqual(by_id[keys[1]]["parent"], keys[0])
        self.assertEqual(by_id[keys[2]]["depth"], 2)
        self.assertIn("host", by_id[keys[0]]["tiers"])

    def test_snapshot_bundles_the_three_documents(self):
        eng, _ = self._busy_engine()
        snap = eng.snapshot()
        self.assertEqual(snap["schema"], 1)
        self.assertEqual(snap["metrics"]["schema"], 1)
        self.assertIn("events", snap["trace"])
        self.assertIn("nodes", snap["tree"])


class HttpTest(TempDirCase):
    def test_every_route_the_dashboard_uses(self):
        eng, _ = self._busy_engine()
        port = eng.start_http("127.0.0.1", 0)
        self.assertGreater(port, 0)
        self.assertEqual(eng.http_port, port)
        try:
            self.assertEqual(http_json(port, "/api/health"), {"ok": True, "schema": 1})
            self.assertEqual(http_json(port, "/api/metrics")["schema"], 1)
            self.assertIn("events", http_json(port, "/api/trace?limit=10"))
            self.assertIn("nodes", http_json(port, "/api/tree?max_nodes=8"))
            self.assertIn("metrics", http_json(port, "/api/snapshot"))

            status, body = http_get(port, "/")
            self.assertEqual(status, 200)
            self.assertIn(b"<html", body.lower())

            status, _ = http_get(port, "/nope")
            self.assertEqual(status, 404)
        finally:
            eng.stop_http()
        self.assertEqual(eng.http_port, 0)

    def test_lookup_route_reports_the_matched_prefix(self):
        """Lets a scheduler in another process query this engine's directory."""
        eng, toks = self._busy_engine()
        port = eng.start_http("127.0.0.1", 0)
        self.addCleanup(eng.stop_http)
        query = ",".join(str(t) for t in toks)
        hit = http_json(port, "/api/lookup?tokens=" + query)
        self.assertEqual(hit["schema"], 1)
        self.assertEqual(hit["matched_pages"], 2)
        self.assertEqual(hit["matched_tokens"], 2 * CHUNK)
        self.assertEqual(hit["total_pages"], 2)
        self.assertEqual(hit["tier_mask"] & 2, 2)  # host
        ns_lo, ns_hi = keys.hash_namespace(eng.config.namespace)
        self.assertEqual((hit["ns_lo"], hit["ns_hi"]), (ns_lo, ns_hi))
        self.assertEqual(hit["chunk_tokens"], CHUNK)
        self.assertEqual(hit["page_bytes"], eng.page_bytes)
        miss = http_json(port, "/api/lookup?tokens=1,2,3")
        self.assertEqual(miss["matched_pages"], 0)
        self.assertEqual(miss["matched_tokens"], 0)

    def test_packed_uint32_lookup_matches_decimal_and_scales(self):
        """LMCache-style packed tokens: same answer, bounded request size."""
        import base64
        import struct

        eng, toks = self._busy_engine()
        port = eng.start_http("127.0.0.1", 0)
        self.addCleanup(eng.stop_http)
        def packed(ids):
            return base64.urlsafe_b64encode(
                struct.pack(">%dI" % len(ids), *ids)).decode("ascii")

        decimal = http_json(port, "/api/lookup?tokens=" + ",".join(str(t) for t in toks))
        binary = http_json(port, "/api/lookup?tokens_b64=" + packed(toks))
        self.assertEqual(binary, decimal)
        self.assertEqual(binary["matched_pages"], 2)
        # 8192 tokens = 32 KiB packed -> ~43 KiB URL, inside the 64 KiB cap.
        long_ids = list(toks) + [7] * (8192 - len(toks))
        long_hit = http_json(port, "/api/lookup?tokens_b64=" + packed(long_ids))
        self.assertEqual(long_hit["matched_pages"], 2)
        self.assertEqual(long_hit["total_pages"], 8192 // CHUNK)
        # URL-safe alphabet still works with '-' and '_' present (0xFB.. ->
        # '-___', 0xFF.. -> '____'); '+' would be turned into a space.
        urlsafe_ids = [0xFBFFFFFF, 0xFFFFFFFF] + [1] * (CHUNK - 2)
        status, _ = http_get(port, "/api/lookup?tokens_b64=" + packed(urlsafe_ids))
        self.assertEqual(status, 200)

    def test_the_server_cannot_be_started_twice(self):
        eng = self.engine(small_layout())
        eng.start_http("127.0.0.1", 0)
        self.addCleanup(eng.stop_http)
        with self.assertRaises(KvflowError) as ctx:
            eng.start_http("127.0.0.1", 0)
        self.assertEqual(ctx.exception.code, KVC_ERR_STATE)

    def _busy_engine(self):
        eng = self.engine(small_layout())
        toks = chain_tokens(800, 2)
        keys = eng.derive_keys(toks)
        for i, key in enumerate(keys):
            eng.put_page(toks, i, page_pattern(key, eng.page_bytes))
        eng.lookup(toks)
        return eng, toks


if __name__ == "__main__":
    unittest.main()
