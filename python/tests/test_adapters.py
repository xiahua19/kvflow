"""The two serving adapters, driven through a GPU-free mock backend.

``MockKvCache`` allocates the tensor shapes a real backend allocates and fills
pages with a pure function of the page key, so every page the engine restores
can be checked byte for byte against what prefill would have produced.
"""

from __future__ import annotations

import types
import unittest

from _support import CHUNK, Engine, KvflowError, MockKvCache, TempDirCase, make_config, small_layout

from kvflow import PagedView, SglangAdapter, VllmAdapter
from kvflow.adapter_base import tensor_itemsize, tensor_ptr, tensor_shape
from kvflow.adapter_vllm import block_ids_from_table
from kvflow.mock_engine import run_workload, tokens_for

LAYOUTS = ("vllm-split", "vllm-fused", "sglang")
BLOCKS = 96


def build(layout: str, engine: Engine, num_blocks: int = BLOCKS):
    """The mock cache plus the adapter that describes it to the engine."""
    cache = MockKvCache(num_layers=2, num_blocks=num_blocks, block_tokens=CHUNK, num_kv_heads=2,
                        head_dim=8, dtype_bytes=2, layout=layout)
    if layout == "sglang":
        adapter = SglangAdapter(engine, cache.k_buffers, cache.v_buffers,
                                pool_size=num_blocks * CHUNK, page_size=CHUNK, num_kv_heads=2,
                                head_dim=8, dtype_bytes=2)
    else:
        adapter = VllmAdapter(engine, cache.kv_caches, num_blocks=num_blocks, block_size=CHUNK,
                              num_kv_heads=2, head_size=8, dtype_bytes=2)
    return cache, adapter


class TolerantAdapter:
    """Wraps an adapter so a refused store is a counter, not an exception.

    Under eviction pressure a publish can legitimately be refused (every victim
    is pinned by an in-flight write-behind) and a restore can lose a race with
    an eviction. A serving loop copes by computing the page instead; the tests
    care that whatever *is* restored is byte-exact.
    """

    def __init__(self, adapter):
        self.adapter = adapter
        self.refused_publishes = 0
        self.lost_restores = 0

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def publish(self, tokens, block_ids, skip_pages=0):
        try:
            self.adapter.publish(tokens, block_ids, skip_pages)
        except KvflowError:
            self.refused_publishes += 1

    def restore(self, tokens, block_ids):
        try:
            self.adapter.restore(tokens, block_ids)
            return True
        except KvflowError:
            self.lost_restores += 1
            return False


class WorkloadTest(TempDirCase):
    def test_every_layout_restores_byte_exact_pages(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                eng = self.engine(small_layout(kv_split=0 if layout == "vllm-fused" else 1),
                                  host_bytes=4 << 20)
                cache, adapter = build(layout, eng)
                stats = run_workload(eng, adapter, cache, requests=40, system_prompts=4,
                                     system_tokens=64, max_suffix_tokens=64)
                self.assertEqual(stats.mismatched_pages, 0)
                self.assertGreater(stats.restored_pages, 0)
                self.assertGreater(stats.verified_pages, 0)
                self.assertGreater(stats.computed_pages, 0)
                self.assertGreater(stats.hit_rate, 0.0)

    def test_the_adapter_geometry_matches_the_engine(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                eng = self.engine(small_layout(kv_split=0 if layout == "vllm-fused" else 1))
                cache, adapter = build(layout, eng)
                d = adapter.describe()
                self.assertEqual(d["num_layers"], 2)
                self.assertEqual(d["num_kv_heads"], 2)
                self.assertEqual(d["head_dim"], 8)
                self.assertEqual(d["block_tokens"], CHUNK)
                self.assertEqual(d["dtype_bytes"], 2)
                self.assertEqual(d["page_bytes"], eng.page_bytes)
                self.assertEqual(d["block_bytes"], adapter.layout.block_bytes)
                self.assertEqual(d["pointers"], 4 if d["kv_split"] else 2)
                self.assertEqual(d["backend"], "sglang" if layout == "sglang" else "vllm")

    def test_a_second_engine_refuses_a_different_layout(self):
        eng = self.engine(small_layout(kv_split=1))
        cache, _ = build("vllm-split", eng)
        with self.assertRaises(KvflowError):
            VllmAdapter(eng, cache.kv_caches, num_blocks=BLOCKS, block_size=CHUNK, num_kv_heads=2,
                        head_size=8, dtype_bytes=2, layout="fused")


class PressureTest(TempDirCase):
    def _run(self, layout: str, requests: int = 120):
        eng = self.engine(small_layout(kv_split=0 if layout == "vllm-fused" else 1),
                          host_bytes=64 * 1024, ssd_bytes=512 * 1024, ssd_dir=self.tmp)
        cache, raw = build(layout, eng, num_blocks=256)
        adapter = TolerantAdapter(raw)
        systems = [tokens_for(1000 + i, 64) for i in range(6)]
        restored = verified = mismatched = computed = 0

        for r in range(requests):
            tokens = systems[r % len(systems)] + tokens_for(5000 + r, 1 + (r * 37) % 96)
            pages = len(tokens) // CHUNK
            if pages == 0:
                continue
            keys = eng.derive_keys(tokens)
            hit = raw.lookup(tokens)
            blocks = cache.allocate(-(-len(tokens) // CHUNK))
            try:
                matched = hit.matched_pages
                if matched > 0:
                    for p in range(matched):
                        cache.poison(blocks[p])
                    if not adapter.restore(tokens, blocks):
                        matched = 0  # evicted between lookup and restore
                    for p in range(matched):
                        if cache.verify_page(blocks[p], keys[p]):
                            verified += 1
                        else:
                            mismatched += 1
                    restored += matched
                for p in range(matched, pages):
                    cache.fill_page(blocks[p], keys[p])
                    computed += 1
                adapter.publish(tokens, blocks, matched)
            finally:
                cache.release(blocks)

        eng.flush()
        counters = eng.metrics()["counters"]
        return eng, adapter, (restored, verified, mismatched, computed), counters

    def test_eviction_pressure_never_produces_a_wrong_page(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                eng, adapter, (restored, verified, mismatched, computed), counters = \
                    self._run(layout)
                self.assertEqual(mismatched, 0)
                self.assertEqual(verified, restored)
                self.assertGreater(restored, 0)
                self.assertGreater(computed, 0)
                self.assertGreater(counters["evictions"], 0)

    def test_promotion_happens_when_a_slow_tier_page_is_hit(self):
        eng, adapter, _, counters = self._run("vllm-split")
        self.assertGreater(counters["promotions"], 0)
        self.assertGreater(counters["io_read_ops"] + counters["io_write_ops"], 0)
        self.assertGreaterEqual(adapter.refused_publishes, 0)
        self.assertGreaterEqual(adapter.lost_restores, 0)


class AdapterShapeTest(TempDirCase):
    def test_vllm_detects_both_tensor_shapes(self):
        split_eng = self.engine(small_layout(kv_split=1))
        _, split = build("vllm-split", split_eng)
        self.assertEqual(split.plane_layout, "split-planes")
        self.assertTrue(split.layout.kv_split)

        fused_eng = self.engine(small_layout(kv_split=0))
        _, fused = build("vllm-fused", fused_eng)
        self.assertEqual(fused.plane_layout, "fused")
        self.assertFalse(fused.layout.kv_split)

    def test_vllm_accepts_k_v_pairs(self):
        eng = self.engine()
        cache = MockKvCache(num_layers=2, num_blocks=BLOCKS, block_tokens=CHUNK, num_kv_heads=2,
                            head_dim=8, dtype_bytes=2, layout="sglang")
        pairs = list(zip(cache.k_buffers, cache.v_buffers))
        adapter = VllmAdapter(eng, pairs, BLOCKS, CHUNK, 2, 8)
        self.assertEqual(adapter.plane_layout, "split-planes")
        self.assertEqual(len(adapter.view.ptrs), 4)
        self.assertEqual(adapter.view.ptrs[0], cache.k_buffers[0].data_ptr())
        self.assertEqual(adapter.view.ptrs[1], cache.v_buffers[0].data_ptr())

    def test_vllm_split_planes_point_past_the_k_plane(self):
        eng = self.engine()
        cache, adapter = build("vllm-split", eng)
        plane_bytes = BLOCKS * CHUNK * 2 * 8 * 2
        self.assertEqual(adapter.view.ptrs[0], cache.kv_caches[0].data_ptr())
        self.assertEqual(adapter.view.ptrs[1], cache.kv_caches[0].data_ptr() + plane_bytes)

    def test_vllm_refuses_a_shape_it_cannot_classify(self):
        eng = self.engine()
        cache = MockKvCache(num_layers=1, num_blocks=8, block_tokens=CHUNK, num_kv_heads=2,
                            head_dim=8, dtype_bytes=2, layout="vllm-fused")
        with self.assertRaises(ValueError):
            VllmAdapter(eng, cache.kv_caches, 4, CHUNK, 2, 8)
        with self.assertRaises(ValueError):
            VllmAdapter(eng, [], BLOCKS, CHUNK, 2, 8)

    def test_sglang_validates_its_buffers(self):
        eng = self.engine()
        cache = MockKvCache(num_layers=2, num_blocks=BLOCKS, block_tokens=CHUNK, num_kv_heads=2,
                            head_dim=8, dtype_bytes=2, layout="sglang")
        with self.assertRaises(ValueError):
            SglangAdapter(eng, cache.k_buffers, cache.v_buffers[:1], BLOCKS * CHUNK, CHUNK, 2, 8)
        with self.assertRaises(ValueError):
            SglangAdapter(eng, [], [], BLOCKS * CHUNK, CHUNK, 2, 8)

    def test_paged_view_counts_pointers(self):
        with self.assertRaises(ValueError):
            PagedView([1, 2, 3], num_layers=2, block_tokens=CHUNK, block_bytes=64, kv_split=True)
        with self.assertRaises(ValueError):
            PagedView([1, 2], num_layers=2, block_tokens=CHUNK, block_bytes=64, kv_split=True)
        view = PagedView([100, 200, 300, 400], num_layers=2, block_tokens=CHUNK, block_bytes=64,
                         kv_split=True)
        self.assertEqual(view.block_ptr(1, 1, 3), 400 + 3 * 64)
        fused = PagedView([100, 200], num_layers=2, block_tokens=CHUNK, block_bytes=64)
        self.assertEqual(fused.block_ptr(1, 0, 2), 200 + 2 * 64)


class SlotMappingTest(TempDirCase):
    def test_slot_mapping_follows_the_block_table(self):
        eng = self.engine(small_layout(kv_split=1))
        _, adapter = build("vllm-split", eng)
        self.assertEqual(adapter.slot_mapping([5, 9], 2 * CHUNK),
                         [5 * CHUNK + i for i in range(CHUNK)]
                         + [9 * CHUNK + i for i in range(CHUNK)])
        # A partial tail occupies the start of the next block.
        mapping = adapter.slot_mapping([3, 4], CHUNK + 4)
        self.assertEqual(mapping[:CHUNK], [3 * CHUNK + i for i in range(CHUNK)])
        self.assertEqual(mapping[CHUNK:], [4 * CHUNK + i for i in range(4)])

    def test_a_short_block_table_is_a_value_error(self):
        eng = self.engine(small_layout(kv_split=1))
        _, adapter = build("vllm-split", eng)
        with self.assertRaises(ValueError):
            adapter.slot_mapping([1], 2 * CHUNK)

    def test_block_ids_from_a_table_row(self):
        row = [7, 8, 9, 10]
        self.assertEqual(block_ids_from_table(row, CHUNK, CHUNK), [7])
        self.assertEqual(block_ids_from_table(row, CHUNK + 1, CHUNK), [7, 8])
        self.assertEqual(block_ids_from_table(row, 0, CHUNK), [])


class TensorHelperTest(unittest.TestCase):
    def test_tensor_ptr_prefers_data_ptr(self):
        cache = MockKvCache(num_layers=1, num_blocks=4, block_tokens=CHUNK, num_kv_heads=2,
                            head_dim=8, dtype_bytes=2)
        self.assertEqual(tensor_ptr(cache.kv_caches[0]), cache.kv_caches[0].data_ptr())

    def test_tensor_ptr_falls_back_to_a_numpy_style_buffer(self):
        fake = types.SimpleNamespace(ctypes=types.SimpleNamespace(data=0x1234))
        self.assertEqual(tensor_ptr(fake), 0x1234)
        with self.assertRaises(TypeError):
            tensor_ptr(object())

    def test_tensor_shape_and_itemsize(self):
        cache = MockKvCache(num_layers=1, num_blocks=4, block_tokens=CHUNK, num_kv_heads=2,
                            head_dim=8, dtype_bytes=2)
        t = cache.kv_caches[0]
        self.assertEqual(tensor_shape(t), t.shape)
        self.assertEqual(tensor_itemsize(t, 4), 2)
        self.assertEqual(tensor_itemsize(types.SimpleNamespace(itemsize=4), 2), 4)
        self.assertEqual(tensor_itemsize(object(), 2), 2)


if __name__ == "__main__":
    unittest.main()
