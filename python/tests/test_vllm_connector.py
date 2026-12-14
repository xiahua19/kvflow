"""The vLLM V1 connector protocol, without starting a vLLM engine.

These tests need torch and vLLM's config/connector classes, so they skip on a
plain ``make python-tests`` run. Run them in an environment that has both::

    PYTHONPATH=python python3 -m unittest discover -s python/tests -p 'test_vllm_connector.py'

They drive a real ``KvflowConnector`` in both roles against real torch tensors:
scheduler-side HTTP lookup, metadata, worker-side load and store.
"""

from __future__ import annotations

import ctypes
import os
import types
import unittest

from _support import CHUNK, TempDirCase, make_config

try:
    import torch
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.metrics.cache_hit_source import CacheHitSource
except ImportError:  # pragma: no cover - the plain kvflow test env has no torch
    torch = None

from kvflow import Engine, keys
from kvflow.engine import KvflowError
from kvflow.mock_engine import tokens_for

if torch is not None:
    import kvflow.vllm_connector as connector_mod

BLOCKS = 8
HEADS = 2
DIM = 8


def _tensors():
    return [torch.zeros((BLOCKS, HEADS, CHUNK, 2 * DIM), dtype=torch.float16)
            for _ in range(2)]


def _write(tensor, block: int, pattern: bytes) -> None:
    bb = HEADS * CHUNK * 2 * DIM * 2
    ctypes.memmove(tensor.data_ptr() + block * bb, pattern, len(pattern))


def _read(tensor, block: int) -> bytes:
    bb = HEADS * CHUNK * 2 * DIM * 2
    return ctypes.string_at(tensor.data_ptr() + block * bb, bb)


@unittest.skipUnless(torch is not None, "needs the vLLM environment (torch + vllm)")
class ConnectorProtocolTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.engine = Engine(make_config(chunk_tokens=CHUNK, host_bytes=4 << 20,
                                        hugepage=False, o_direct=False))
        self.addCleanup(self.engine.close)
        self.port = self.engine.start_http("127.0.0.1", 0)
        self.addCleanup(self.engine.stop_http)
        old_engine, old_pid = connector_mod._engine, connector_mod._engine_pid
        connector_mod._engine, connector_mod._engine_pid = self.engine, os.getpid()

        def restore():
            connector_mod._engine, connector_mod._engine_pid = old_engine, old_pid
        self.addCleanup(restore)

        self.vllm_config = VllmConfig(kv_transfer_config=KVTransferConfig(
            kv_connector="KvflowConnector", kv_role="kv_both",
            kv_connector_module_path="kvflow.vllm_connector",
            kv_connector_extra_config={
                "kvflow_namespace": "kvflow-tests",
                "kvflow_host_bytes": 4 << 20,
                "kvflow_hugepage": False,
                "kvflow_o_direct": False,
                "kvflow_http_port": self.port,
                "kvflow_port_file": os.path.join(self.tmp, "port"),
            }))
        self.vllm_config.cache_config.block_size = CHUNK
        spec = types.SimpleNamespace(num_kv_heads=HEADS, head_size=DIM, head_size_v=DIM)
        group = types.SimpleNamespace(layer_names=["l0", "l1"],
                                     kv_cache_specs={"l0": spec, "l1": spec})
        self.kv_cache_config = types.SimpleNamespace(
            kv_cache_groups=[group],
            kv_cache_tensors=[types.SimpleNamespace(layers=["l0", "l1"])])
        self.sched = connector_mod.KvflowConnector(
            self.vllm_config, KVConnectorRole.SCHEDULER, self.kv_cache_config)
        self.worker = connector_mod.KvflowConnector(
            self.vllm_config, KVConnectorRole.WORKER, self.kv_cache_config)
        self.tensors = _tensors()
        self.worker.register_kv_caches({"l0": self.tensors[0], "l1": self.tensors[1]})

    def _request(self, tokens):
        return types.SimpleNamespace(request_id="r1", all_token_ids=tokens,
                                    mm_features=[], lora_request=None,
                                    num_computed_tokens=0)

    def _output(self, block_ids, tokens):
        req = types.SimpleNamespace(req_id="r1", block_ids=(block_ids,))
        cached = types.SimpleNamespace(req_ids=[], new_block_ids=[])
        return types.SimpleNamespace(scheduled_new_reqs=[req], scheduled_cached_reqs=cached,
                                     num_scheduled_tokens={"r1": len(tokens)},
                                     finished_req_ids=set())

    def _prefill(self, tokens, blocks):
        bb = HEADS * CHUNK * 2 * DIM * 2
        patterns = []
        for p, b in enumerate(blocks):
            pattern = bytes(((p * 31 + i * 7) & 0xFF for i in range(bb)))
            for li, tensor in enumerate(self.tensors):
                _write(tensor, b, bytes(((v + li) & 0xFF for v in pattern)))
            patterns.append(pattern)
        self.worker._adapter.publish(tokens, list(range(len(blocks))))
        for tensor in self.tensors:
            for b in blocks:
                _write(tensor, b, bytes(2 * HEADS * CHUNK * DIM * 2))
        return patterns

    def test_required_layout_and_best_effort_semantics(self):
        self.assertEqual(connector_mod.KvflowConnector.get_required_kvcache_layout(
            self.vllm_config), "LBHNC")
        self.assertFalse(self.worker.requires_kv_delivery)
        self.assertFalse(self.sched.requires_piecewise_for_cudagraph({}))
        self.assertIn("block_bytes", self.worker._adapter.describe())

    def test_http_lookup_metadata_and_skipped_restore(self):
        tokens = tokens_for(42, 3 * CHUNK)
        patterns = self._prefill(tokens, [0, 1, 2])
        req = self._request(tokens)
        self.sched.on_new_request(req)

        # One page is already in vLLM's own prefix cache; kvflow has three.
        matched, load_async = self.sched.get_num_new_matched_tokens(req, CHUNK)
        self.assertEqual((matched, load_async), (2 * CHUNK, False))
        self.assertEqual(self.sched.get_external_cache_hit_sources(req, matched),
                         {CacheHitSource.HOST: matched})

        blocks = types.SimpleNamespace(get_block_ids=lambda: ([3, 4, 5],))
        self.sched.update_state_after_alloc(req, blocks, matched)
        meta = self.sched.build_connector_meta(self._output([3, 4, 5], tokens))
        self.assertEqual(len(meta.loads), 1)
        self.assertEqual(meta.loads[0].skip_pages, 1)
        self.assertEqual(meta.loads[0].matched_pages, 3)
        self.assertEqual(len(meta.stores), 1)

        self.worker.bind_connector_metadata(meta)
        self.worker.start_load_kv(None)
        bb = HEADS * CHUNK * 2 * DIM * 2
        for li, tensor in enumerate(self.tensors):
            self.assertEqual(_read(tensor, 3), bytes(bb))  # local prefix untouched
            for p, b in enumerate((4, 5), start=1):
                want = bytes(((v + li) & 0xFF for v in patterns[p]))
                self.assertEqual(_read(tensor, b), want)
        self.assertEqual(self.worker.get_block_ids_with_load_errors(), set())

        self.worker.wait_for_save()
        self.assertEqual(self.worker._published["r1"], 3)
        # All three pages were already cached by the lookup, so nothing is
        # published again (the old behaviour gathered 36 MiB per request).
        self.assertEqual(self.engine.metrics()["counters"]["store_pages"], 3)
        self.worker.clear_connector_metadata()

    def test_a_hit_skips_republishing_the_cached_prefix(self):
        """LMCache-style save cursor: only publish [hit_pages, computed)."""
        tokens = tokens_for(42, 3 * CHUNK)
        self._prefill(tokens, [0, 1, 2])
        req = self._request(tokens)
        self.sched.on_new_request(req)
        self.assertEqual(self.sched.get_num_new_matched_tokens(req, 0)[0], 3 * CHUNK)
        meta = self.sched.build_connector_meta(self._output([0, 1, 2], tokens))
        self.assertEqual(meta.stores[0].skip_pages, 3)
        before = self.engine.metrics()["counters"]["store_pages"]
        self.worker.bind_connector_metadata(meta)
        self.worker.start_load_kv(None)
        self.worker.wait_for_save()
        self.assertEqual(self.engine.metrics()["counters"]["store_pages"], before)
        self.assertEqual(self.worker._published["r1"], 3)
        self.worker.clear_connector_metadata()

    def test_a_failed_restore_falls_back_to_publishing(self):
        tokens = tokens_for(43, 3 * CHUNK)
        self._prefill(tokens, [0, 1, 2])
        req = self._request(tokens)
        self.sched.on_new_request(req)
        self.sched.get_num_new_matched_tokens(req, 0)
        blocks = types.SimpleNamespace(get_block_ids=lambda: ([0, 1, 2],))
        self.sched.update_state_after_alloc(req, blocks, 3 * CHUNK)
        meta = self.sched.build_connector_meta(self._output([0, 1, 2], tokens))
        self.assertEqual(meta.stores[0].skip_pages, 3)
        before = self.engine.metrics()["counters"]["store_pages"]
        original = self.worker._adapter.restore
        self.worker._adapter.restore = lambda *a, **k: (_ for _ in ()).throw(
            KvflowError(-4, "simulated eviction race"))
        try:
            self.worker.bind_connector_metadata(meta)
            self.worker.start_load_kv(None)
            self.assertIn("r1", self.worker._restore_failed)
            self.worker.wait_for_save()
        finally:
            self.worker._adapter.restore = original
            self.worker.clear_connector_metadata()
        self.assertEqual(self.engine.metrics()["counters"]["store_pages"], before + 3)

    def test_a_lookup_endpoint_from_another_engine_is_rejected(self):
        tokens = tokens_for(42, 3 * CHUNK)
        self._prefill(tokens, [0, 1, 2])
        req = self._request(tokens)
        self.sched.on_new_request(req)
        self.assertEqual(self.sched.get_num_new_matched_tokens(req, 0)[0], 3 * CHUNK)
        self.sched._ns_lo += 1  # stale port file, different namespace
        self.assertEqual(self.sched.get_num_new_matched_tokens(req, 0), (0, False))

    def test_multimodal_and_short_prompts_are_not_cached(self):
        tokens = tokens_for(7, 3 * CHUNK)
        mm = self._request(tokens)
        mm.mm_features = [object()]
        self.assertEqual(self.sched.get_num_new_matched_tokens(mm, 0), (0, False))
        empty = self._request([])
        self.assertEqual(self.sched.get_num_new_matched_tokens(empty, 0), (0, False))
        self.assertEqual(self.sched.get_external_cache_hit_sources(mm, 0), {})

    def test_connector_stats_and_prom_metrics(self):
        stats = connector_mod.KvflowConnectorStats()
        self.assertTrue(stats.is_empty())
        stats.record_lookup(1.5, 512)
        self.assertEqual(stats.reduce()["Kvflow lookup count"], 1)
        self.assertEqual(stats.reduce()["Kvflow external hit tokens"], 512)
        stats.aggregate(connector_mod.KvflowConnectorStats(data={
            "kvflow_lookup_duration_ms": [2.5],
            "kvflow_external_hit_tokens": 128}))
        self.assertEqual(stats.reduce()["Kvflow lookup avg latency (ms)"], 2.0)
        clone = stats.clone_and_reset()
        self.assertTrue(stats.is_empty())
        built = connector_mod.KvflowConnector.build_kv_connector_stats(clone.to_dict())
        self.assertIsInstance(built, connector_mod.KvflowConnectorStats)
        self.assertEqual(built.reduce()["Kvflow lookup count"], 2)

        from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
            KVConnectorLogging,
            KVConnectorProm,
        )

        prom_manager = KVConnectorProm(self.vllm_config, ["engine"], {0: ["test"]})
        self.assertIsInstance(prom_manager.prom_metrics, connector_mod.KvflowPromMetrics)
        prom_manager.observe(clone.to_dict())

        logging = KVConnectorLogging(self.vllm_config.kv_transfer_config)
        logging.observe(clone.to_dict())
        logging.observe(clone.to_dict())
        messages = []
        logging.log(log_fn=lambda fmt, *args: messages.append(fmt % args))
        self.assertEqual(len(messages), 1)
        self.assertIn("Kvflow external hit tokens", messages[0])

        tokens = tokens_for(42, 3 * CHUNK)
        self._prefill(tokens, [0, 1, 2])
        req = self._request(tokens)
        self.sched.on_new_request(req)
        self.sched.get_num_new_matched_tokens(req, 0)
        observed = self.sched.get_kv_connector_stats()
        self.assertIsInstance(observed, connector_mod.KvflowConnectorStats)
        self.assertEqual(observed.reduce()["Kvflow external hit tokens"], 3 * CHUNK)
        self.assertIsNone(self.sched.get_kv_connector_stats())  # clone-and-reset
        self.assertIsNone(self.worker.get_kv_connector_stats())  # worker has none

    def test_default_namespace_encodes_model_revision_and_topology(self):
        """LMCache-style cache identity: no cross-model/cross-sharding hits."""
        def make(cfg=None):
            if cfg is None:
                cfg = VllmConfig(kv_transfer_config=KVTransferConfig(
                    kv_connector="KvflowConnector", kv_role="kv_both",
                    kv_connector_module_path="kvflow.vllm_connector"))
            return cfg, connector_mod.KvflowConnector(
                cfg, KVConnectorRole.SCHEDULER, self.kv_cache_config)

        cfg, connector = make()
        ns = connector._config.namespace
        self.assertTrue(ns.startswith("kvflow-vllm:"))
        self.assertIn("tp1-pp1-dcp1", ns)
        self.assertIn("bs%d" % cfg.cache_config.block_size, ns)
        self.assertEqual((connector._ns_lo, connector._ns_hi), keys.hash_namespace(ns))

        cfg.model_config = types.SimpleNamespace(model="org/model-a",
                                                 revision="deadbeef")
        _, pinned = make(cfg)
        self.assertIn("org/model-a", pinned._config.namespace)
        self.assertIn("deadbeef", pinned._config.namespace)
        self.assertNotEqual(pinned._config.namespace, ns)

        cfg.parallel_config.tensor_parallel_size = 2
        _, sharded = make(cfg)
        self.assertIn("tp2-", sharded._config.namespace)
        self.assertNotEqual(sharded._config.namespace, pinned._config.namespace)

    def test_chunk_tokens_must_match_the_vllm_block_size(self):
        self.vllm_config.kv_transfer_config.kv_connector_extra_config["kvflow_chunk_tokens"] = 2
        self.vllm_config.cache_config.block_size = 8
        with self.assertRaises(ValueError):
            connector_mod.KvflowConnector(
                self.vllm_config, KVConnectorRole.SCHEDULER, self.kv_cache_config)

    def test_padded_layout_is_refused_at_registration(self):
        second = connector_mod.KvflowConnector(
            self.vllm_config, KVConnectorRole.WORKER, self.kv_cache_config)
        second._adapter = None
        big = torch.zeros((BLOCKS * 2, HEADS, CHUNK, 2 * DIM), dtype=torch.float16)
        padded = {"l0": big.as_strided(
                      (BLOCKS, HEADS, CHUNK, 2 * DIM),
                      (HEADS * CHUNK * 2 * DIM + 8, CHUNK * 2 * DIM, 2 * DIM, 1)),
                  "l1": self.tensors[1]}
        with self.assertRaises(ValueError):
            second.register_kv_caches(padded)


if __name__ == "__main__":
    unittest.main()
