"""vLLM V1 KV connector backed by :mod:`kvflow`.

Load it through vLLM's external-connector hook, e.g.::

    KVTransferConfig(
        kv_connector="KvflowConnector",
        kv_connector_module_path="kvflow.vllm_connector",
        kv_connector_extra_config={"kvflow_host_bytes": 256 << 20},
    )

vLLM V1 splits the connector into a scheduler role (longest-prefix lookup,
metadata) and a worker role (loading/storing paged KV tensors). Those roles
can live in different processes. kvflow's engine is an in-process C++ object
with its own page directory and tiers, and its HTTP API was read-only, so this
connector splits along the same line:

* the **worker** owns the one kvflow engine and calls ``load_paged`` /
  ``store_paged`` through :class:`~kvflow.adapter_vllm.VllmAdapter`;
* the **scheduler** asks that same engine for a prefix match via
  ``GET /api/lookup?tokens_b64=...`` on its loopback HTTP server. The port is
  published in a small file so the scheduler can find an ephemeral port.

That keeps one directory, one set of tiers and one set of metrics for both
roles, without adding an RPC layer to the C++ core.

Constraints inherited from kvflow (checked at registration, not silently
violated): one KV cache group, ``chunk_tokens == vllm block_size``, dense
unquantized K/V in the block-compact ``LBHNC`` layout, and no tensor/model
parallelism that shards KV heads across ranks hosting the same engine.
``device=1`` pointers need a ``-DKVFLOW_WITH_CUDA`` build; CPU tensors use
``device=0`` and work with the default build.
"""

from __future__ import annotations

import base64
import json
import os
import re
import struct
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from . import keys
from .adapter_vllm import VllmAdapter
from .engine import Config as KvflowConfig, Engine as KvflowEngine, KvflowError, LookupResult

if TYPE_CHECKING:
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

_CONFIG_FIELDS = {f.name for f in fields(KvflowConfig)}
_EMPTY_LOOKUP = LookupResult(0, 0, 0, False, 0)

# One engine per process. The scheduler never creates one; the worker does.
_engine: KvflowEngine | None = None
_engine_pid: int | None = None


def _worker_engine(config: KvflowConfig) -> KvflowEngine:
    global _engine, _engine_pid
    pid = os.getpid()
    if _engine is None or _engine_pid != pid:
        _engine = KvflowEngine(config)
        _engine_pid = pid
    return _engine


@dataclass
class _LoadSpec:
    req_id: str
    tokens: list[int]
    block_ids: list[int]
    skip_pages: int
    matched_pages: int


@dataclass
class _StoreSpec:
    req_id: str
    tokens: list[int]
    block_ids: list[int]
    max_pages: int
    # Pages [0, skip_pages) are already in kvflow (the lookup just hit them),
    # so publishing them again would only gather bytes nobody needs. Mirrors
    # LMCache's SaveSpec.skip_leading_tokens monotonic cursor.
    skip_pages: int = 0


_LOOKUP_MS = "kvflow_lookup_duration_ms"
_EXTERNAL_HIT_TOKENS = "kvflow_external_hit_tokens"


@dataclass
class KvflowConnectorStats(KVConnectorStats):
    """Scheduler-side lookup telemetry, shaped like LMCacheMPConnectorStats.

    ``data`` is a plain dict because vLLM ships it from worker to logger
    process and rebuilds it with ``build_kv_connector_stats``.
    """

    def __post_init__(self) -> None:
        self.data.setdefault(_LOOKUP_MS, [])
        self.data.setdefault(_EXTERNAL_HIT_TOKENS, 0)

    def record_lookup(self, duration_ms: float, matched_tokens: int) -> None:
        self.data[_LOOKUP_MS].append(duration_ms)
        self.data[_EXTERNAL_HIT_TOKENS] += int(matched_tokens)

    def clone_and_reset(self) -> "KvflowConnectorStats":
        snapshot = KvflowConnectorStats(data=dict(self.data))
        self.reset()
        return snapshot

    def reset(self) -> None:
        self.data = {_LOOKUP_MS: [], _EXTERNAL_HIT_TOKENS: 0}

    def aggregate(self, other: "KVConnectorStats") -> "KVConnectorStats":
        if not isinstance(other, KvflowConnectorStats):
            raise TypeError("cannot aggregate %s" % type(other))
        self.data[_LOOKUP_MS].extend(other.data[_LOOKUP_MS])
        self.data[_EXTERNAL_HIT_TOKENS] += other.data[_EXTERNAL_HIT_TOKENS]
        return self

    def reduce(self) -> dict[str, int | float]:
        durations = self.data[_LOOKUP_MS]
        if not durations:
            return {}
        return {
            "Kvflow lookup count": len(durations),
            "Kvflow lookup avg latency (ms)": round(sum(durations) / len(durations), 3),
            "Kvflow external hit tokens": self.data[_EXTERNAL_HIT_TOKENS],
        }

    def is_empty(self) -> bool:
        return not self.data[_LOOKUP_MS]


class KvflowPromMetrics(KVConnectorPromMetrics):
    """Expose the same observations through vLLM's Prometheus registry."""

    def __init__(self, vllm_config, metric_types, labelnames, per_engine_labelvalues):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        histogram = self._histogram_cls(
            name="vllm:kvflow_lookup_duration_ms",
            documentation="kvflow external prefix lookup latency (ms).",
            labelnames=labelnames,
        )
        counter = self._counter_cls(
            name="vllm:kvflow_external_hit_tokens_total",
            documentation="Prompt tokens served from kvflow's external tiers.",
            labelnames=labelnames,
        )
        self._lookup_duration = {
            i: histogram.labels(*v) for i, v in per_engine_labelvalues.items()}
        self._hit_tokens = {
            i: counter.labels(*v) for i, v in per_engine_labelvalues.items()}

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        for duration in transfer_stats_data.get(_LOOKUP_MS, []):
            self._lookup_duration[engine_idx].observe(duration)
        hits = transfer_stats_data.get(_EXTERNAL_HIT_TOKENS, 0)
        if hits:
            self._hit_tokens[engine_idx].inc(hits)


@dataclass
class KvflowConnectorMetadata(KVConnectorMetadata):
    loads: list[_LoadSpec] = field(default_factory=list)
    stores: list[_StoreSpec] = field(default_factory=list)
    finished: set[str] = field(default_factory=set)


class KvflowConnector(KVConnectorBase_V1):
    """A synchronous, best-effort external prefix cache for vLLM V1."""

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        # kvflow copies a whole block with one memcpy per layer, so blocks must
        # be compact and layer-outermost.
        return "LBHNC"

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        # No layerwise hooks: load happens before the forward and store after.
        return False

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return KvflowConnectorStats(data=data or {})

    @classmethod
    def build_prom_metrics(cls, vllm_config, metric_types, labelnames,
                           per_engine_labelvalues):
        return KvflowPromMetrics(vllm_config, metric_types, labelnames,
                                 per_engine_labelvalues)

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        self._extra: dict[str, Any] = self._kv_transfer_config.kv_connector_extra_config
        self._block_size = vllm_config.cache_config.block_size
        self._config = self._make_config()
        self._chunk = self._config.chunk_tokens
        if self._chunk != self._block_size:
            raise ValueError(
                "kvflow chunk_tokens must equal vLLM's block_size (%d), got %d: "
                "a page has to be exactly one vLLM block so that the slot "
                "mapping and external hit tokens are both block-aligned"
                % (self._block_size, self._chunk))

        self._http_port = int(self._get("http_port", 0))
        self._port_file = str(self._get(
            "port_file",
            os.path.join(tempfile.gettempdir(),
                         "kvflow-vllm-%s.port" % self._kv_transfer_config.engine_id)))
        self._lookup_timeout = float(self._get("lookup_timeout", 0.5))
        # Packed big-endian uint32 costs 5.33 URL bytes per token, so 8192
        # tokens (~43 KiB) still fit the server's 64 KiB request-line cap.
        self._max_lookup_tokens = int(self._get("max_lookup_tokens", 8192))
        self._disable_store = bool(self._get("disable_store", False))
        self._discovered_port: int | None = None
        self._ns_lo, self._ns_hi = keys.hash_namespace(self._config.namespace)

        # Scheduler-side state.
        self._requests: dict[str, "Request"] = {}
        self._block_ids: dict[str, list[int]] = {}
        self._load_specs: dict[str, _LoadSpec] = {}
        self._skip_pages: dict[str, int] = {}
        self._hit_tiers: dict[str, list[str]] = {}
        self._hit_pages: dict[str, int] = {}
        self._stats = KvflowConnectorStats()

        # Worker-side state.
        self._adapter: VllmAdapter | None = None
        self._published: dict[str, int] = {}
        self._load_errors: set[int] = set()
        self._restore_failed: set[str] = set()

    def _get(self, key: str, default: Any) -> Any:
        return self._extra.get("kvflow_" + key, default)

    def _default_namespace(self) -> str:
        """Cache identity, analogous to LMCache's ObjectKeyIdentity fields.

        Same token ids under different weights, revisions, KV sharding or
        block geometry mean different bytes, so they must not share a key
        chain. The SSD tier also has a layout fingerprint, but host/remote
        tiers and the lookup's identity check rely on this namespace alone.
        An explicit ``kvflow_namespace`` still wins (for deliberate sharing).
        """
        mc = self._vllm_config.model_config
        pc = self._vllm_config.parallel_config
        cc = self._vllm_config.cache_config
        model = getattr(mc, "model", None) or "unknown"
        # Like LMCache's _revision_cache_token, only a resolved revision is
        # stable enough to pin; an unpinned one must not rename the namespace
        # when the branch moves.
        revision = getattr(mc, "revision", None) or "unpinned"
        parts = ["kvflow-vllm", str(model), str(revision),
                 "tp%d-pp%d-dcp%d" % (getattr(pc, "tensor_parallel_size", 1),
                                      getattr(pc, "pipeline_parallel_size", 1),
                                      getattr(pc, "decode_context_parallel_size", 1)),
                 "bs%d" % self._block_size, str(getattr(cc, "cache_dtype", "auto"))]
        # namespace is echoed unescaped in /api/metrics JSON.
        return re.sub(r"[^A-Za-z0-9._:+/@=-]", "_", ":".join(parts))

    def _make_config(self) -> KvflowConfig:
        kwargs = {
            name[len("kvflow_"):]: value
            for name, value in self._extra.items()
            if name.startswith("kvflow_") and name[len("kvflow_"):] in _CONFIG_FIELDS
        }
        kwargs.setdefault("namespace", self._default_namespace())
        kwargs.setdefault("chunk_tokens", self._block_size)
        kwargs.setdefault("host_bytes", 64 << 20)
        return KvflowConfig(**kwargs)

    # ==============================
    # HTTP lookup (scheduler role)
    # ==============================
    def _port(self) -> int | None:
        if self._discovered_port is not None:
            return self._discovered_port
        if self._http_port:
            self._discovered_port = self._http_port
            return self._discovered_port
        try:
            with open(self._port_file) as f:
                port = int(f.read().strip())
            if port > 0:
                self._discovered_port = port
        except (OSError, ValueError):
            pass
        return self._discovered_port

    def _lookup(self, tokens: list[int]) -> LookupResult:
        started = time.perf_counter()
        result = _EMPTY_LOOKUP
        try:
            result = self._lookup_http(tokens) or result
            return result
        except Exception as e:
            # A worker that has not started its server yet, or a transient
            # HTTP failure, is a cache miss: vLLM just prefill as usual.
            logger.debug("kvflow lookup unavailable: %s", e)
            return result
        finally:
            self._stats.record_lookup((time.perf_counter() - started) * 1000,
                                      result.matched_tokens)

    def _lookup_http(self, tokens: list[int]) -> LookupResult | None:
        """Returns None when the endpoint is unavailable or not ours."""
        port = self._port()
        if port is None:
            return None
        # Same packed uint32 representation LMCache hashes: fixed-size and
        # cheap to parse on the C++ side, unlike decimal ids.
        ids = [int(t) & 0xFFFFFFFF for t in tokens[:self._max_lookup_tokens]]
        packed = base64.urlsafe_b64encode(struct.pack(">%dI" % len(ids), *ids))
        url = "http://127.0.0.1:%d/api/lookup?tokens_b64=%s" % (
            port, packed.decode("ascii"))
        try:
            with urllib.request.urlopen(url, timeout=self._lookup_timeout) as resp:
                d = json.load(resp)
            if (int(d["ns_lo"]) != self._ns_lo or int(d["ns_hi"]) != self._ns_hi
                    or int(d["chunk_tokens"]) != self._chunk):
                logger.warning_once("kvflow lookup endpoint belongs to a different "
                                    "engine (namespace or chunk size mismatch)")
                return _EMPTY_LOOKUP
            return LookupResult(int(d["matched_pages"]), int(d["matched_tokens"]),
                                int(d["total_pages"]), bool(d["has_tail"]),
                                int(d["tier_mask"]))
        except Exception as e:
            # A worker that has not started its server yet, or a transient
            # HTTP failure, is a cache miss: vLLM just prefill as usual.
            logger.debug("kvflow lookup unavailable: %s", e)
            return _EMPTY_LOOKUP

    # ==============================
    # Scheduler-side methods
    # ==============================
    def on_new_request(self, request: "Request") -> None:
        self._requests[request.request_id] = request

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        # Multimodal inputs and LoRA change the KV bytes for the same token
        # ids; kvflow's chain is keyed on token ids alone, so stay out.
        if request.mm_features or request.lora_request is not None:
            return 0, False
        tokens = list(request.all_token_ids)
        if not tokens:
            return 0, False
        result = self._lookup(tokens)
        matched = min(result.matched_tokens, len(tokens))
        matched -= matched % self._chunk
        new = max(0, matched - num_computed_tokens)
        rid = request.request_id
        # Record what kvflow itself already holds, even when vLLM's local
        # prefix cache hit more tokens than that (new == 0): re-publishing
        # those pages is pure memcpy. The worker combines this with its own
        # per-request cursor, so a store never goes backwards.
        self._hit_pages[rid] = matched // self._chunk
        self._hit_tiers[rid] = result.tiers()
        if new:
            self._skip_pages[rid] = num_computed_tokens // self._chunk
        return new, False  # synchronous load

    def get_external_cache_hit_sources(
        self,
        request: "Request",
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        if num_external_tokens == 0:
            return {}
        tiers = self._hit_tiers.get(request.request_id, [])
        source = (CacheHitSource.DISK if any(t in ("ssd", "remote") for t in tiers)
                  else CacheHitSource.HOST)
        return {source: num_external_tokens}

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        if num_external_tokens <= 0:
            return
        rid = request.request_id
        skip = self._skip_pages.pop(rid, 0)
        pages = (skip * self._chunk + num_external_tokens) // self._chunk
        tokens = list(request.all_token_ids)[:pages * self._chunk]
        self._load_specs[rid] = _LoadSpec(
            rid, tokens, list(blocks.get_block_ids()[0]), skip, pages)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = KvflowConnectorMetadata(finished=set(scheduler_output.finished_req_ids))
        new_reqs = scheduler_output.scheduled_new_reqs
        cached = scheduler_output.scheduled_cached_reqs
        for req in new_reqs:
            self._block_ids[req.req_id] = list(req.block_ids[0])
        for i, rid in enumerate(cached.req_ids):
            new_blocks = cached.new_block_ids[i]
            if new_blocks and new_blocks[0]:
                self._block_ids.setdefault(rid, []).extend(new_blocks[0])

        for req in new_reqs:
            spec = self._load_specs.pop(req.req_id, None)
            if spec is not None:
                spec.block_ids = list(req.block_ids[0]) or spec.block_ids
                meta.loads.append(spec)

        if not self._disable_store:
            for rid, n_scheduled in scheduler_output.num_scheduled_tokens.items():
                request = self._requests.get(rid)
                block_ids = self._block_ids.get(rid)
                if request is None or not block_ids:
                    continue
                tokens = list(request.all_token_ids)
                n = min(len(tokens), request.num_computed_tokens + n_scheduled,
                        len(block_ids) * self._chunk)
                pages = n // self._chunk
                if pages:
                    skip = min(self._hit_pages.get(rid, 0), pages)
                    meta.stores.append(
                        _StoreSpec(rid, tokens[:pages * self._chunk],
                                   list(block_ids), pages, skip))

        for rid in meta.finished:
            self._requests.pop(rid, None)
            self._block_ids.pop(rid, None)
            self._load_specs.pop(rid, None)
            self._skip_pages.pop(rid, None)
            self._hit_tiers.pop(rid, None)
            self._hit_pages.pop(rid, None)
        return meta

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        # The scheduler is where lookups happen; workers have no observations.
        if self.role != KVConnectorRole.SCHEDULER:
            return None
        snapshot = self._stats.clone_and_reset()
        return None if snapshot.is_empty() else snapshot

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        # Stores are synchronous in wait_for_save(), so blocks can be freed now.
        return False, None

    # ==============================
    # Worker-side methods
    # ==============================
    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor"]) -> None:
        if self.role != KVConnectorRole.WORKER:
            return
        if self._adapter is not None:
            return
        groups = self._kv_cache_config.kv_cache_groups
        if len(groups) != 1 or len(self._kv_cache_config.kv_cache_tensors) != 1:
            raise ValueError(
                "KvflowConnector supports exactly one KV cache group and one "
                "KV cache tensor (got %d groups, %d tensors); hybrid/multi-group "
                "models need a per-group layout and slot mapping"
                % (len(groups), len(self._kv_cache_config.kv_cache_tensors)))
        layer_names = [n for n in self._kv_cache_config.kv_cache_tensors[0].layers
                       if n in kv_caches]
        if not layer_names or len(layer_names) != len(groups[0].layer_names):
            raise ValueError("cannot resolve all attention layers in kv_caches")

        spec = groups[0].kv_cache_specs[layer_names[0]]
        num_kv_heads = getattr(spec, "num_kv_heads", None)
        head_size = getattr(spec, "head_size", None)
        if num_kv_heads is None or head_size is None:
            raise ValueError("KvflowConnector needs a dense AttentionSpec with "
                             "num_kv_heads and head_size (got %s)" % type(spec).__name__)
        tensors = [kv_caches[n] for n in layer_names]
        first = tensors[0]
        if first.device.type not in ("cpu", "cuda"):
            raise ValueError("KvflowConnector supports cpu/cuda KV tensors, got %s"
                             % first.device.type)
        device = 1 if first.device.type == "cuda" else 0
        head_size_v = getattr(spec, "head_size_v", None)
        if head_size_v not in (None, head_size):
            raise ValueError("asymmetric K/V head sizes are not supported")

        engine = _worker_engine(self._config)
        try:
            adapter = VllmAdapter(
                engine, tensors,
                num_blocks=tuple(first.shape)[0],
                block_size=self._block_size,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                dtype_bytes=first.element_size(),
                device=device,
                layout="block-compact",
            )
        except KvflowError as e:
            if device == 1:
                raise RuntimeError(
                    "GPU KV pointers need a kvflow build with -DKVFLOW_WITH_CUDA"
                    " (and CUDA's cudaMemcpy path); this build refuses them "
                    "rather than memcpy-ing into a device address") from e
            raise
        self._adapter = adapter
        logger.info("kvflow attached to vLLM: %s", adapter.describe())

        # The scheduler may be in another process. Publish the (possibly
        # ephemeral) port for its /api/lookup calls.
        port = engine.http_port or engine.start_http("127.0.0.1", self._http_port)
        self._discovered_port = port
        tmp = self._port_file + ".%d.tmp" % os.getpid()
        with open(tmp, "w") as f:
            f.write(str(port))
        os.replace(tmp, self._port_file)
        logger.info("kvflow lookup endpoint on 127.0.0.1:%d (port file %s)",
                    port, self._port_file)

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        self._load_errors.clear()
        self._restore_failed.clear()

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        if not self.has_connector_metadata():
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, KvflowConnectorMetadata) or self._adapter is None:
            return
        for spec in meta.loads:
            try:
                self._adapter.restore(spec.tokens, spec.block_ids, spec.skip_pages)
            except (KvflowError, ValueError) as e:
                logger.warning("kvflow restore failed for %s: %s", spec.req_id, e)
                self._load_errors.update(spec.block_ids[spec.skip_pages:spec.matched_pages])
                # The hit pages may have lost a race with eviction; publish
                # them again instead of trusting the scheduler's cursor.
                self._restore_failed.add(spec.req_id)

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self, layer_name: str, kv_layer: "torch.Tensor", attn_metadata: Any, **kwargs: Any
    ) -> None:
        return

    def wait_for_save(self) -> None:
        if not self.has_connector_metadata():
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, KvflowConnectorMetadata) or self._adapter is None:
            return
        for spec in meta.stores:
            skip = (0 if spec.req_id in self._restore_failed else
                    max(self._published.get(spec.req_id, 0), spec.skip_pages))
            if skip >= spec.max_pages:
                self._published[spec.req_id] = max(
                    self._published.get(spec.req_id, 0), skip)
                continue
            try:
                self._adapter.publish(spec.tokens, spec.block_ids, skip)
                self._published[spec.req_id] = spec.max_pages
            except (KvflowError, ValueError) as e:
                # A rejected store is a future miss, not a wrong answer.
                logger.debug("kvflow publish failed for %s: %s", spec.req_id, e)
        for rid in meta.finished:
            self._published.pop(rid, None)

    def get_block_ids_with_load_errors(self) -> set[int]:
        return self._load_errors

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        return None, None

    def shutdown(self) -> None:
        if self.role == KVConnectorRole.WORKER and self._adapter is not None:
            engine = self._adapter.engine
            try:
                engine.flush()
                engine.stop_http()
            finally:
                try:
                    os.unlink(self._port_file)
                except OSError:
                    pass
