// C ABI implementation. Every entry point is a thin translation of the C++
// engine plus an exception boundary: nothing may unwind into a Python caller.
#include "kvflow/c_api.h"

#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "kvflow/chunking.h"
#include "kvflow/common.h"
#include "kvflow/engine.h"
#include "kvflow/hash.h"

struct kvc_engine {
  std::unique_ptr<kvflow::KvFlow> flow;
  std::vector<const void*> ptrs;
  std::string scratch;
};

namespace {

using kvflow::EngineConfig;
using kvflow::KvFlow;
using kvflow::Status;

template <typename F>
int Guard(F&& fn) {
  try {
    return fn();
  } catch (const std::bad_alloc&) {
    kvflow::SetLastError("out of memory");
    return KVC_ERR_NOMEM;
  } catch (const std::exception& e) {
    kvflow::SetLastError(e.what());
    return KVC_ERR_INVALID;
  } catch (...) {
    kvflow::SetLastError("unknown error");
    return KVC_ERR_INVALID;
  }
}

int StatusToCode(const Status& st) {
  if (st.ok()) return KVC_OK;
  kvflow::SetLastError(st.msg);
  switch (st.code) {
    case kvflow::StatusCode::Invalid: return KVC_ERR_INVALID;
    case kvflow::StatusCode::NoMem: return KVC_ERR_NOMEM;
    case kvflow::StatusCode::Io: return KVC_ERR_IO;
    case kvflow::StatusCode::Miss: return KVC_ERR_MISS;
    case kvflow::StatusCode::Layout: return KVC_ERR_LAYOUT;
    case kvflow::StatusCode::State: return KVC_ERR_STATE;
    case kvflow::StatusCode::Checksum: return KVC_ERR_CHECKSUM;
    case kvflow::StatusCode::Unsupported: return KVC_ERR_UNSUPPORTED;
    default: return KVC_ERR_INVALID;
  }
}

// Copies a JSON document into the caller's buffer. The return value is always
// the number of bytes the document needs, including the terminating NUL, so a
// caller can size its buffer with one call and fill it with the next.
size_t CopyOut(const std::string& doc, char* buf, size_t cap) {
  size_t need = doc.size() + 1;
  if (buf != nullptr && cap > 0) {
    size_t n = doc.size() < cap - 1 ? doc.size() : cap - 1;
    std::memcpy(buf, doc.data(), n);
    buf[n] = '\0';
  }
  return need;
}

kvflow::PagedView ToView(kvc_engine_t* e, const kvc_paged_view_t* v) {
  kvflow::PagedView view;
  if (v == nullptr) return view;
  e->ptrs.assign(v->ptrs, v->ptrs + (v->kv_split ? v->num_layers * 2 : v->num_layers));
  view.ptrs = e->ptrs.data();
  view.num_layers = v->num_layers;
  view.block_tokens = v->block_tokens;
  view.block_bytes = v->block_bytes;
  view.kv_split = v->kv_split;
  view.device = v->device;
  return view;
}

}  // namespace

extern "C" {

void kvc_config_defaults(kvc_config_t* cfg) {
  if (cfg == nullptr) return;
  std::memset(cfg, 0, sizeof(*cfg));
  cfg->namespace_ = "kvflow";
  cfg->chunk_tokens = 16;
  cfg->host_bytes = 0;
  cfg->ssd_bytes = 0;
  cfg->gpu_bytes = 0;
  cfg->remote_bytes = 0;
  cfg->ssd_dir = nullptr;
  cfg->eviction_policy = 0;
  cfg->write_behind = 1;
  cfg->promote_on_hit = 1;
  cfg->async_load = 1;
  cfg->trace_capacity = 4096;
  cfg->trace_sample_every = 1;
  cfg->io_workers = 0;
  cfg->queue_depth = 256;
  cfg->o_direct = 1;
  cfg->hugepage = 1;
  cfg->pin_memory = 0;
  cfg->use_gds = 0;
  cfg->use_rdma = 0;
  cfg->simulate = 0;
  cfg->sim_gpu_bw_mbps = 24000;
  cfg->sim_host_bw_mbps = 12000;
  cfg->sim_ssd_bw_mbps = 3200;
  cfg->sim_remote_bw_mbps = 1000;
  cfg->sim_latency_us = 0;
  cfg->web_root = nullptr;
}

kvc_engine_t* kvc_create(const kvc_config_t* cfg) {
  if (cfg == nullptr) {
    kvflow::SetLastError("null config");
    return nullptr;
  }
  try {
    EngineConfig c;
    c.ns = cfg->namespace_ != nullptr ? cfg->namespace_ : "kvflow";
    c.chunk_tokens = cfg->chunk_tokens != 0 ? cfg->chunk_tokens : 16;
    c.tier_bytes[0] = cfg->gpu_bytes;
    c.tier_bytes[1] = cfg->host_bytes;
    c.tier_bytes[2] = cfg->ssd_bytes;
    c.tier_bytes[3] = cfg->remote_bytes;
    c.ssd_dir = cfg->ssd_dir != nullptr ? cfg->ssd_dir : "";
    c.policy = cfg->eviction_policy == 1 ? kvflow::EvictionPolicy::Lfu
                                         : kvflow::EvictionPolicy::Lru;
    c.write_behind = cfg->write_behind != 0;
    c.promote_on_hit = cfg->promote_on_hit != 0;
    c.async_load = cfg->async_load != 0;
    c.trace_capacity = cfg->trace_capacity;
    c.trace_sample_every = cfg->trace_sample_every == 0 ? 1 : cfg->trace_sample_every;
    c.io_workers = cfg->io_workers;
    c.queue_depth = cfg->queue_depth == 0 ? 256 : cfg->queue_depth;
    c.o_direct = cfg->o_direct != 0;
    c.hugepage = cfg->hugepage != 0;
    c.pin_memory = cfg->pin_memory != 0;
    c.use_gds = cfg->use_gds != 0;
    c.use_rdma = cfg->use_rdma != 0;
    c.simulate = cfg->simulate != 0;
    c.sim_bw_mbps[0] = cfg->sim_gpu_bw_mbps;
    c.sim_bw_mbps[1] = cfg->sim_host_bw_mbps;
    c.sim_bw_mbps[2] = cfg->sim_ssd_bw_mbps;
    c.sim_bw_mbps[3] = cfg->sim_remote_bw_mbps;
    c.sim_latency_us = cfg->sim_latency_us;
    c.web_root = cfg->web_root != nullptr ? cfg->web_root : "";

    Status st;
    std::unique_ptr<KvFlow> flow = KvFlow::Create(c, &st);
    if (flow == nullptr) {
      kvflow::SetLastError(st.msg);
      return nullptr;
    }
    kvc_engine_t* e = new kvc_engine();
    e->flow = std::move(flow);
    return e;
  } catch (const std::exception& ex) {
    kvflow::SetLastError(ex.what());
    return nullptr;
  } catch (...) {
    kvflow::SetLastError("unknown error");
    return nullptr;
  }
}

void kvc_destroy(kvc_engine_t* e) {
  if (e == nullptr) return;
  try {
    e->flow.reset();
    delete e;
  } catch (...) {
    // Destruction must never throw into the caller.
  }
}

const char* kvc_last_error(void) { return kvflow::LastError(); }

int kvc_set_layout(kvc_engine_t* e, const kvc_layout_t* layout) {
  if (e == nullptr || layout == nullptr) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    kvflow::KvLayout l;
    l.num_layers = layout->num_layers;
    l.num_kv_heads = layout->num_kv_heads;
    l.head_dim = layout->head_dim;
    l.block_tokens = layout->block_tokens;
    l.dtype_bytes = layout->dtype_bytes;
    l.kv_split = layout->kv_split;
    l.device = layout->device;
    return StatusToCode(e->flow->SetLayout(l));
  });
}

uint64_t kvc_page_bytes(kvc_engine_t* e) {
  if (e == nullptr) return 0;
  return e->flow->page_bytes();
}

int kvc_lookup(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens,
               kvc_lookup_result_t* out) {
  if (e == nullptr || out == nullptr || (tokens == nullptr && n_tokens > 0)) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    kvflow::LookupResult r =
        e->flow->Lookup(std::span<const uint32_t>(tokens, n_tokens), std::string_view());
    out->matched_pages = r.matched_pages;
    out->matched_tokens = r.matched_tokens;
    out->total_pages = r.total_pages;
    out->has_tail = r.has_tail;
    out->tier_mask = r.tier_mask;
    return KVC_OK;
  });
}

int kvc_lookup_keys(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens, char* out_hex,
                    size_t out_cap) {
  if (e == nullptr || out_hex == nullptr || out_cap == 0) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    kvflow::LookupResult r =
        e->flow->Lookup(std::span<const uint32_t>(tokens, n_tokens), std::string_view());
    size_t written = 0;
    for (const kvflow::Key128& key : r.keys) {
      std::string hex = kvflow::KeyToHex(key);
      if (written + hex.size() + 1 > out_cap) break;
      std::memcpy(out_hex + written, hex.data(), hex.size());
      written += hex.size();
    }
    out_hex[written] = '\0';
    return KVC_OK;
  });
}

int kvc_derive_keys(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens, char* out_hex,
                    size_t out_cap) {
  if (e == nullptr || out_hex == nullptr || out_cap == 0) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    const kvflow::EngineConfig& cfg = e->flow->config();
    kvflow::KeyChain chain = kvflow::DeriveChain(
        std::span<const uint32_t>(tokens, n_tokens), cfg.chunk_tokens,
        kvflow::HashNamespace(cfg.ns));
    size_t written = 0;
    for (const kvflow::Key128& key : chain.keys) {
      std::string hex = kvflow::KeyToHex(key);
      if (written + hex.size() + 1 > out_cap) break;
      std::memcpy(out_hex + written, hex.data(), hex.size());
      written += hex.size();
    }
    out_hex[written] = '\0';
    return KVC_OK;
  });
}

int kvc_load_paged(kvc_engine_t* e, const kvc_paged_view_t* view, const uint32_t* tokens,
                   size_t n_tokens, const int64_t* slot_mapping) {
  if (e == nullptr || view == nullptr) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    kvflow::PagedView v = ToView(e, view);
    return StatusToCode(
        e->flow->LoadPaged(v, std::span<const uint32_t>(tokens, n_tokens), slot_mapping,
                           std::string_view()));
  });
}

int kvc_store_paged(kvc_engine_t* e, const kvc_paged_view_t* view, const uint32_t* tokens,
                    size_t n_tokens, const int64_t* slot_mapping, uint32_t skip_pages) {
  if (e == nullptr || view == nullptr) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    kvflow::PagedView v = ToView(e, view);
    return StatusToCode(
        e->flow->StorePaged(v, std::span<const uint32_t>(tokens, n_tokens), slot_mapping,
                            skip_pages, std::string_view()));
  });
}

int kvc_load_paged_ex(kvc_engine_t* e, const kvc_paged_view_t* view, const uint32_t* tokens,
                      size_t n_tokens, const int64_t* slot_mapping, uint32_t skip_pages) {
  if (e == nullptr || view == nullptr) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    kvflow::PagedView v = ToView(e, view);
    return StatusToCode(
        e->flow->LoadPaged(v, std::span<const uint32_t>(tokens, n_tokens), slot_mapping,
                           std::string_view(), skip_pages));
  });
}

int64_t kvc_submit_load_paged_ex(kvc_engine_t* e, const kvc_paged_view_t* view,
                                 const uint32_t* tokens, size_t n_tokens,
                                 const int64_t* slot_mapping, uint32_t skip_pages) {
  if (e == nullptr || view == nullptr) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  try {
    kvflow::PagedView v = ToView(e, view);
    return e->flow->SubmitLoadPaged(v, std::span<const uint32_t>(tokens, n_tokens),
                                    slot_mapping, std::string_view(), skip_pages);
  } catch (const std::exception& ex) {
    kvflow::SetLastError(ex.what());
    return KVC_ERR_INVALID;
  } catch (...) {
    kvflow::SetLastError("unknown error");
    return KVC_ERR_INVALID;
  }
}

int64_t kvc_submit_load_paged(kvc_engine_t* e, const kvc_paged_view_t* view,
                              const uint32_t* tokens, size_t n_tokens,
                              const int64_t* slot_mapping) {
  if (e == nullptr || view == nullptr) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  try {
    kvflow::PagedView v = ToView(e, view);
    return e->flow->SubmitLoadPaged(v, std::span<const uint32_t>(tokens, n_tokens), slot_mapping,
                                    std::string_view());
  } catch (const std::exception& ex) {
    kvflow::SetLastError(ex.what());
    return KVC_ERR_INVALID;
  } catch (...) {
    kvflow::SetLastError("unknown error");
    return KVC_ERR_INVALID;
  }
}

int kvc_wait(kvc_engine_t* e, int64_t handle) {
  if (e == nullptr) {
    kvflow::SetLastError("null engine");
    return KVC_ERR_INVALID;
  }
  return Guard([&] { return StatusToCode(e->flow->Wait(handle)); });
}

int kvc_put_page(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens, uint32_t page_index,
                 const void* page_data, size_t len) {
  if (e == nullptr || page_data == nullptr) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    return StatusToCode(e->flow->PutPage(std::span<const uint32_t>(tokens, n_tokens), page_index,
                                         page_data, len, std::string_view()));
  });
}

int kvc_get_page(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens, uint32_t page_index,
                 void* out, size_t len) {
  if (e == nullptr || out == nullptr) {
    kvflow::SetLastError("null argument");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    return StatusToCode(e->flow->GetPage(std::span<const uint32_t>(tokens, n_tokens), page_index,
                                         out, len, std::string_view()));
  });
}

int kvc_flush(kvc_engine_t* e) {
  if (e == nullptr) {
    kvflow::SetLastError("null engine");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    e->flow->Flush();
    return KVC_OK;
  });
}

size_t kvc_metrics_json(kvc_engine_t* e, char* buf, size_t cap) {
  if (e == nullptr) return 0;
  try {
    return CopyOut(e->flow->MetricsJson(), buf, cap);
  } catch (...) {
    return 0;
  }
}

size_t kvc_trace_json(kvc_engine_t* e, char* buf, size_t cap, uint64_t since, uint32_t limit) {
  if (e == nullptr) return 0;
  try {
    return CopyOut(e->flow->TraceJson(since, limit), buf, cap);
  } catch (...) {
    return 0;
  }
}

size_t kvc_tree_json(kvc_engine_t* e, char* buf, size_t cap, uint32_t max_nodes) {
  if (e == nullptr) return 0;
  try {
    return CopyOut(e->flow->TreeJson(max_nodes), buf, cap);
  } catch (...) {
    return 0;
  }
}

size_t kvc_snapshot_json(kvc_engine_t* e, char* buf, size_t cap) {
  if (e == nullptr) return 0;
  try {
    return CopyOut(e->flow->SnapshotJson(), buf, cap);
  } catch (...) {
    return 0;
  }
}

size_t kvc_metrics_json_size(kvc_engine_t* e) { return kvc_metrics_json(e, nullptr, 0); }

size_t kvc_trace_json_size(kvc_engine_t* e, uint64_t since, uint32_t limit) {
  return kvc_trace_json(e, nullptr, 0, since, limit);
}

size_t kvc_tree_json_size(kvc_engine_t* e, uint32_t max_nodes) {
  return kvc_tree_json(e, nullptr, 0, max_nodes);
}

int kvc_start_http(kvc_engine_t* e, const char* host, int port) {
  if (e == nullptr) {
    kvflow::SetLastError("null engine");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    return StatusToCode(e->flow->StartHttp(host != nullptr ? host : "127.0.0.1", port));
  });
}

int kvc_http_port(kvc_engine_t* e) {
  if (e == nullptr) return 0;
  return e->flow->HttpPort();
}

int kvc_stop_http(kvc_engine_t* e) {
  if (e == nullptr) {
    kvflow::SetLastError("null engine");
    return KVC_ERR_INVALID;
  }
  return Guard([&] {
    e->flow->StopHttp();
    return KVC_OK;
  });
}

}  // extern "C"
