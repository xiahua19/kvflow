// C ABI for the Python adapter.
//
// The adapter is deliberately thin: it forwards token ids, tensor base
// pointers and a slot mapping, and everything else happens here. The ABI is
// plain C so it can be bound with ctypes, with no Python headers, no build
// toolchain and no dependency on a particular torch build.
//
// See docs/api.md for the semantics callers rely on.
#ifndef KVFLOW_C_API_H_
#define KVFLOW_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kvc_engine kvc_engine_t;

typedef enum {
  KVC_OK = 0,
  KVC_ERR_INVALID = -1,
  KVC_ERR_NOMEM = -2,
  KVC_ERR_IO = -3,
  KVC_ERR_MISS = -4,
  KVC_ERR_LAYOUT = -5,
  KVC_ERR_STATE = -6,
  KVC_ERR_CHECKSUM = -7,
  KVC_ERR_UNSUPPORTED = -8
} kvc_status_t;

typedef struct {
  const char* namespace_;
  uint32_t chunk_tokens;
  uint64_t gpu_bytes;
  uint64_t host_bytes;
  uint64_t ssd_bytes;
  uint64_t remote_bytes;
  const char* ssd_dir;
  uint32_t eviction_policy;     /* 0 = lru, 1 = lfu */
  uint32_t write_behind;
  uint32_t promote_on_hit;
  uint32_t async_load;
  uint32_t trace_capacity;
  uint32_t trace_sample_every;
  uint32_t io_workers;
  uint32_t queue_depth;
  uint32_t o_direct;
  uint32_t hugepage;
  uint32_t pin_memory;
  uint32_t use_gds;
  uint32_t use_rdma;
  uint32_t simulate;
  uint64_t sim_gpu_bw_mbps;
  uint64_t sim_host_bw_mbps;
  uint64_t sim_ssd_bw_mbps;
  uint64_t sim_remote_bw_mbps;
  uint64_t sim_latency_us;
  const char* web_root;
} kvc_config_t;

typedef struct {
  uint32_t num_layers;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t block_tokens;
  uint32_t dtype_bytes;
  uint32_t kv_split;
  uint32_t device;
} kvc_layout_t;

typedef struct {
  const void** ptrs;
  uint32_t num_layers;
  uint32_t block_tokens;
  uint64_t block_bytes;
  uint32_t kv_split;
  uint32_t device;
} kvc_paged_view_t;

typedef struct {
  uint32_t matched_pages;
  uint32_t matched_tokens;
  uint32_t total_pages;
  uint32_t has_tail;
  uint32_t tier_mask;
} kvc_lookup_result_t;

void kvc_config_defaults(kvc_config_t* cfg);
kvc_engine_t* kvc_create(const kvc_config_t* cfg);
void kvc_destroy(kvc_engine_t* e);
const char* kvc_last_error(void);

int kvc_set_layout(kvc_engine_t* e, const kvc_layout_t* layout);
uint64_t kvc_page_bytes(kvc_engine_t* e);

int kvc_lookup(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens,
               kvc_lookup_result_t* out);
int kvc_lookup_keys(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens, char* out_hex,
                    size_t out_cap);

int kvc_load_paged(kvc_engine_t* e, const kvc_paged_view_t* view, const uint32_t* tokens,
                   size_t n_tokens, const int64_t* slot_mapping);
int kvc_store_paged(kvc_engine_t* e, const kvc_paged_view_t* view, const uint32_t* tokens,
                    size_t n_tokens, const int64_t* slot_mapping, uint32_t skip_pages);
int64_t kvc_submit_load_paged(kvc_engine_t* e, const kvc_paged_view_t* view,
                              const uint32_t* tokens, size_t n_tokens,
                              const int64_t* slot_mapping);
/* Restore only pages [skip_pages, matched_pages). The token chain still starts
 * at token 0, and slot_mapping still covers the whole prompt. */
int kvc_load_paged_ex(kvc_engine_t* e, const kvc_paged_view_t* view, const uint32_t* tokens,
                      size_t n_tokens, const int64_t* slot_mapping, uint32_t skip_pages);
int64_t kvc_submit_load_paged_ex(kvc_engine_t* e, const kvc_paged_view_t* view,
                                 const uint32_t* tokens, size_t n_tokens,
                                 const int64_t* slot_mapping, uint32_t skip_pages);
int kvc_wait(kvc_engine_t* e, int64_t handle);

int kvc_put_page(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens, uint32_t page_index,
                 const void* page_data, size_t len);
int kvc_get_page(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens, uint32_t page_index,
                 void* out, size_t len);

int kvc_flush(kvc_engine_t* e);
size_t kvc_metrics_json(kvc_engine_t* e, char* buf, size_t cap);
size_t kvc_trace_json(kvc_engine_t* e, char* buf, size_t cap, uint64_t since, uint32_t limit);
size_t kvc_tree_json(kvc_engine_t* e, char* buf, size_t cap, uint32_t max_nodes);
size_t kvc_snapshot_json(kvc_engine_t* e, char* buf, size_t cap);
int kvc_start_http(kvc_engine_t* e, const char* host, int port);
int kvc_stop_http(kvc_engine_t* e);
/* The port actually bound, which resolves a request for port 0. 0 when down. */
int kvc_http_port(kvc_engine_t* e);

/* Key derivation, exposed for adapters that want to label pages themselves. */
int kvc_derive_keys(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens, char* out_hex,
                    size_t out_cap);

/* Number of bytes the JSON documents need, including the terminating NUL. */
size_t kvc_metrics_json_size(kvc_engine_t* e);
size_t kvc_trace_json_size(kvc_engine_t* e, uint64_t since, uint32_t limit);
size_t kvc_tree_json_size(kvc_engine_t* e, uint32_t max_nodes);

#ifdef __cplusplus
}
#endif

#endif  // KVFLOW_C_API_H_
