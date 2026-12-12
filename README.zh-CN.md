# kvflow

简体中文 | [English](README.md)

为分页式 LLM serving 提供 Prompt-KV 复用，采用 GPU → CPU → SSD 分层（tiering）。

kvflow 是一个位于 serving engine 与其 KV cache 之间的 C++ 库。
它把 prompt 哈希成一条由固定大小 page 组成的链，把这些 page 保存在
多层（multi-tier）cache 中，并把后端可以跳过重算的最长 prefix 交给后端。
在 kvflow 与 vLLM/SGLang 之间只有一个很薄的 Python
adapter：它只转发 token ids、tensor base pointers 和一个 slot mapping，
别无其他。Prefix 匹配、分层（tiering）、eviction、IO 调度和
可观测性（observability）全部在 C++ 中完成。

```
vLLM / SGLang worker
        │  tokens, block table, tensor base pointers
        ▼
python/kvflow  (ctypes, ~850 lines, no torch/numpy import)
        │  C ABI
        ▼
libkvflow      page keys · directory · tiers · IO pipeline · HTTP dashboard
        │
        ├─ gpu     device memory (needs a CUDA build)
        ├─ host    2 MiB-aligned arena, MADV_HUGEPAGE, optional mlock
        ├─ ssd     slotted segments, CRC32C, O_DIRECT
        └─ remote  one-sided region (POSIX shm today; RDMA when available)
```

## 快速开始

```sh
make lib tests demo                 # build the library, the C++ tests, the demo
./build/kvflow_tests                # 45 tests
./build/kvflow_demo --requests 200 --simulate --port 8080
```

该 demo 运行一个模拟的 serving 工作负载（共享的 system prompts、每请求各自的
suffixes），逐字节校验每一个被恢复的 page，然后在
`http://127.0.0.1:8080/` 提供 dashboard 服务。

同样的负载通过 Python adapter 和 mock backend 运行：

```sh
PYTHONPATH=python python3 -m kvflow.cli --layout vllm-split --requests 200 \
    --host-bytes 1048576 --ssd-bytes 4194304 --simulate --port 8080
```

`--layout` 还接受 `vllm-fused` 和 `sglang`。每种 layout 都逐字节校验：
恢复出来的 page 必须等于 prefill 本应产生的结果。

测试：

```sh
make tests          # C++ unit + property tests
make python-tests   # 64 tests through the ctypes layer and both adapters
make bench          # CPU data-plane comparison against nano-lmcache's core cache
make web-tests      # the dashboard's own headless tests + a live-payload pass
```

## 工作原理

**Page 与 key。** prompt 被切成每个含 `chunk_tokens` 个 token 的 page；
不完整的尾部从不参与 key 计算，因为它的 KV 依赖于不构成可复用边界的 token。
Page *i* 的 key 是
`H(namespace, key[i-1], tokens of page i)`，因此一个 key 标识的是整个 prefix，
而不只是一段 token。一次 lookup 推导出这条链、沿链遍历，并在
所有 tier 中都缺失的第一个 page 处停下 —— 这正是命中（hit）始终为
连续、可复用 prefix 的原因。

**Directory（目录）。** 一个 `PageDirectory` 拥有所有 page，并为持有副本的每个 tier 记录一个位置。
两条规则让它既廉价又安全：

* *Prefix safety（per tier）。* 只有当某个 tier 中没有任何 child 持有副本时，
  page 才会从该 tier 被 evict，因此一个 tier 绝不会保留其父 page 已被丢弃的 page。
  这条规则刻意按 tier 生效：如果某 page 的 children 全部位于更慢的 tier，
  它在这里仍然是可 evict 的，这正是一个小容量 tier 不会被
  可能永远无法回收的 page 填满的原因。
* *No orphans（无孤儿）。* 仍拥有 children 的 page 的最后一个副本永不被
  evict，而父 page 未被缓存的 store 会被拒绝，因此 child 永远不可能在其
  父 page 不存在的状态下可达。

Eviction 顺序由每个 tier 一个惰性重排 key（lazily re-keyed）的最小堆维护。
堆条目携带该 page score 的一个快照；由于 recency 与 frequency 只会递增，
被弹出的条目若其当前 score 仍等于快照，就是真正的最小值，而
score 已变化的条目只需重新入堆。这样既保持精确的 LRU/LFU 顺序，
又让 recency 更新保持 lock-free。

**Lock-free 的 match 路径。** 探测一个 key 时读取由 seqlock 发布的快照，
并用原子操作递增 recency，因此 scheduler 可以在 worker 执行 publish、promote
和 evict 的同时匹配 prompt。只有 load 路径会加锁，而且只是为了 pin 住
它即将读取字节的那些 page。

**Tier 与 IO。** 内存 tier 是在 2 MiB 对齐、经过 hugepage 建议（hugepage-advised）的
内存之上，配合 lock-free free list 构建的 slab arena。SSD tier 是一个分槽（slotted）日志，
每条记录带 CRC32C 并采用 O_DIRECT，启动时通过扫描 segment 完成恢复。
IO pipeline 优先使用 `io_uring`（直接使用 raw syscall，运行时探测，
在内核允许时使用 registered buffers 与 fixed files），并回退到 POSIX 线程池；
两者位于同一接口之后，因此无论走哪条路径，上层都同样被覆盖到。
`--simulate` 模式把每个 tier 限速到一个可信的设备速度，tiering 行为就是这样在
没有硬件的条件下被测试的。

**Write-behind 与 promotion。** 快速 tier 同步写入；慢速 tier
由后台队列写入，并在写入落地前保持其容量已被预留。
命中慢速 tier 时会把数据复制到更快的 tier，且只有在确有空间后
才把这次复制记到父 page 上，因此一次 promotion 永远不会
让 child 变成孤儿。

**Recovery（恢复）。** 启动时，SSD 记录被按父 page 优先的顺序
重放进 directory。segment 旁边的 `layout.fingerprint` 文件
记录了写入它们的 KV geometry。同一个 page key
在不同 layout 下意味着不同的字节，因此对一个携带其他 layout 的
fingerprint —— 或记录完全没有 fingerprint —— 的目录，
一律保持逐字节不动：该 tier 永不被创建，不向其中写入任何内容，
engine 依靠其余 tier 运行。这个检查发生在 tier 存在之前，
因为创建它本身就已经会写 segment；一个只读取外来目录的 layout，
仍然会污染（poison）该目录，使其对拥有它的 layout 不可用。

## 组合使用的技术

| 技术 | 位置 | 原因 |
| --- | --- | --- |
| Seqlock index + 每条目 seqlock 快照 | `seqlock_index.*`, `page_dir.cpp` | match 路径读取时无需加锁 |
| Lock-free free list（Treiber stack） | `arena.*` | slot 复用无争用 |
| 2 MiB 对齐 arena + `MADV_HUGEPAGE`，可选 `mlock` | `arena.cpp`, `tier_memory.cpp` | 更少的 TLB miss，为 DMA 钉住 host 内存 |
| `io_uring` 带 probe + fallback、registered buffers、fixed files | `io_uring_engine.cpp`, `io_engine.cpp` | 批量提交，每次操作无需 syscall |
| `O_DIRECT` + 每条记录 CRC32C | `tier_ssd.cpp` | 无 page cache 双重缓冲，可捕获静默损坏 |
| 慢速 tier 的 write-behind | `engine.cpp` | 调用方从不等待 SSD |
| 命中时 promotion，LRU/LFU 配合惰性重排 key | `page_dir.cpp`, `engine.cpp` | 把热 prefix 保留在最快 tier |
| 零转置（zero-transpose）规范 page layout | `layout.cpp` | 对 fused 与 split KV 都是一次拷入、一次拷出 |
| 原子计数器、延迟直方图、lock-free trace ring | `metrics.cpp`, `trace.cpp` | 不干扰热路径的可观测性 |

## 验证

以下全部内容均在本仓库中运行，所在容器没有 GPU、没有
CUDA toolkit、没有 NVMe，也没有 RDMA 硬件。

* **C++ suite** — 45 tests，在 `-O2` 下全部通过（core primitives、page
  directory、tiers、IO engines、engine、C ABI），其中包括一个回归测试，
  验证外来 SSD 目录被逐字节地保持不动。
* **Randomized soak** — 48 seeds × 6000 rounds，覆盖两种 eviction policy 和
  1..7 个 page 的每 tier 容量上限，在每次操作后审计：没有任何 page 在
  无副本的情况下存活、每个导出节点的父节点都存活、且没有 tier 超出其上限。
  一半的 seed 运行单层 directory，其大小等于该 tier 的大小，因此每个新 page
  都必须执行 eviction 并占用刚释放的 slot。
* **Python suite** — 64 tests：ctypes 往返、status 映射、分页的
  load/store 路径、通过真实 engine 的 eviction 与 prefix safety、
  重启恢复、layout-fingerprint guard、HTTP 路由、与 C++
  交叉验证的 key 推导，以及 eviction 压力下的
  全部三种 backend layout。
* **Dashboard** — 来自页面自身 headless tests 的 1830 assertions，外加
  712 assertions，把从运行中的 engine 导出的 payload 送入页面的
  normalisers（`make web-tests`）。
* **Byte-exactness** — C++ demo 与 Python 工作负载中每一个恢复的 page
  都会与 prefill 本应产生的结果比较，包括在预算小到足以强制
  数千次 eviction 和 promotion 的情况下。

以下内容在此处**未**经验证，应被视为未经证明，直到在
真实硬件上运行为止：

* **CUDA / device pointers.** `device = 1` 需要 `-DKVFLOW_WITH_CUDA` 构建；
  没有它时 engine 会拒绝 device pointer，而不是向其中 `memcpy`。
  没有执行过任何 GPU 路径。
* **GPUDirect Storage and RDMA.** 相应 hook 存在（`use_gds`、`use_rdma`），
  并在 `/api/metrics` 中报告其可用性；remote tier 运行于 POSIX
  共享内存区域（`rdma_mode: "mock-shm"`），未使用任何 RDMA verbs。
* **`io_uring`.** engine 会探测它并回退；在此容器中
  `io_uring_setup` 以 `ENOMEM` 失败，因此基于 ring 的 engine 自身的测试
  报告 "skipped"，此处所有运行都使用 POSIX pool。
* **Real SSD behaviour.** SSD tier 是在文件系统上而非 NVMe 设备上验证的：
  不作任何延迟、带宽或磨损方面的声明。
* **Performance on the hardware it targets.** CPU 数据面已测量
  （见 Benchmarks），但没有在 GPU、NVMe 设备或 RDMA fabric 上测量
  任何内容。

## 基准测试

`make bench` 运行同一条确定性的 prompt 流 —— 8 个共享 system prompt，
每个含 16 pages，加上一个 6-page 的每请求 suffix，每个 prompt 352 tokens，
4 KiB pages —— 分别经过 kvflow，以及 nano-lmcache 的核心
`ChunkedPrefixCache` + `MemoryKVCache`，使用相同的 page 预算和相同的
LRU policy。两侧的 token 流都会做 checksum，运行会断言它们匹配；
匹配的 page 数与 eviction 计数也完全一致，
因此各列描述的是同一份工作。

在此容器中少数几次运行的中位数（仅 CPU、host tier、无 GPU/NVMe）：

| | nano-lmcache | kvflow via adapter | kvflow native |
| --- | --- | --- | --- |
| **match**, µs per prompt | 186 | 34 | 5.0 |
| **match**, ns per page | 11,300 | 2,050 | 300 |
| **fill** (match + restore + publish), µs per request | 1,360 | 85 | 24 |
| **restore**, µs per page | 12.8 | 3.4 | 0.81 |

该表是 eviction 压力场景（1024-page budget，11,104 evictions）。
在无限制（unbounded）情况下，顺序相同，但 nano-lmcache 的 fill 降到 ~345 µs，
而 kvflow 保持在 ~22 µs：它的 eviction 是一次 O(n) 叶节点扫描，kvflow 的是
一次堆 pop，因此压力给它带来约 4× 的代价，给 kvflow 带来的代价几近于无。

有两件事使各列并不对称，harness 的 docstring 里也明确
说明了这一点：nano-lmcache 的内存 tier 只保存传入 payload 的
一个 *reference*，并交回同一个对象，而 kvflow 把 page 拷入一个 tier，
再拷出一次 —— kvflow 每 page 多搬动 4 KiB，而 nano-lmcache 不需要。
并且 adapter 那一列包含 ctypes marshalling，它仍是该路径上最大的
单项开销（其底层的 C++ match 为 ~5 µs）。

这里没有任何结论涉及 GPU、NVMe 或 RDMA 的吞吐量。

## 值得了解的行为

* 当必须容纳该 page 的 tier 已满且没有可 evict 的叶节点，或父 page
  未被缓存时，store 可能被拒绝（`KVC_ERR_NOMEM` / `KVC_ERR_MISS`）。
  被拒绝的 store 不产生任何改变 —— eviction 是全有或全无的。
* write-behind 尚在途中的 page 会被 pin 住，而被 pin 的 page 永远不会成为
  eviction 的牺牲品，因此极小的 tier 加上繁忙的队列可能导致 store 被拒绝；
  `kvc_flush` 会排空队列，随后再次尝试即可成功。
* restore 可能在与 eviction 的竞态中失败并返回 `KVC_ERR_MISS`，且不写入
  任何内容；重新执行 lookup 并对差额部分做 prefill。
* layout 每个 engine 只设置一次，且 `block_tokens` 必须等于
  `chunk_tokens`。
* 属于其他 layout 的 SSD 目录 —— 或其中记录没有
  `layout.fingerprint` 的目录 —— 永不被打开或写入：该 tier 报告
  `enabled:false`，其余 tier 承担工作负载。
  把 `ssd_dir` 指向别处即可重新获得 SSD tier。

`docs/api.md` 是接口契约：HTTP 路由、metrics/trace/tree JSON、C
ABI 和 Python adapter。

## 目录布局

```
include/kvflow/   public headers (c_api.h is the ABI)
src/              core: keys, directory, tiers, IO, engine, HTTP, C ABI
tests/            C++ unit and property tests
bench/            CPU data-plane benchmark, incl. the nano-lmcache comparison
tools/demo.cpp    mock workload + dashboard server
python/kvflow/    ctypes binding, vLLM/SGLang adapters, mock backend, CLI
python/tests/     adapter and binding tests (unittest, no pytest needed)
web/index.html    single-file dashboard (no external requests)
web/test/         dashboard tests + live-payload dump/check
docs/api.md       interface contracts
```
