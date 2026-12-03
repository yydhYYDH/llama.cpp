# Per-layer decode arena: what it is, what it is not, and the smallest port

Status: investigation, no code changed. Read-only against the reference engine,
plus design for this fork.

Sources:

- reference engine: `/home/yydh/moe-exp` at `origin/main`, commit `a65debb83`
  (`src/llama-moe-slot.cpp` is 14204 lines there, not the 10012 in the task
  brief; the extra lines are the chunk-paging and elastic-window work).
- this fork: `feat/a1`, based on `main` of `/home/yydh/llama.cpp-fork`.

Line references below are `path:line` of those two commits.

---

## 0. Retraction: the hypothesis this task started from is dead

The task that opened this investigation said:

> `ggml_backend_hexagon_set_tiled_expert` calls `sess->flush_sync()` before its
> memcpy, which waits for queued DSP work. With one shared bank that is the
> memory the DSP reads, so each upload drains the pipeline, 40 times per decode
> step. A per-layer arena writes memory the DSP is not reading, so maybe no
> drain is needed.

The device profile (P1, this round, 3200 slots, `-ub 1`, 162.5 ms/token) measured
that exact line:

```
read_records                                71.56 ms   43.9%   (23.7 reads/step, 61.6 MB)
flush_sync drains                          43.94 ms   27.0%   (198.5 calls/step)
CPU routing split                           35.70 ms   21.9%   (40 calls/step)
HTP enqueue                                  7.94 ms    4.9%
upload memcpy                                3.51 ms    2.2%   (117.5 calls/step)
flush_sync inside set_tiled_expert           0.04 ms    0.02%
```

**The upload flush costs 0.04 ms of a 162.5 ms step.** The hypothesis is
invalidated by measurement, and the code already predicted this: the scheduler
drains the DSP *before* the supply callback runs, so at upload time the DSP is
already idle (see section 2.1). A drain of an idle DSP is a no-op.

Everything below is the replacement analysis. The retracted reasoning is kept
here on purpose: the next reader must not re-derive the same wrong idea from the
`flush_sync()` line in `ggml-hexagon.cpp`, which is real but cheap.

---

## 1. Question 1: in window mode with prefetch OFF, where does the disk read run, and on which thread?

**Answer: on the graph-execution thread, inside a CPU custom op that runs between
two HTP splits of the same layer. Not on a worker. The caller blocks on it.**

The reference engine hooks each MoE layer with `ggml_map_custom` nodes. The
worker that resolves experts is called `process()`, and it is reached from a
custom op, not from a backend thread:

```c
// src/llama-moe-slot.cpp:12726 (registration of the phase A custom op)
data->runtime->process(data->layer, expert_ids, dst, data->deferred);
```

The header states the cost model explicitly, and it is the same cost model this
fork has:

```c
// src/llama-moe-slot.h:117-122  [translated from Chinese]
/// Why measure it separately: process() is a CPU custom op, it runs in the
/// middle of graph execution, once per layer and 40 times per token, and it
/// needs a GPU/CPU sync before and after.
```

The read itself is `install_pending()` -> `install_packed_wave()`, which hands
the miss list to a thread pool and then **waits**:

```c
// src/llama-moe-slot.cpp:12051
t.n_th = std::max(1, std::min(moe_ssd_io_threads(), n));
...
// src/llama-moe-slot.cpp:12054
io_pool.for_each(pending.size(), t.n_th, read_one);
```

```c
// src/llama-moe-slot.cpp:811 (moe_io_pool::run, the pool for_each falls back to)
done.wait(lock, [&]() { return remaining == 0; });
```

`moe_ssd_io_threads()` defaults to 4 (`src/llama-moe-slot.cpp:543-556`). So the
parallelism is at most 4 helper threads, all spawned for the current layer's
misses, and the graph thread joins them before the next HTP split is enqueued.
That is a *wider* read wave, not an *overlapped* read.

There is no worker thread to find in the prefetch-off configuration:

- the lookahead/prefetch workers (`std::vector<std::thread> workers`,
  `src/llama-moe-slot.cpp:1454`) only exist when `lookahead.enabled`, which is
  `LLAMA_MOE_LOOKAHEAD_PREFETCH` with depth > 0;
- `resolve_decode_window()` sets `prefetch_slots = lookahead.enabled ? depth : 0`
  (`src/llama-moe-slot.cpp:10759`), so with prefetch off there is no prefetch
  region and nothing for a worker to fill.

The reference engine's own measurements agree that the read is exposed rather
than hidden:

```text
exps/pipe-in-layer-20261105/README.md section 3.7
  "what is left: IO and compute are now 1:1 and barely overlap"

exps/pipe-in-layer-20261105/README.md section 3.22
  floor with W80 + DUMMY_READ = 20.2 t/s (49.5 ms), i.e. essentially all of
  decode time is the expert bytes.

exps/pipe-in-layer-20261105/README.md section 3.34
  DUMMY_READ/SKIP_READ are diagnostic only and must not be subtracted from a
  real run to attribute time.
```

**Consequence for the lead's inference.** The arithmetic is sound: with the
71.56 ms of reads hidden, 162.5 - 71.6 = 90.9 ms = 11.0 tok/s, and the reference
measures 10.5 tok/s. But the reference does not have a mechanism that hides the
demand read when prefetch is off - not in `process()`, not in the install path,
not in the scheduler. So the match of the two numbers is a coincidence of two
different causes, or the 10.5 run is not prefetch-off in the sense assumed.
**The first thing to check is the exact environment of the 10.5 tok/s run** (see
section 6). Two candidate mechanisms would explain hiding without prefetch, and
both are environment switches, not arenas:

- `LLAMA_MOE_MATMUL_SPLIT` (A2, `matmul_split`, default 0 = off,
  `src/llama-moe-slot.cpp:3125` and `:3301`). With it on, the tail ranks of a
  layer's experts are read by a *second* custom op that the scheduler places
  after the first part of the matmul, so the read overlaps the layer's own HTP
  work:

  ```c
  // src/llama-moe-slot.cpp:14166-14171  [translated from Chinese]
  /// A2 phase B: read the deferred missing experts and publish them into the
  /// window. Call timing: after the early experts (rank < n - matmul_split)
  /// have been computed. The GPU is then computing the resident experts, so
  /// this read overlaps it - that is where the whole A2 gain comes from.
  ```

- `LLAMA_MOE_EXPERT_READY=1` (the slot manager path), which lets a demand
  request *wait* for an in-flight speculative read instead of reading again
  (`wait_managed`, `src/llama-moe-slot.cpp:12064`).

Both are off by default. Neither is a per-layer arena.

---

## 2. Question 2: the HTP -> CPU sync around the routing ids

### 2.1 Where our drain comes from

Our supply hook is a post-split callback that runs on the CPU split:

```c
// src/llama-context.cpp:3191-3226
ggml_status llama_context::sched_supply_experts(ggml_backend_t backend, ggml_cgraph * graph, void * user_data) {
    if (backend != ctx->backend_cpu) return GGML_STATUS_SUCCESS;
    ...
            ggml_backend_synchronize(backend);
            ctx->moe_route_ids.resize(count);
            ctx->moe_route_slots.resize(count);
            ggml_backend_tensor_get(tensor, ctx->moe_route_ids.data(), 0, ggml_nbytes(tensor));
            ctx->moe_predict_match(marker->second);
            ctx->moe_tiled_bank->prepare(marker->second, ctx->moe_route_ids.data(), ctx->moe_route_slots.data(), count);
            ggml_backend_tensor_set(tensor, ctx->moe_route_slots.data(), 0, ggml_nbytes(tensor));
```

The expensive sync is not the explicit one above (that one passes
`backend == backend_cpu`, which is cheap). It is the scheduler's, and it happens
one step earlier:

```c
// ggml/src/ggml-backend.cpp:2214, reached from sched_copy_input because
// ggml-cpu.cpp:200 has /* .cpy_tensor_async = */ NULL
        ggml_backend_synchronize(input_backend);
```

The ids tensor is produced on HTP and consumed by a CPU split, so the scheduler
full-syncs the HTP backend. That is the 43.94 ms. It is one drain per layer, and
it is structural in upstream llama.cpp scheduling, not something this fork added.

### 2.2 Does the reference avoid it?

**No.** It pays the same sync and measures it. The only two differences in its
code are small:

```c
// src/llama-moe-slot.cpp:11839-11858
void read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
    ...
    if (const uint8_t * src = host_data(tensor)) {
        ... memcpy ...
        return;
    }
    for (int64_t token = 0; token < n_tokens; ++token) {
        ggml_backend_tensor_get(tensor, ids.data() + token * n_ids,
            (size_t) token * tensor->nb[1], row_bytes);
    }
}
```

`host_data()` is a fast path only when the ids tensor already lives in host
memory (`src/llama-moe-slot.cpp:11828-11834`); by default it does not, so the
`ggml_backend_tensor_get` path is taken and the sync has already happened in the
scheduler. Our tree copies the same tiny tensor (`ggml_nbytes(ids)`, 8 to 16
int32 for `-ub 1`), not the hidden state, so there is nothing to shrink there
either.

### 2.3 The reference does not sync arena writes - and neither does it need to

Two separate facts, both worth keeping:

1. The arena's upload procs do a bare write with no sync at all:

```c
// src/llama-moe-slot.cpp:5022-5029 (ggml-hexagon.cpp:5022 region of the reference)
static bool ggml_backend_hexagon_tiled_import(ggml_tensor * t, int32_t slot, const void * src, size_t size) {
    if (!t || !src || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    if (slot < 0 || slot >= t->ne[2]) return false;
    if (!ggml_hexagon_tensor_is_tiled(t)) return false;
    if (size != (size_t) t->nb[2]) return false;
    memcpy((uint8_t *) t->data + (size_t) slot * (size_t) t->nb[2], src, size);
    return true;
}
```

2. But the reference's *shared bank* upload proc also does no sync
   (`ggml_backend_hexagon_upload_moe_expert`,
   `ggml/src/ggml-hexagon/ggml-hexagon.cpp:4153-4173`). So "the arena skips the
   drain and the bank does not" is false in the reference as well. The sync that
   P1 measured is ours alone, in
   `ggml/src/ggml-hexagon/ggml-hexagon.cpp:3603-3621`:

```c
static bool ggml_backend_hexagon_set_tiled_expert(ggml_tensor * bank, int64_t slot, const void * data, size_t size) {
    ...
    sbuf->sess->flush_sync();
    if (sbuf->sess->last_error > HTP_STATUS_OK) {
        return false;
    }
    memcpy(dst, data, stride);
```

It is safe to drop that call, but it is worth 0.04 ms/step, so dropping it is not
a task. What makes an unsynchronized write safe in the reference is slot
disjointness, not DSP idleness - and the reference states exactly why:

```c
// src/llama-moe-slot.cpp:1722-1729  [translated from Chinese]
// Window mode: the worker and the cache share the same slots, but it does not
// have to wait for the worker.
// Why it need not wait (this is the key to combining cache and prefetch):
//   1. the worker marks a slot it claims as kSlotPending; the main path skips
//      it in both allocation and eviction - so it never overwrites the position
//      the worker is writing, and never treats a half-written slot as valid;
//   2. if the main path wants an expert the worker has already published,
//      expert_to_slot contains it, so it is a hit; if not published, the main
//      path reads it as a miss itself (at most one duplicate read);
//   3. the worker does not hold the lock while reading, see
//      install_prefetch_into_window.
```

This is the porting target: a *claim* discipline, not a new memory object.

---

## 3. Question 3: can the 40 CPU routing splits (35.7 ms) be removed?

Short answer: not cheaply, and not first.

- The split exists because the host must map each global expert id to a slot id
  before the matmul. The reference does the same thing in the same place
  (`read_i32_ids` -> resolve -> `write_i32_ids`,
  `src/llama-moe-slot.cpp:14152`), so removing it is not "what the reference
  does instead".
- Removing it means the *device* maps global ids to slot ids. That machinery
  exists in the reference only as the elastic-window experiment: a side table
  bound with `ggml_backend_slab_bind` / `ggml_backend_tiled_adopt`, described as
  "M1 indirect addressing: register the second/N-th slab into a side table, the
  DSP builds {base, local, valid} tables itself"
  (`ggml/src/ggml-hexagon/ggml-hexagon.cpp:5054-5070` of the reference). It is
  labelled test-only in the reference, and this fork's fusion layer does not have
  the kernel it needs: `fuse_mul_mat_id_slab_nx` is the one fusion moe-exp has
  that this fork lacks (`docs/moe-migration-dag.md`, node H3).
- Size: backend procs plus a new matmul-id kernel path plus the host side is a
  300-600 line change with real device risk. It also does not delete the sync on
  its own: the host still needs predicted or actual ids to know what to read,
  and it still needs to enqueue the layer.

The 35.70 ms is real, but it is DSP-idle time at the *same* place the reference
is also DSP-idle. Cutting it changes the constant, not the shape.

---

## 4. What actually explains 2.08x (ranked, with the evidence class)

Nothing here is proven end to end. Each item is marked with what backs it.

**4.1 Bytes per token differ, and the reported hit rates are not comparable.
(REFUTED by the measurement in 6.1: the official engine reads 2.09x MORE bytes
per decode step than this fork, at a 13.4 point worse hit rate. Kept for the
record of what the published numbers suggested.)**

- Reference, from its own logs, quoted in `docs/moe-bank-capacity.md` of this
  fork: "80 cache plus 8 prefetch slots per layer times 40 layers, 4800 MiB of
  decode arena, 71 MB read per token".
- This fork at 3200 slots: 8.08 GB over 64 tokens = 126 MB/token, at a
  "81.0%" hit rate (`docs/moe-migration-dag.md`, capacity sweep re-measure).
- The nominal rates (78.3% vs 81.0%) are not comparable, because the two engines
  count demands differently. At 1.572864 MB per record the reference reads about
  45 records/token and this fork about 80. If that is right, the arena's first
  effect is 1.7x fewer bytes, worth roughly 35-40 ms/token at this fork's
  measured effective read rate - about a third of the gap.
- This is also consistent with the reference's own conclusion that decode tracks
  bytes read, not critical-path bytes
  (`exps/pipe-in-layer-20261105/README.md` section 3.22 and its DUMMY_READ
  floor). But the reference's per-layer window is *not* a partition of the same
  capacity: our own partition experiment shows a partition at 80 slots/layer
  **costs** 1.09 hit-rate points and 5.7% more bytes
  (`docs/moe-bank-capacity.md`, "The partition gain decays with capacity"). So
  the byte difference cannot be explained by partitioning alone either. This
  contradiction is unresolved and is the first thing to measure (section 6).

**4.2 Our read path is far from the reference's. (proved by code)**

Reference: one syscall per expert, written straight into the slot tensor.

```c
// src/llama-moe-slot.cpp:11510-11512  [translated from Chinese]
// Reads the packed gate|up|down span (one contiguous run in the experts) with a
// single preadv, writing each family straight into its own slot. One syscall,
// one write per byte: no staging buffer and no second copy into the device
// buffer.
```

This fork: read into a host staging vector, then one upload per family.

```c
// src/llama-moe-tiled-bank.cpp:290-301
pimpl->records.clear();
pimpl->reader->read_records(names.front(), miss, pimpl->io_threads, pimpl->records);
for (size_t index = 0; index < miss.size(); ++index) {
    const auto & record = pimpl->records[index];
    for (const auto & name : names) {
        ...
        !pimpl->upload(binding.bank, target[index], record.data() + binding.offset, binding.size)
```

```c
// src/llama-moe-experts.cpp:495-500 (the read worker)
std::vector<uint8_t> record(shard.stride);
shard.file->pread_raw(record.data(), shard.stride, jobs[k] * shard.stride);
```

Plus a CRC32 over every record on every read (`src/llama-moe-experts.cpp:501`),
and a per-record heap allocation because the staging vectors are cleared each
layer (`std::vector<std::vector<uint8_t>> records`, cleared at
`src/llama-moe-tiled-bank.cpp:290`). The measured cost of the *upload* half is
small (3.51 ms), but the staging round trip also forbids the alignment that
O_DIRECT needs.

**4.3 Our reader is single-threaded and buffered by default. (proved by code)**

```c
// src/llama-moe-experts.cpp:513-514
// threads only help on an unbuffered stream, a buffered one serializes the reads anyway
const size_t workers = std::min<size_t>(threads == 0 ? 1 : threads, jobs.size());
if (workers <= 1 || !shard.file->has_direct_io()) {
    run(0, 1);
```

And the defaults are `moe_io_threads = 0`, `moe_io_direct = false`
(`src/llama-context.cpp:4639`). So every read in the P1 profile is a serial
buffered pread: 61.6 MB in 71.56 ms is 861 MB/s, well below what 4 to 8
concurrent O_DIRECT readers reach on the same device. The reference defaults to
4 IO threads (`src/llama-moe-slot.cpp:544-550`) and its O_DIRECT experiment is
recorded as +12.2% (`exps/pipe-in-layer-20261105/README.md` section 3.24).

**4.4 Prefetch, done the reference's way, is the only mechanism that genuinely
hides a read - and it needs resident slots, not host staging. (proved by code
plus a closed experiment in this fork)**

Reference, shared-bank mode (not window mode) already prefetches into a reserved
ping-pong tail of the same bank:

```c
// src/llama-moe-slot.cpp:1407-1408
int32_t slot_floor() const { return n_slots - 2 * depth; }
int32_t bank_base(int k) const { return slot_floor() + depth * (k & 1); }
```

```c
// src/llama-moe-slot.cpp:1739-1748  [translated from Chinese]
// Ping-pong mode: the worker writes the dedicated tail region
// [slot_floor, n_slots), the main path only uses [0, slot_floor), the two do
// not overlap, so there is no need to wait for the worker.
// Previously this waited unconditionally on cv_done for the whole batch of K
// experts (including the ones the main path did not need at all). Measured
// cost: K=8 wastes 54.6 ms per token, K=16 wastes 259 ms - more than the whole
// step, eating the entire prefetch gain.
```

That comment is the single most useful paragraph in the reference for this
fork: the win was not "write into a per-layer arena", it was "stop waiting for
the prefetch, and make the prefetch land in real slots".

This fork already knows the other half: U4b (a prefetch worker that staged
predicted reads into *host memory*) is closed with a negative result, and its
closing note names the fix:

```text
docs/moe-migration-dag.md, U4b closed
"Prefetch that writes into a resident window instead of host staging would turn
the reads into later hits and reduce bytes; host staging cannot."
```

---

## 5. Question 4: what has to change, per file, with line counts

Two designs are sized. The first is the recommendation; the second is the arena,
kept for the record and for a future memory-rich device.

### 5.1 Minimum viable: prefetch into a resident tail of the existing shared bank

No new allocation, no second tensor set, no backend change, no mapping change.
The bank already has `n_slots` and per-layer residency; what is missing is a
reserved tail, a claim marker, a background reader, and a non-blocking
consumption point.

| file | function / area | change | lines |
|---|---|---|---|
| `src/llama-moe-tiled-bank.h` | class + dtor | add `arm()`, `prefetch_step()`, `drain_prefetch()`, depth/region accessors; document the region contract | +35 |
| `src/llama-moe-tiled-bank.cpp` | `impl` | reserve `[slot_floor, n_slots)` = 2 x depth ping-pong slots; `reserved` marker so `prepare()` never plans into a claimed slot; victim search restricted to `[0, slot_floor)`; `arm()` splits a prediction into per-expert tasks on a FIFO | +120 |
| `src/llama-moe-tiled-bank.cpp` | new worker | 1 to 4 persistent reader threads, per-shard, writing records straight into the ping-pong slot via the existing `upload` (drop the `flush_sync` guard only if measured) | +90 |
| `src/llama-moe-bank-evict.h` | `victim`, `resident` | slot range argument (lo, hi) instead of an implicit whole-bank range | +25 |
| `src/llama-moe-experts.{h,cpp}` | `read_records` | allow a concurrent call from a worker: per-shard read without holding `pimpl->mutex` for the whole wave, and a direct-to-destination variant (iovec into the bank slot) | +80 |
| `src/llama-context.cpp` | `sched_supply_experts` | after `prepare()` for layer L, feed the pending prediction of layer L+k into `arm()`; consume only published results; `drain_prefetch()` at the end of the graph | +45 |
| `src/llama-context.cpp` | params | `moe_prefetch_depth`, `moe_io_direct`, `moe_io_threads` defaults | +10 |
| `src/llama.h`, `common/arg.cpp`, `common/common.h` | CLI | `--moe-prefetch-depth`, default 0 = off | +30 / -2 |
| `tests/test-moe-tiled-bank.cpp` | new | claim/publish ordering, ping-pong reuse, prediction miss path | +180 |
| `docs/moe-arena-design.md` | this file | - | - |

Total: about 620 added lines, of which about 290 are the bank and its worker and
about 180 are the test. No file outside `src/llama-moe-*`, `src/llama-context.cpp`
and the CLI plumbing changes.

Notes that decide the implementation:

- The claim marker must be visible to `prepare()`, which runs on the graph
  thread; the worker must never block the graph thread, so everything it touches
  is a slot it already claimed, and publication is a single
  `expert_to_slot[expert] = slot` store under the per-call lock.
- Reserved tail size: depth x 2 slots out of the 3200, i.e. 16 slots = 24 MiB at
  1.5 MiB/record. That is 0.5% of the bank, so the hit-rate cost is negligible
  (`docs/moe-bank-capacity.md` shows the marginal value of the last 16 slots).
- At graph end, `drain_prefetch()` must join the reader before the next graph
  reuses the tail. Cancellation is not needed for v1: a stale prediction is
  still a valid record, just possibly evicted.
- Do NOT reuse `llama-moe-io-admission.h` yet. It exists to arbitrate foreground
  against background reads; with depth x 2 slots and one FIFO the reader has a
  bounded queue and there is nothing to arbitrate. Add it only if the A/B shows
  the background waves stealing the foreground's queue depth.

### 5.2 The full per-layer arena, for the record

If a later device has RAM for both the bank and an arena, this is the port. It
buys nothing that 5.1 does not, at 2-3x the size, and it still pays the routing
sync.

| file | function / area | change | lines |
|---|---|---|---|
| `src/llama-model.h` | `llama_layer` | per family `ffn_*_exps_dec` pointers (gate_up, gate, up, down) | +8 |
| `src/llama-moe-tiled-bank.cpp` | new arena | `moe_window_arena` equivalent: private ggml context, one backend buffer per buft, one plain 3D tensor per (layer, family) with `ne[2] = width + prefetch`, free independent of the model buffers | +260 |
| `src/llama-moe-tiled-bank.cpp` | `get_experts`, `prepare` | decode phase returns the per-layer tensor; per-layer slot LRU with `c + K`; `kSlotPending` for prefetch claims | +150 |
| `src/llama-graph.cpp` | `build_moe_ffn` | choose the `dec` tensor when the decode phase and window are on; optional deferred trigger node (A2) | +40 |
| `src/llama-context.cpp` | supply hook + phase | window generation counter, phase switch between prefill bank and decode arena, resize/drop path, arena lifetime outliving the graph | +120 |
| `ggml/src/ggml-hexagon/ggml-hexagon.cpp` | procs | a `tiled_import`-style slot proc without the flush, plus a host-addressable query; per-layer buffers need no other backend change | +45 |
| `src/llama-moe-slot-cache.{h,cpp}`, `src/llama-moe-slot-state.{h,cpp}` | reuse | already on main (89+305 and 140+327 lines) and already model a per-layer `c + K` window with an expert to slot index, an epoch per slot, and `prefetch()`; wire instead of rewrite | +60 to adapt, 0 to rewrite |
| `tests/test-moe-window-arena.cpp` | new | allocation failure fallback, resize with a live graph, slot reuse across the window boundary | +300 |

Total: about 1080 added lines. Compare with 5.1 at about 620, and with the fact
that 5.2 still pays the `ggml-backend.cpp:2214` sync on every layer.

---

## 6. Question 5: minimum viable, and what to do first

The minimum viable version is **5.1**: keep the shared 3200-slot bank, add a
reserved ping-pong tail, a claim marker, and a background reader that writes real
records into real slots using the prediction this fork already has (U4a,
81.29% next-layer accuracy, on main). No per-layer backing, no arena, no backend
change, no dynamic remap, no parking.

Why this is the minimum and not the arena:

1. The arena's advertised benefit (no drain on upload) is 0.04 ms/step and is not
   a thing the reference does either.
2. The arena is not required for prefetch: the reference prefetches into a
   ping-pong tail of the *shared* bank (`slot_floor`, `bank_base`).
3. This fork's own closed experiment says the missing ingredient was "prefetch
   into resident slots", not "more backing" (U4b closing note).
4. The per-layer partition of the same capacity is already measured to be
   slightly worse than the shared bank at 3200 slots
   (`docs/moe-bank-capacity.md`: -1.09 points, +5.7% bytes).

**The adjudication asked for here was measured on 2026-12-04; see section 6.1.**
Short version: the official engine reads 2.09x more bytes per decode step than
this fork at the same slot count and still finishes 1.71x faster, so residency is
not the gap. The instruction below is kept as the record of what was asked:

- this fork: `stats.bytes_read` and per-layer `misses` from
  `llama_moe_tiled_bank`, divided by generated tokens, at 3200 slots;
- reference: its `counters` snapshot (`miss` and `bytes`,
  `src/llama-moe-slot.h:129-137`) at `LLAMA_MOE_DECODE_WINDOW=80`,
  prefetch and matmul_split both off;
- and confirm the exact environment of the 10.5 tok/s run, in particular whether
  `LLAMA_MOE_MATMUL_SPLIT` or `LLAMA_MOE_EXPERT_READY` was set. Without that
  answer, sections 4.1 and 1 cannot be separated.

If the reference reads about 45 records/token and we read about 80, then 4.1 is
the leading explanation and the first code change is a residency-policy change,
not a prefetch. If both read about the same number, then 4.2/4.3 (read path and
concurrency) is the leading explanation and the first code change is
`preadv` straight into the slot plus O_DIRECT, roughly 100 lines in
`src/llama-moe-tiled-bank.cpp` and `src/llama-moe-experts.cpp`.

Then, and only then, build 5.1.

Ordering with the existing DAG: this work becomes the replacement for U7
("remove the per layer DSP drain"), which should be re-scoped as "the drain is
cheap; the read is exposed" and closed accordingly. U6 (per-layer backings)
stays deferred, and 5.2 stays unwritten until a device has the RAM.

---

## 6.1 Adjudication measurement (2026-12-04): residency is not the gap

One run of the official engine, on Canoe, same pack, same prompt, same `-n 64`,
batch shape matched to ours (`-c 512 -b 8 -ub 1`), prefetch and matmul_split off:

```
sh /data/local/tmp/u3ref/ref2ub1.sh     # SPEC=0 WINDOW=80 PREFETCH=0 REFRESH=0 N=64
  -c 512 -b 8 -ub 1   (only the batch/context line differs from ref2.sh)

[moe-ssd] decode-cache: on cache=80 + prefetch=0 slots/layer x 40 layers = 3200 slots
          (4800 MiB, independent decode arena, prefill bank resident)
[moe-ssd] O_DIRECT: on (alignment probe passed; reads into 4 KiB aligned scratch,
          then memcpy to the slot)
[moe-ssd] init pack=on pack_layers=40/40 ... io_threads=8 stride0=1572864 preadv=on
[moe-ssd] total[decode]: miss=5241 bytes=7861.5 MiB pread=13180ms
[moe-ssd] total[final]:  miss=5427 bytes=8140.5 MiB pread=13558ms
slot print_timing: eval time = 6095.34 ms / 64 tokens (95.24 ms per token, 10.50 t/s)
```

This reproduces the 10.50 tok/s of the comparison exactly (95.24 ms/token), so it
is the same configuration that produced the 2.08x.

Both engines count one full packed `(layer, expert)` record per miss, and on this
pack that record is 1572864 B = 1.5 MiB exactly. The official's own counter obeys
that to the last digit: 5241 x 1.5 MiB = 7861.5 MiB.

| per decode step, 320 demands (-ub 1, top 8, 40 layers) | ours, shared 3200 | official, window 80 | ratio |
|---|---:|---:|---:|
| records read | 39.2 | 81.9 | official 2.09x more |
| bytes read | 61.6 MB | 128.8 MB | official 2.09x more |
| hit rate (1 - records/320) | 87.8% | 74.4% | ours 13.4 points better |
| read wall per step | 71.6 ms (serial, buffered, staging + CRC) | not printed per step; ~69 ms estimated from pread sum 206 ms/step at the log's parallelism of about 3 | similar wall, 2.1x more bytes |
| read rate | 0.86 GB/s | 1.35 GB/s end to end (1.3 to 2.3 GB/s in the log) | official 1.6 to 2.7x better |
| step total | 162.5 ms | 95.24 ms | 1.71x |

Ours is P1's step profile (61.6 MB in 71.56 ms, 23.7 read calls per step). The
official's per-step figures are cumulative decode counters divided by 64.

### Verdicts on (a), (b), (c)

- **(b) ruled out.** Both sides count one 1.5 MiB packed span per miss. Neither
  counts per family: our increment sits outside the family loop
  (`src/llama-moe-tiled-bank.cpp:301`), theirs adds `tiled.stride` once
  (`src/llama-moe-slot.cpp:11695`).
- **(a) found, and it is ours.** The bank counters are cumulative over the whole
  process, and `-n 64` runs 20 prompt forwards plus 65 decode forwards at
  `-ub 1`, i.e. 85 forwards, while the docs divided the total by 64 generated
  tokens. The correct per-forward figure is 95.1 MB (60.4 records); the
  126 MB/token in `docs/moe-migration-dag.md` and `docs/moe-bank-capacity.md` is
  inflated by 85/64 = 1.33x. Per *decode* step ours reads 61.6 MB (39.2
  records), which is where the 87.8% hit rate comes from and it agrees with the
  counter set exactly.
- **(c) dead, and it is the opposite of what was assumed.** The official engine
  does not reside better. At the same slot count, same batch shape, it misses
  2.09x more records per step than this fork. Its published 78.3% is not the hit
  rate of this run either; this run measures 74.4%.

### What that does to the decision

The official engine reads **2.09x more bytes per step than we do and finishes in
0.586x the time**. No residency, partition, or capacity change can produce a
speedup from that position: we would be optimizing the smaller number. So the
remaining 67.3 ms per step cannot be bytes, and it is not the 0.04 ms upload
flush either.

It also cannot be the unavoidable DSP compute alone. At our read rate the
official's 128.8 MB would take 150 ms, i.e. well past its whole step. At the
1.35 GB/s it reports end to end those bytes are already the entire 95.24 ms step,
and at the 2.3 GB/s its log shows during the pread wall they are 56 ms. So its
reads are overlapped with its own compute to a degree ours are not: our
`ggml-backend.cpp:2214` drain happens *before* the read starts, so every one of
our 71.6 ms of reads is serial with our 44.0 ms of DSP drain.
The two blocks that can close the gap are therefore, in this order:

1. **read protocol**: O_DIRECT, 8-way, one `preadv` per expert straight into the
   slot region, no host staging vector, no per-record CRC on the hot path, and
   `moe_io_threads`/`moe_io_direct` defaults above zero. Our reader is serial
   whenever the shard is buffered (`src/llama-moe-experts.cpp:513-514`), and its
   defaults are 0 threads and no O_DIRECT (`src/llama-context.cpp:4639`), so
   every read in P1's profile is a single buffered pread of 1.5 MiB.
2. **per-step structure**: 90.9 ms of our 162.5 ms is not the read at all (44.0
   drain, 35.7 CPU routing split, 12.4 enqueue and upload). The official's own
   per-step accounting attributes essentially all of its `process()` to
   `pread_wall`, so it does not carry 90 ms of structure. Getting there needs
   either cheaper per-layer round trips or the device-side id mapping of
   section 3.

Neither of those is a per-layer arena, and item 1 is the prerequisite for the
ping-pong-tail prefetch of section 5.1 anyway.

### Where the first action now points

The section 6 action (measure records and bytes per token on both engines) is
done: it is the table above. The next action is a read-path prototype on a
scratch branch, measured against the same counters:

- switch the reader to `preadv` straight into the bank slot for the packed span,
  drop the staging copy and the CRC from the hot path (CRC stays available behind
  an env for integrity runs);
- turn on O_DIRECT and 8 threads by default for this pack;
- accept if bytes read and hit rate stay identical (they must: same residency)
  while `read_records` time per step drops from 71.6 ms toward 46 ms or below;
- then re-run the same `decode #N` comparison and decide whether the structure
  work is still needed.

## 7. Open items and limits of this investigation

1. **Byte accounting does not reconcile.** Our 126 MB/token at "81.0%" and the
   reference's 71 MB/token at "78.3%" imply 80 vs 45 records/token, which cannot
   both follow from the nominal hit rates. The two counters are defined
   differently. Nobody has run them side by side.
2. **The arena byte figure is resolved.** The arena is created with
   `width = c + K` per layer (`src/llama-moe-slot.cpp:10796`, `:2300`), so the
   4800 MiB in the logs is 3200 slots x 1.5 MiB with K=0, i.e. a prefetch-off
   run. The official's own log confirms it in 6.1: `cache=80 + prefetch=0
   slots/layer x 40 layers = 3200 slots (4800 MiB)`. With depth 8 the same
   configuration is 3520 slots and about 5280 MiB.
3. **I did not read all of `src/llama-moe-slot.cpp` (14204 lines).** I read the
   window arena creation (`:2192-2700`), `resolve_decode_window` (`:10740-10860`),
   the prefetch queue and its non-blocking consumption (`:1400-1780`), the install
   path (`:11984-12080`), the id readback (`:11828-11900`), `process` and
   `process_deferred` (`:12800-12830`, `:14155-14200`), and the counters header.
   Not read: chunk paging (`:5000-6000`), the K8 slab machinery (`:3800-5200`),
   and the pressure/reclaim path (`:9000-10000`). Those are outside the four
   questions, but they are where a second pass would go if the reference's
   behaviour has to be matched exactly.
4. **The accounting of the 35.70 ms CPU routing split** (section 3) is P1's
   measurement, not mine; I did not reproduce it.
5. No device run was made in this task, and no code was changed. Every number
   quoted from a device run is P1's, this fork's recorded results, or the
   reference engine's own documents.

---

## 8. Summary of the five original questions

For the record, against the question list this task started with:

1. **What is allocated per layer, in what object, mapped how.** One plain 3D
   tensor per (layer, family), `ne[2] = width + prefetch`, in an arena-owned ggml
   context, all tensors of one buffer type allocated inside one arena-owned
   backend buffer (`ggml_backend_alloc_ctx_tensors_from_buft`), and the model's
   per-layer tensor pointers are repointed at them (`publish_dec_pointers`,
   `src/llama-moe-slot.cpp:2248-2263`, creation at `:2500-2505`). Three tensors
   per layer for MiniCPM, about 120 for the whole model, not one tensor sliced
   per layer and not views. The HTP kernel indexes a slot through `ne[2]` of that
   per-layer tensor exactly as it does for a shared bank; no backend indexing
   change is involved outside the optional K8 slab experiment.
2. **Does a write into an inactive layer's arena require the DSP to be idle.**
   No, and the reference never synchronizes for it: `tiled_import` and
   `upload_moe_expert` are bare writes, and the prefetch worker writes without
   holding the lock. Safety comes from the slot being disjoint from every
   in-flight op's id set (claim marker `kSlotPending`), not from DSP idleness.
   This fork's `set_tiled_expert` does sync, but the sync is worth 0.04 ms/step
   because the scheduler already drained the DSP before the supply hook runs.
3. **Total size, bound, fallback.** 40 layers x (80 + 8) slots x about 1.5 MiB.
   The *shared* bank is refused above 32 slots per MoE layer, a fixed RAM budget:

   ```c
   // src/llama-model.cpp:1249-1253
   // Shared-bank RAM is bank x one layer. Cap it at the old bank=32-per-layer budget.
   const int32_t n_moe_layers = pimpl->moe_experts->layer_count();
   constexpr int32_t kMoeSlotBankRamBaseline = 32;
   if (n_moe_layers > 0 && params.moe_slot_bank > kMoeSlotBankRamBaseline * n_moe_layers) {
       throw std::runtime_error("MoE shared slot bank exceeds the bank=32-per-layer RAM budget");
   }
   ```

   That is 1280 slots for a 40 layer model, 1920 MiB at 1.5 MiB per slot. The
   arena is not subject to that check, which is exactly why 3200 slots are only
   reachable as a window. Its per-layer width is bounded separately by
   `ne[2] <= 1024` (`moe_decode_window()`, `src/llama-model.cpp:2178-2218`) and by
   what the allocator can get; on creation failure the reference logs, frees the
   arena, sets `decode_window = 0` and falls back to bank-only
   (`src/llama-moe-slot.cpp:3346-3395`).
4. **What would change here, per file.** Section 5.1 (620 lines, recommended)
   and section 5.2 (1080 lines, the arena).
5. **Minimum viable without the window machinery.** Section 6: the arena without
   the arena. Prefetch into a reserved ping-pong tail of the existing shared
   bank, claim markers, one background reader, consume only published results.
