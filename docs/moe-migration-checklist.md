# External MoE runtime migration checklist

Source: `/home/yydh/moe-exp` at `origin/main`, `docs/HANDOFF-moe-exp-to-llama.cpp.md`.
Target: this tree. Every row is one reviewable change with its own evidence.

Line counts are the source files at `origin/main`, so the size of each row is
what has to be understood, not what has to be copied. The target tree differs
enough that each row is a rewrite against this structure.

Status: `[ ]` not started, `[~]` in progress, `[!]` waiting on evidence,
`[x]` done and merged. A `[!]` row has no owner on purpose: it is blocked on a
measurement, and naming what it waits for is the point.

## Already done

- [x] **U1a read** batch the expert record reads, one pass per shard, dedup, optional threads, O_DIRECT. PR #11. <!-- owner: b1-io-prefetch | worktree: /home/yydh/wt/u1b | commit: 8537f06 -->
- [x] **U3 admission** live-union decision instead of a static clamp and a hard throw. `src/llama-moe-admission.h`, 88 source lines. PR #16. <!-- owner: u3-impl | worktree: | commit: 486d412 -->
- [x] **U3 eviction** indexed LRU/LFU victim selection. `src/llama-moe-bank-evict.h`, 108 source lines. PR #16. <!-- owner: u2b-evict | worktree: | commit: 1bf29e3 -->
- [x] **U7 dispatch** one row-count criterion for HVX against HMX. `ggml/src/ggml-hexagon/htp-mm-dispatch.h`, 200 source lines. PR #12. <!-- owner: hexagon-build | worktree: | commit: 06735c4 -->
- [x] **U4 upload** a resident slot bank that the HTP kernels index directly. `src/llama-moe-tiled-bank.cpp`, PR #16. <!-- owner: u2a-persistent-bank | worktree: | commit: 686e39c -->
- [x] **U8 graph fusion** no work: this tree has nine fusions that moe-exp does not, and the one it has extra needs a slab layer that is not here. <!-- owner: hexagon-build | worktree: | commit: 3e253c6 -->

## Remaining, in dependency order

Every row needs an owner, a commit, and evidence. A row with no owner is not started.

- [x] **W1 slot state** `llama-moe-slot-state.{h,cpp}` (737 + 295 lines) and `llama-moe-slot-cache.{h,cpp}` (782 + 332) and `llama-moe-slot-manager.h` (408). The per-layer residency state, the record cache the window reads through, and the manager that answers which slot a layer's expert lives in. Pure host structures, no device. <!-- owner: w1-slotstate | worktree: /home/yydh/wt/w1 | commit: 489487b -->
- [x] **W2 bank sizing, answered by measurement** Per-layer partitioning was measured and rejected: +3.22 pp hit rate at 640 total slots, +1.65 at 1024, +1.11 at 1600, -1.09 at 3200, because when every layer's working set fits, a shared slot can hold any hot pair. Capacity is the lever instead, but its marginal return is small: 2400 to 3200 slots is +0.63 +/- 0.16 tok/s. A shared 3200 slot bank reaches 81.00% hit rate and 8.08 GB read against 19.06 GB at 1024. See docs/moe-bank-capacity.md. <!-- owner: w2a-partition | worktree: /home/yydh/wt/w2a | commit: 10c1a60 -->
- [x] **W3 the read protocol, 1.52x** `llama-moe-prefetch-schedule.h` (75) and the lookahead part of `slot.cpp`. Predict layer N+1 while N computes, and read straight into that layer's window slots so the next step hits instead of reading. Now the top item, and the scope changed after the adjudication measurement: our read runs at 0.86 GB/s where the reference's pread wall is 2.3 GB/s, and we read 2.09x FEWER bytes than it does (39.2 records and 61.6 MB per decode step against 81.9 and 128.8 MB, at 87.8% hit against its 74.4%). So residency is not the gap and must not be touched; the read protocol is. Acceptance is fixed by the same counters: bytes_read and hit rate must not move, and read_records must fall from 71.6 ms toward 46 ms or below. PR #18. Merged as 3f09d00: read_records 114.3 -> 60.2 ms, six interleaved pairs at 201.8 -> 132.5 ms/token (1.52x), paired drop 69.3 ms, 95% CI [61.2, 77.4], bank counters bit-identical in both arms. The lever was parallel preads, not O_DIRECT: 1 reader 6.50 tok/s, 4 readers 9.2, 8 and 16 readers 8.8. <!-- owner: w3-prefetch | worktree: /home/yydh/wt/w3 | commit: 3f09d00 -->
- [x] **W4 io admission** `llama-moe-io-admission.h` (269). Foreground against background read ordering, a budget, and cancellation. Only meaningful once W3 exists. <!-- owner: w4-admission | worktree: /home/yydh/wt/w4 | commit: 2c7258f -->
- [x] **W5 the ceiling question, and where the speed actually goes** W2a measured a shared 3200 slot / 4.8 GB bank at 81.00% hit rate, running at 6.5-6.7 tok/s without collapsing, which contradicts the earlier reading that the bank collapses past 2.4 GB. Before any per-layer backing work: interleaved A/B of shared 1024 against 2400-3200 slots, six pairs minimum. If the large bank holds, this row closes with no code and per-layer backings are never needed. If it collapses under proper interleaving, the backing work returns at the 239 Hexagon lines plus arena handling. <!-- owner: w5-backing | worktree: /home/yydh/wt/w5 | commit: 0f7edf9 -->
- [x] **P1 step profile** Break a decode step at 3200 slots into read, upload, the flush_sync inside each upload, and graph compute, to test whether the per-layer DSP drain explains the 2.08x arena gap. Timing is wall clock spent inside functions, so it does not suffer the page cache problem that makes tok/s incomparable. <!-- owner: p1-profile | worktree: /home/yydh/wt/p1 | commit: 50154c1 -->
- [x] **A1 arena design** Read the reference per-layer decode arena and size the port into this tree. The arena is now the whole remaining gap: matched shape and warm cache, ours at 3200 shared slots runs 5.05 tok/s, the reference's own shared path 4.65 (so the base engines are equal at 1.09x), the reference's per-layer window 10.50 (2.08x), and its window plus prefetch 14.60. The suspected reason is that a shared bank must drain the DSP before every upload while a per-layer arena does not, but that is not yet proven. <!-- owner: a1-arena | worktree: /home/yydh/wt/a1 | commit: 4b02173 -->
- [x] **D1 the routing drain is exposed DSP compute, closed as negative** Remove the 43.94 ms of DSP drains (27.0% of a decode step) that fire before every CPU routing split, and the 35.70 ms of CPU routing behind them if it falls out. Source: ggml-backend.cpp:2214 ggml_backend_synchronize in sched_copy_input reaching ggml-hexagon.cpp:2772, because the CPU backend has no cpy_tensor_async and the expert selection tensor is pinned to the CPU. Measure the wait-versus-copy split of the 37.64 ms before choosing an approach. Do not touch the flush_sync inside set_tiled_expert: 0.04 ms/step. <!-- owner: w5-backing | worktree: /home/yydh/wt/w5 | commit: 5ddf2de -->
- [x] **C1 closed, it was the old read path** The 35.70 ms was mostly the staging read's page cache churn, not CPU routing. On main with the new read protocol the same line item measures 3.5 ms, and `async_cpu_us` fell 46.3 to 11.2 under load. The artifact scales with device load, which is why it looked large. Nothing to build here. <!-- owner: w3-prefetch | worktree: /home/yydh/wt/w3 | commit: 4842184 -->
- [x] **W3b lookahead prefetch, negative** Prefetching into a reserved bank tail reads 2.3 records per layer to save 1.2, +50% bytes, hits fall 2559, evictions 1938 to 4497, step 134.5 to 208 ms. At 87.8% hit rate the 81% precision prediction can only aim at the misses it gets wrong, because the ones it gets right are already resident. tail 32 is worse than 16, so it is a bytes problem, not a window size problem. Code on scratch/w3-prefetch-tail d429775, not in main. See docs/moe-prefetch-tail.md. <!-- owner: w3-prefetch | worktree: /home/yydh/wt/w3 | commit: 4842184 -->
- [!] **W6 park and prewarm** `park_expert_memory`, `ensure_unparked`, `prewarm_experts`, `set_prefill_warm_enabled`, and the deferred trigger (`process_deferred`, `build_deferred_trigger`) in `slot.cpp`.
- [!] **W7 shared cache** `llama-moe-shared-cache.h` (206) and `unmap-state.h` (62). Shared residency across layers and the unmap bookkeeping.
- [x] **F1 device-side supply, closed: the reference does not have it either** The 300-600 lines a1 sized is not a device-side supply change: it is the slab-NX fusion plus the slab registry, which manages per-layer arenas and fuses gate/up matmul. The reference maps ids to slots on the host, through map_custom1 running process() 40 times per token with the same synchronizations we pay. Its 12.99 tok/s is prefetch plus window, not device-side supply, so there is nothing to port. A minimum device-side supply would be 470-730 new lines and would still stall on each miss, because the host owns admission and the read. The risk is also worse than assumed: wrong device mapping is silent, since expert ids 0-255 are valid slot numbers in a 3200 slot bank, the Release skel drops the only bounds assert, and the single-row path has no bounds check at all. See docs/moe-device-supply.md. <!-- owner: w5-backing | worktree: /home/yydh/wt/w5 | commit: 5075ce0 -->
- [x] **AR1 the per-layer window port, closed by measurement** The 2.26x that motivated it was capacity, not layout. At one latched cap (cpu0 2745600, cpu6 2668800): our shared bank runs 3.97 at 256 slots, 6.0 at 1280, 9.6 at 3200, which is 2.4x from capacity alone and reproduces the reference's own 4.65 to 10.5 curve. Inside the reference, holding capacity equal at 1280, its window is 6.0 against its own shared bank at 4.7, so the layout is worth 1.29x, not 2.26x. At matched capacity and cap our shared bank is 9.72 against the reference window's 8.7, about 9% faster, and at 1280 it is 6.0 against 6.05, level. The read protocol already captures the layout gain. What the layout could still buy is first-token latency, because separating prefill from decode lets warming run before the prefill, and that is measurable without a port. See docs/moe-window-port-plan.md. <!-- owner: w5-backing | worktree: /home/yydh/wt/w5 | commit: 2b0fc67 -->
- [ ] **T1 first token latency** Measure our time to first token against the reference at matched cap, to decide whether the prefill and decode separation is worth anything here. <!-- owner: w5-backing | worktree: /home/yydh/wt/w5 | commit: -->
- [!] **W8 custom mapping** `map_custom`, `map_custom_lookahead`, `matmul_split`. The graph side that lets a lookahead or deferred supply reach the right tensor.

## Pull requests

Open on yydhYYDH/llama.cpp, each with its experiment inside the description:
#11 batch read and O_DIRECT, #12 HVX/HMX dispatch, #13 cross-layer prediction,
#14 speculative decoding with the experts, #15 the migration documents, #16 the
resident bank with its eviction policy, #17 the per-layer slot state, record
cache and io admission, #18 the read protocol that measured 1.52x.
#18 is stacked on #17 because both register tests in the same file.

## Targets

- [ ] Decode throughput above 12 tok/s on MiniCPM, against 4.4 today and 18.9 for the official engine.
- [ ] Bank hit rate above 70%, against 55% today and 78% for the official engine.
- [ ] Read bytes per token below 150 MiB, against 306 today and about 71 for the official engine.


## How this list stays honest

The failure mode this list exists to prevent is a migration that reports
success while leaving most of the runtime behind. The first pass of this work
did exactly that: it migrated about 1300 lines of 13958 and reported the
remaining 6600 required lines as closed or unnecessary.

Three rules keep it from happening again.

1. Every row carries an owner and a commit hash. A row with no owner is not
   started, whatever a summary says. The owner is a named teammate on the
   shared task board, and the task description holds the acceptance criteria.
2. A row is `[x]` only with evidence: a test that asserts something specific,
   or a device or host measurement with its configuration. A row that turns out
   to be unnecessary is struck through with the evidence that shows why, and the
   evidence has to be a reading of the code, not a guess.
3. The Lead checks the board against this file at the end of every work round
   and reports the count of rows with an owner, rows with evidence, and rows
   still open. The counts go in the status report, so a shrinking list is
   visible rather than assumed.

The parallel work is split so write scopes do not overlap, one git worktree per
row, and rows that depend on each other are ordered by the task board rather
than by conversation.

4. A throughput number is only comparable at the same page cache state. Measured
   on this device: 1024 slots right after the phone sat idle reads 1.04 tok/s,
   the same configuration warm reads 5.2 tok/s, and the bank counters are
   identical in both runs (14922 hits, 12118 misses, 19059965952 bytes). The
   pack is 15.7 GB on a phone with 15 GB of RAM, so the answer to "was it in
   cache" dominates every other variable. A measurement that does not say which
   state it was taken in does not say anything.
5. Counter based measurements survive that problem, wall clock throughput does
   not. hits, misses and bytes_read are deterministic and reproducible across
   runs, so use them to compare configurations, and use a time based number only
   when the cache state is controlled and stated.

Three architectural conclusions in this work were wrong for exactly that reason,
all of them measurement errors rather than code errors: "the bank tops out at
1024 slots and 55% hit rate" (a 3200 slot bank reached 81%), "1600 slots
collapses past the HTP address window" (a cold cache artifact), and "the
remaining 2x is the per layer DSP drain" (the two numbers being compared were
taken in unknown cache states). The first two were caught by a reproducibility
check against recorded counters, the third by a cold against warm control at
fixed bank state.

## Rules

1. A row is only `[x]` when it has a commit, a test or benchmark, and a device or host number. A row that turned out to be unnecessary is struck through with the evidence, not silently dropped.
2. Each row has exactly one owner at a time. Write scopes on the shared task board do not overlap.
3. The target tree is the reference for structure. Do not port a moe-exp file verbatim; port what it does.
4. Every number states the configuration it was measured in.
