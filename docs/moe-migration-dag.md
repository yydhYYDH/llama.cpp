# External MoE migration DAG

Work units for migrating the expert-supply features from moe-exp onto this fork.
Each node is one reviewable change with its own experiment. Edges are hard
dependencies: a node cannot start before all its parents are merged.

The ordering here follows the code in this fork, not the old handoff plan. Six
claims of that plan did not survive verification; see `## Corrections` at the end.

## Node table

| id | what | depends on | code | experiment |
|---|---|---|---|---|
| **U1a** | batch the expert record reads: one pass per shard, dedup, optional worker threads | - | ~120 | io: baseline vs batch, threads 0/1/2/4 |
| ~~U1b~~ | overlapped read/compute inside one split | U1a | **0, closed** | none: a split carries no compute to overlap with |
| **U2a** | persistent pinned bank + cross-step expert->slot map (resident hit skips the read) | U1a | ~150 | hit rate + bytes read per token, decode |
| **U2b** | port slot manager (per-layer slots, pin, index heaps) + evict policy (lru/lfu/lfuN) | U2a | ~500 | hit rate + t/s vs U2a, several policy settings |
| **U3** | make the bank capacity contract explicit: precise pre-read rejection, a logged clamp instead of a silent one, and lift the artificial `slots > n_expert` limit | U2b | ~150 | configs that used to be refused now run; before/after clamp logs; hits and evictions at the released capacity |
| **U4a** | cross-layer prediction wiring: build the next layer's router top-k into layer N's graph, feed it through the unused `selected_experts_in` channel | U2a | ~100 | prediction hit rate; read time hidden |
| ~~U4b~~ | prefetch worker: background read of predicted experts into host staging | U4a | ~200 | **closed, no gain:** +21% bytes, A/B neutral |
| ~~U5~~ | io admission: foreground/background fifo, budget, cancel | U4b | **0, closed** | none: it admits background reads, and U4b closed without a background reader |
| ~~H1~~ | diff `hmx-mm-kernels-tiled.h` against this fork's fp/int split headers | - | **0, closed** | none (zero-change node, green device gate) |
| ~~U6~~ | elastic window: per-layer decode backings so a slot only holds one layer's records and the mapping window follows the active layer | U2b | **0, deferred** | none for hit rate: a shared 3200 slot bank already reaches 81.0% and this machine cannot hold more than 3200 slots |
| **U7** | remove the per layer DSP drain: the expert upload synchronizes the DSP once per layer, so one token drains the pipeline 40 times | U3 | ? | step timing at 3200 slots (read, upload, flush_sync count, compute), then t/s A/B with the drain removed |
| **H2** | unified HTP mm dispatch (`htp-mm-dispatch.h`), fusing five moe-exp PRs into one criterion | - | ~200 | device: t/s across row counts 1..64, HVX vs HMX crossover |
| **H3** | graph fusion on HTP | H2 | ~300 | device: operator count + t/s |
| **H4** | bank-aware `mul_mat_id`: add the bank base offset into the expert index so a resident bank needs no per-expert copy | U2a | ~200 | device: t/s of a hit step, plus bytes memcpy'd per token |

Not migrated: `slot-state`, `slot-cache`, `unmap-state` (~1800 lines). They are
not wired into the moe-exp runtime either - `slot.cpp` does not include them and
`src/CMakeLists.txt` compiles only `llama-moe-slot.cpp`. The elastic window
(the 10 hexagon files in the `(b)` class) is out of scope. It was recorded as U6
because the first capacity sweep was read as a 55% ceiling of the shared bank that
only per layer backings could pass. That reading did not survive: a shared 3200
slot bank reaches 81.0% hit rate, so U6 is deferred and U7 is next. The old reading
and the new numbers are both kept under `## Resolved nodes`.

## DAG

```
      U1a -----------> U2a --+--> U2b --> U3 --> U7
                             |
                             +--> U4a (closed with U4b)
                             |
                             +--> H4

      U6 deferred: a shared 3200 slot bank already matches the reference engine

      H2 --> H3

  (H2..H3 are independent of U1..U5)
```

Critical path for the host side: `U1a -> U2a -> U2b -> U3 -> U7`. U1b and U4b
are closed; they were both attempts to hide the read behind compute, and the
capacity sweep below shows the read is not the binding constraint. Hit rate is
now at the reference engine's level at 3200 slots, so the remaining gap is the per
layer DSP drain, not the cache.

## Why U2a is a node of its own

Without a persistent expert->slot map the fork re-reads every selected expert
every step, so nothing is ever resident. Porting the slot manager before that
exists yields code whose predicates are always false: no expert is ever present,
so eviction has nothing to choose from. U2a is fork-original work, roughly 150
lines, and it is the precondition for U2b, U3, U4a and U5.

## Why U4a is cheaper here than in moe-exp

`llm_graph_context` in this fork holds a `const llama_model & model`
(`src/llama-graph.h:1114`), so `build_moe_ffn` can index `model.layers[il + 1]`
directly. moe-exp's equivalent struct has no `model` member, which is why it had
to patch each model file. Here the prediction is wired once in the shared layer.

`build_moe_ffn` already takes `selected_experts_in` and no model in `src/models/`
passes it - an idle pass-through channel that can carry the prediction instead
of adding a second path.

Two constraints that cannot be avoided:
- the prediction for layer N+1 must be produced by layer N's graph, so the
  caller passes it to the next `build_moe_ffn` call (one line per MoE model);
- only build it for small batches, or prefill pays a router matmul per layer.

### Note on what e530dd5 absorbed

`e530dd5` keys the bank by (layer, expert) and drops the step wide protection.
Supply runs for one layer right before that layer computes, and every upload waits
for the DSP to go idle, so only the demand of the current call has to survive.

That makes cross-layer slot reuse the DEFAULT rather than a mode U3 has to add:
a layer reuses nothing it did not install, and another layer may take the slot as
soon as it is not needed. So "the union of a step does not fit" is no longer a
case to handle; it is the normal steady state.

Two things in U3 survive, and both are real:
- a bank smaller than one layer's demand is rejected before any read, with the
  numbers in the message, instead of a throw halfway through planning;
- `slots > n_expert` was rejected at init, which blocked the one configuration
  where residency pays: keeping a whole step resident needs about
  `n_moe_layers * top_k` slots, and that is 288 for a 36 layer model with top-8,
  while it has 256 experts. The bank for that config is about 260 MB.

U3 itself does not raise throughput; the policy in U2b does. Its experiment is
about availability, observability and the released capacity, and its t/s column
stays empty until U2b lands.

## Resolved nodes

**H1 closed with no work.** moe-exp's `htp/hmx-mm-kernels-tiled.h` and this fork's
`-fp.h` + `-int.h` are the same code: upstream split it in `e0f884d` (PR #32582),
whose diff deletes the 1909-line file and adds the two new ones. moe-exp's copy
is the older one - diffed against this fork's pre-split state it differs by 298
lines and this fork already had q5_0, nvfp4 and iq2_xxs dequant, which moe-exp
lacks. The nine symbols that look moe-exp-only are renames, inlining, or superseded
by this fork's DMA-queue path in `matmul-ops.c` (`push_gathered_act_rows_dma`, 16
uses; the same helper is called 0 times in moe-exp). One of them,
`dequantize_compact_q3_k_to_fp16_task`, has no callers at all.

The old plan got this wrong by seeing a file present in one tree and absent in the
other and assuming it had to be migrated, without reading the commit that deletes it.

A zero-change node ships no before/after. It closes on decisive evidence plus a
green device gate (`test-backend-ops MUL_MAT` 1965/1965, `test-hexagon-expert-upload
--compute`). Fabricating a comparison would be worse than having none.

**H3 closed with no work.** Comparing the static function sets of the two
`htp-fusion.cpp` files: moe-exp has exactly one fusion this fork lacks,
`fuse_mul_mat_id_slab_nx`, which needs the slab mechanism of the elastic window
that this migration does not bring over. This fork has nine the other tree does
not: `fuse_mul_mat_nx_glu` and its helpers, `fuse_scale_unary`, `fuse_unary_scale`,
`htp_fuse_concat_ssm_conv`, `htp_fuse_gdn_state`, and the transpose and view
helpers. Runtime confirms the fusion fires: 413 `MUL_MAT+ADD`, 343 `RMS_NORM+MUL`
and 46 `MUL_MAT_NX_SWIGLU` in one run on canoe, the last being a fork-only fusion.

So the fusion layer here is a superset for everything this migration touches.

**H3 confirmed closed, second pass.** A three-way comparison of `htp-fusion.cpp`
gives 25 functions in moe-exp, 36 here, 24 shared, and the only one moe-exp has
alone is the slab fusion. This fork carries twelve the other does not. moe-exp
also names four fusion tags this tree lacks, but none of them is registered in
its own `htp_fusion_try_fuse()`: `HTP_FUSE_SORT_COPY` and `HTP_FUSE_SUM_CLAMP`
have zero references anywhere in that tree, and the other two appear only in
test comments. The binary-ops and sum-rows kernel additions in that PR are
therefore kernels for fusions that were never wired up, which is why porting
them would add dead code.

**U1b closed: a split carries no compute to overlap with.** The supply hook is
`callback_post_split` (`ggml-backend.cpp:2373`), which runs after the split's
compute. The split that carries `ffn_moe_slots` is a CPU split
(`llama-graph.cpp:2642-2645`), its input comes from HTP, the CPU backend has no
`cpy_tensor_async` (`ggml-cpu.cpp:200`), so `ggml_backend_synchronize(input_backend)`
(`ggml-backend.cpp:2214`) drains the DSP before that split runs. `prepare()` is
therefore called with the DSP idle and the host single threaded: no compute is in
flight to hide a read behind. Measured at slots=320, `-ub 1`: prepare read 312 ms
of a 724 ms step (43%), upload 24 ms (3.3%). Hiding the read needs a prediction
and a background reader, which is U4b - and U4b shows that hiding it does not pay.

**U4b closed: staging predicted reads cannot pay off.** The code is on branch
`feat/u4b-prefetch` and stays out of main; it is off unless `LLAMA_MOE_PREFETCH`
is set. With prediction on (depth 1) the graph predicts 81.29% of the next ids
(3315 predictions, 26520 ids, 21557 matched), and the staging worker covered 76%
of the demand reads with 12% late. But the wrong predictions cost extra reads:
the run read 21% more bytes than the same run without staging, and the hidden
read time does not pay for them, so the interleaved A/B at slots=320 is neutral.
Prefetch that writes into a resident window instead of host staging would turn
the reads into later hits and reduce bytes; host staging cannot.

U5 closed with U4b. It schedules a background reader against the foreground demand
reads; with no background reader there is nothing to admit, budget or cancel. The row
stays as the step that becomes real again if a reader ever prefetches into resident
slots instead of host memory.

**Capacity sweep (first pass): the shared bank appeared to top out at 55% hit rate.** Canoe, MiniCPM Q3
pack, `-ub 1 -b 1 -c 512 --temp 0 --seed 42 -n 64`, default lru policy. Hit rate
and bytes are bank counters, so they carry no run to run noise; the t/s column is
one sequential run each.

| slots | bank | hits / demands | hit rate | bytes read | Generation t/s |
|---|---|---|---|---|---|
| 320 | 480 MB | 8915 / 27040 | 33.0% | 28.5 GB | 4.1 |
| 640 | 960 MB | 11990 / 27040 | 44.3% | 23.7 GB | 4.2 |
| 1024 | 1.5 GB | 14922 / 27040 | 55.2% | 19.1 GB | 4.4 |
| 1600 | 2.4 GB | 17837 / 27040 | 66.0% | 14.5 GB | 1.2 |

The 1600 slot t/s entry of 1.2 did not reproduce; see the correction below.

Hit rate rises almost linearly with capacity, and extrapolating it reaches the
official engine's 78.3% at about 3200 slots. That is the same slot count the
official engine uses: 80 cache plus 8 prefetch slots per layer times 40 layers,
4800 MiB of decode arena, 71 MB read per token. 1600 slots collapses the t/s
because 2.4 GB of expert bank exceeds the HTP session address window and the
mapping cost lands on every layer. So the shared bank ceiling is 1024 slots per
1.5 GB per 55%, and the gap to 78% is a backing layout problem, not a sizing one:
it needs per layer backings (U6).

**Correction: the collapse at 1600 slots and the address window claim above did
not reproduce.** Two sentences of the first pass were wrong: the 1.2 t/s at 1600
slots, and the reading that the shared bank stops at 1024 slots and needs U6 to
pass 55%. Re-measured with the same command and the same pack, after the per
layer partition experiment. All runs produced byte identical text, and the shared
counters at 640, 1024 and 1600 reproduced the first pass exactly, so the two data
sets are comparable:

| slots | bank | hits / demands | hit rate | bytes read | Generation t/s |
|---|---|---|---|---|---|
| 1600 | 2400 MiB | 17837 / 27040 | 65.97% | 14.48 GB | 5.1 |
| 3200 | 4800 MiB | 21902 / 27040 | 81.00% | 8.08 GB | 6.7, 6.5 |

The 4.8 GB allocation runs, serves records at 81.0% hit rate and does not
collapse: 5.1 t/s at 1600 and 6.7 t/s at 3200 against 5.2 to 5.3 at 1024. The
t/s column is one sequential run each, so it proves no speedup, but the 1.2
collapse is not a property of the bank size on this build. **The address window
limit is therefore not established and capacity must not be planned around it.**
A 3200 slot shared bank already exceeds the official engine's 78.3%, so the hit
rate gap is closed and U6 is not needed for hit rate.

What stops capacity at 3200 slots is memory, not the address window. At 3200
slots the bank is 4800 MiB, the run uses 6286 of the 8192 MiB HTP0 arena (model
1411 + context 4872 + compute 2), and system RAM has 5.0 GiB available at the
lowest point of the run on a 15.60 GB phone. A 4800 slot bank (7.2 GB) does not
fit. The per layer partition was measured at the same time and does not change
this either: it gains 3.22 points at 16 slots per layer, 1.65 at 25, 1.11 at 40
and loses 1.09 at 80, so it is not the lever. Full tables, the partition analysis
and the memory numbers are in `docs/moe-bank-capacity.md`.

**Why U7 is now the next node and U6 is deferred.** With hit rate at the
reference engine's level, the remaining gap is throughput: 81.0% at 3200 slots
decodes at about 6.5 t/s, while the reference engine decodes at 13.6 t/s at 78.3%
without speculation. The prime suspect is the expert upload path: if it
synchronizes the DSP once per layer, one token drains the pipeline 40 times.
That mechanism is not confirmed yet; a step timing breakdown at 3200 slots is
measuring it. U6 would only add capacity, and capacity cannot grow past 3200
slots on this machine, so U6 stays deferred until the pipeline drain is gone and
a larger bank is addressable on better hardware.

The bytes column must not be read as flash traffic. Per token the four runs read
456, 379, 306 and 232 MB, and take 244, 238, 227 and 833 ms, so the effective
rate falls from 1.87 to 1.35 GB/s while the bytes fall 33%. A 15.7 GB pack on a
15 GB phone is mostly served by the page cache. Bytes read drops 33% but the
decode time drops 7%: **the end to end speedup is not established**. An
interleaved A/B of slots 256 against 320 measured +11% mean with a 95% CI that
contains zero, which is the same reading from an independent measurement.

One observation stays unexplained and is recorded as risk, not as a defect: with
the same ubatch and prompt, outputs cluster by capacity range (slots 1024 and
1025 give one text, 1600 and 2048 give another, both deterministic). A defect
would need a dense model control run with the same harness before anyone claims
one.

**Tool defect: PPL gates need `-b 1`.** This fork's `llama-perplexity` is broken
for `-b > 1`: a dense qwen2.5-0.5b on the CPU (`-ngl 0`, no external experts)
gives PPL 7.0895 at `-b 1`, 102098.1 at `-b 32` and 214785.1 at `-b 512`. Every
PPL number for this subsystem must come from a `-b 1` run, and every device
number in this document was measured at `-ub 1` with the external MoE ubatch
clamp active. Numbers from any other batch shape are not comparable.

**Method note.** Before calling a measurement a defect, prove the tool with a
dense control. Four mechanism guesses about this bank were discarded in a row
(cross layer prepare order, several layers per split, an in-flight overwrite,
and a capacity dependent supply bug); none survived, and the time went into them
because the harness output was trusted before the harness was.

## Experiment policy

Every node ships a measurement, host or device:

- io/cache nodes: a benchmark built from a synthetic tiled pack on the local
  filesystem, reporting mean/p50/p99 over at least 100 iterations, with the
  baseline and the change measured in the same run on the same machine;
- device nodes (H1..H3): `llama-cli` throughput on a fixed device with a fixed
  bundle, same command before and after, at least three runs.

A node without numbers does not merge. Numbers from a different machine, CPU
freq or thermal state do not count as evidence.

## Corrections to the old handoff plan

1. `U1 = rewrite as the IO layer of llama_moe_cache` is a dead end: for external
   packs `src/llama-context.cpp:359` rejects `moe_cache_size != 0`. The two paths
   are mutually exclusive, the external pack uses `moe_tiled_bank`.
2. `slot-state` / `slot-cache` (~1800 lines) are not used by the moe-exp runtime
   either; the plan listed them as "must migrate ~2400 lines".
3. The slot manager is dead code until a persistent resident map exists (U2a).
4. The fork has 14 files that moe-exp has and it lacks, not 18: `htp-kparams.{cpp,h}`
   and `htp-repack.{cpp,h}` exist on both sides.
5. `ggml-hexagon.cpp` is 4172 lines here, not 4014.
6. The plan's `B0 -> B5` line treats HTP supply as independent of the host
   scheduler; in this fork the supply callback is host side
   (`llama_context::sched_supply_experts`), so H1..H3 stay separate but any
   change to slot ownership crosses both.

## Numbers that must not be reused

moe-exp's `exps/pipe-in-layer-20261105/README.md:9-23` retracts every conclusion
built on its `DUMMY_READ` / `SKIP_READ` measurements: the "IO floor", "compute
floor", "9.5% overlap", "93-94% of ceiling", "19 t/s unreachable". Those
diagnostic modes produce invalid output and their timings cannot be subtracted.

The horizon=2 result is from a different experiment
(`exps/prefetch-tuning-20261106/README.md:57-63`): about 7% faster than
horizon=4, reproduced twice, measured with the window cache enabled at 85-90%
hit rate. The fork has no window cache, so that number does not transfer until
U2a..U2b land.
