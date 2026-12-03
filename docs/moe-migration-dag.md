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
| **U1b** | overlapped read/compute inside one split: claim under lock, read outside, publish under lock | U1a | ~80 | io: per-layer latency, read time exposed on critical path |
| **U2a** | persistent pinned bank + cross-step expert->slot map (resident hit skips the read) | U1a | ~150 | hit rate + bytes read per token, decode |
| **U2b** | port slot manager (per-layer slots, pin, index heaps) + evict policy (lru/lfu/lfuN) | U2a | ~500 | hit rate + t/s vs U2a, several policy settings |
| **U3** | make the bank capacity contract explicit: precise pre-read rejection, a logged clamp instead of a silent one, and lift the artificial `slots > n_expert` limit | U2b | ~150 | configs that used to be refused now run; before/after clamp logs; hits and evictions at the released capacity |
| **U4a** | cross-layer prediction wiring: build the next layer's router top-k into layer N's graph, feed it through the unused `selected_experts_in` channel | U2a | ~100 | prediction hit rate; read time hidden |
| **U4b** | prefetch worker: background read of predicted experts into resident slots, with claim/publish against `flush_sync` | U4a | ~200 | late-job rate, t/s |
| **U5** | io admission: foreground/background fifo, budget, cancel | U4b | ~300 | t/s under IO pressure; cancellation on abort |
| ~~H1~~ | diff `hmx-mm-kernels-tiled.h` against this fork's fp/int split headers | - | **0, closed** | none (zero-change node, green device gate) |
| **H2** | unified HTP mm dispatch (`htp-mm-dispatch.h`), fusing five moe-exp PRs into one criterion | - | ~200 | device: t/s across row counts 1..64, HVX vs HMX crossover |
| **H3** | graph fusion on HTP | H2 | ~300 | device: operator count + t/s |
| **H4** | bank-aware `mul_mat_id`: add the bank base offset into the expert index so a resident bank needs no per-expert copy | U2a | ~200 | device: t/s of a hit step, plus bytes memcpy'd per token |

Not migrated: `slot-state`, `slot-cache`, `unmap-state` (~1800 lines). They are
not wired into the moe-exp runtime either - `slot.cpp` does not include them and
`src/CMakeLists.txt` compiles only `llama-moe-slot.cpp`. The elastic window
(the 10 hexagon files in the `(b)` class) is out of scope unless slab release is
wanted.

## DAG

```
                       +--> U1b
      U1a ------------+
                       +--> U2a --+--> U2b --> U3
                                  |
                                  +--> U4a --> U4b --> U5
                                  |
                                  +--> H4

      H2 --> H3

  (H2..H3 are independent of U1..U5)
```

Critical path for the host side: `U1a -> U2a -> U4a -> U4b -> U5`.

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
