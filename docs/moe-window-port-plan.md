# AR1: port plan for the per-layer decode window, and a check first

Status: plan, no port code yet. The reference layout is understood and mapped
onto this tree's architecture below. Before writing it, one measurement can
decide whether it is worth doing at all, because the reference's own A/B that
justifies the 2.26x compares very different capacities (see the next section).

## The reference layout, as read from the source

`src/models/qwen35moe.cpp:65-...` in `/home/yydh/moe-exp` at `origin/main`:

- One base tensor per group. Group key `(family, bytes_per_expert, ggml_type,
  backend device)`. Family is one of gate_up / gate / up / down.
- `base ne[2] = prefill_cap + sum(width(layer) for layer in group)`.
  - prefill view, shared by the group, at offset 0, `ne[2] = prefill_cap`.
  - decode view, one per layer, at `prefill_cap + sum(preceding widths)`,
    `ne[2] = c_L + K`.
- Grouping by `bytes_per_expert` is not cosmetic: the comment measures the V4.7
  `down` tier mix at 20 x Q6_K (860160 B/expert) and 20 x Q4_K (589824 B/expert).
  Every tensor's slot stride must be its own layer's `bytes_per_expert`; aliasing
  different tiers into one base makes the non-leader views address with their own
  stride, so each layer is self-consistent but layers overwrite each other
  silently.
- The prefill region is physically separated from the decode views so load-time
  warming survives a prefill; the cost is `prefill_cap` extra slots per group
  (256 slots, about 330 MiB per group on this model).
- The reason for the small per-tensor `ne[2]` in the reference is `mul_mat_id`'s
  `ne[2] <= 1024` limit on Metal. It is a per-tensor limit, not a total-capacity
  limit.
- `moe_decode_window()` (default 80, `0` disables, `auto` = bank/layers),
  `moe_layer_windows()` (`LLAMA_MOE_LAYER_WINDOWS="0:128,1:80"`, unlisted layers
  get the base value, clamped to `[n_expert_used, 1024]`),
  `moe_prefetch_slots()` (`K`, from `LLAMA_MOE_LOOKAHEAD_PREFETCH` depth,
  normalized), `moe_dynamic_window()` (`LLAMA_MOE_DYNAMIC_WINDOW`, base holds only
  prefill slots and the `.dec` views are not created), `moe_phase_reuse()`
  (`LLAMA_MOE_PHASE_REUSE`, prefill and decode overlap when the window is not
  dynamic).

## The check that comes before the port

The task says the reference's window is worth 2.26x "at similar capacity":
window off (its own shared bank at `BANK=256`) is 4.65 t/s, window on is 10.5.
Those are **not** similar capacities: 256 slots against 3200 slots
(80 per layer x 40, prefetch off). The reference cannot run its shared bank at
3200 because `--moe-slot-bank 3200 WINDOW=0` fails its own RAM budget
(`MoE shared slot bank exceeds the bank=32-per-layer RAM budget`, i.e. 1280
slots max).

Our tree already runs a 3200 slot shared bank, and under the new read protocol it
reaches about 10.0 t/s, which is already the same as the reference's 3200 slot
window at 10.5. So at equal capacity the layout is worth about 5%, and the 2.26x
in the reference A/B is most likely the capacity jump from 256 to 3200 slots
(12.5x more slots, hit rate roughly 30% -> 81%), not the layout.

The cheap decisive check, two short runs on our own engine at the current
protocol (no port, no new code):

| run | bank | expected if the layout is the reason |
|---|---|---|
| ours, `--moe-slot-bank 256` | 256 | about 4-5 t/s (same shape as the reference's 4.65) |
| ours, `--moe-slot-bank 1280` | 1280 | between the two |

If our 256 -> 3200 shared-bank curve reproduces the reference's 4.65 -> 10.5,
then the 2.26x is capacity and the port's equal-capacity ceiling is ~5%; the port
should then be justified on the other benefits (prefill/decode separation for
first-token latency, per-layer widths, prefill bank reuse), not on decode t/s.
If our 256 slot bank is much faster than 4.65, the reference's shared-bank path
is slow for a different reason and the layout may carry more of the 2.26x.

The second, stronger version of the check runs on the reference engine at equal
capacity: `WINDOW=0 BANK=1280` against `WINDOW=24 DEPTH=8 PREFETCH=0` (40 slots
per layer = 1600 total; or `WINDOW=16 DEPTH=8` = 960 total). Both are the same
engine, same capacity, layout the only difference. Two runs on the reference
binary. This is the cleanest possible attribution and costs no port work.

## What the port means in this tree (it is not qwen35moe.cpp)

In the reference the experts are model tensors, so the layout is built in
`load_arch_tensors`. In this tree the external experts are not model tensors at
all: they are read from the pack by `llama_moe_tiled_bank` at context creation,
which creates one bank tensor per `(family, type, shape)` geometry and one
allocation each (`src/llama-moe-tiled-bank.cpp`). So the port target is:

| reference piece | this tree's home | note |
|---|---|---|
| group key `(family, bytes_per_expert, type, device)` | `llama_moe_tiled_bank::impl` | add `bytes_per_expert` to `geometry`; the manifest has it |
| base with `prefill_cap + sum widths` | bank allocation | one buffer per group; the group leader tensor gets the full `ne[2]` |
| prefill view, per-layer `.dec` views | `ggml_view_3d` on the base, offset in slots | the expert backend stride is derived from type and `ne`, so views must keep the same `ne[0..1]`; assert `slot_stride == bytes_per_expert` |
| `moe_decode_window/layer_windows/prefetch_slots/dynamic/phase_reuse` | `llama_model` / context params | new env-gated getters, same names and defaults |
| `.dec` tensors used by the graph for decode | `build_moe_ffn` / `get_experts()` | choose prefill tensor for `n_tokens > 1`, decode view for the decode phase |
| slot runtime with per-layer c+K windows | `src/llama-moe-slot-state.*`, `slot-cache.*` (already on main) | wire per-layer windows to those |
| arena handling in the backend (~239 lines in the reference) | `ggml-hexagon.cpp` | only if the dynamic mode is ported; the static layout needs no backend change |

Estimated size, excluding tests: bank/grouping/views ~250-350 lines, model
getters and env parsing ~150, graph wiring ~80-120, slot runtime wiring ~200-300,
dynamic arena (optional) ~150-250, shadow audit + canary ~120-180. So ~950-1350
lines for the static path, more with the dynamic arena. This is not a 239-line
port in our architecture; the 239-line figure is the backend arena on top of a
model-side layout that does not exist here.

## Correctness gates to build with it

1. `bytes_per_expert` is part of the group key, and every view asserts
   `ggml_hexagon_expert_slot_size(view) == bytes_per_expert`; a mixed-tier group
   is a hard error, never a warning.
2. Host shadow audit: per layer, compare the device-visible slot contents against
   the host map, abort with `(layer, expert, host_slot, device_slot)`.
3. Canary: corrupt one mapping entry on purpose and assert the audit fires; run
   it once and record the log line.
4. Keep the current shared bank as a selectable control arm (`--moe-slot-bank`
   path unchanged), because every measurement in this project depends on it.
5. Acceptance for the window path: byte-identical output at `-ub 1`, unchanged
   bank counters, plus its own hit rate and bytes so the A/B says whether the
   change altered what is read as well as when.

## Recommendation

Do the two-run equal-capacity check first (ours at 256 and 1280 slots under the
current protocol, or the reference at 1280 slots with window on and off). If the
2.26x is capacity, the port's expected decode gain is ~5% and its real value is
first-token latency and prefill, and the priority should be re-set by the Lead
before ~1000 lines are written.

## Check results, taken before the port

All runs at the same latched cap (`cpu0=2745600`, `cpu6=2668800`, `cdsp 0/12`),
`N=64`, `GGML_HEXAGON_MBUF=8G`, 18 s between runs, same pack.

### Our shared bank capacity curve (our binary, `-c 512 -ub 1 -b 8`)

| bank slots | t/s | hit rate |
|---|---|---|
| 256 | 3.97 / 3.94 | 0 / 27040 miss, hits 0 |
| 1280 | 5.45 / 6.56 | 16411 / 10629, 60.7% |
| 3200 | 9.64 / 9.38 | 21902 / 5138, 81% |

256 -> 3200 is 2.4x on capacity alone, which already reproduces the reference's
2.26x (4.65 -> 10.5) without any layout change.

### Equal capacity on the reference engine (official protocol, window vs its shared bank)

| configuration | slots | t/s |
|---|---|---|
| `WINDOW=0 BANK=1280` | 1280 shared | 4.8 / 4.6 |
| `WINDOW=24 DEPTH=8 PREFETCH=0` | 1280 window (32/layer) | 6.0 / 6.1 |
| `WINDOW=72 DEPTH=8 PREFETCH=0` | 3200 window (80/layer) | 8.7 / 8.9 |

So inside the reference, the layout is worth 1.29x at 1280 slots (4.7 -> 6.05),
and the rest of the 2.26x is capacity: 1280 -> 3200 window is 6.05 -> 8.8.

### Our shared bank against the reference window at matched cap and slots

| engine | slots | t/s |
|---|---|---|
| ours, shared bank | 3200 | 9.72 / 9.56 |
| reference, per-layer window `W=72 D=8 PREFETCH=0` | 3200 | 8.7 / 8.9 |

At the same cap and the same total slots our shared bank is about 9% faster than
the reference's per-layer window, and at 1280 our shared bank (6.0) already
matches the reference's window (6.05) while beating its shared bank (4.7).

Conclusion: the 2.26x was capacity, the layout is 1.29x inside the reference at
1280 slots, and our read protocol already captures that 1.29x in the shared
bank. Porting the layout for decode throughput would be neutral to negative at
3200 slots. The remaining honest value of the window layout is first-token
latency (prefill/decode physical separation lets warming run before the prefill)
and per-layer widths, not decode t/s.
