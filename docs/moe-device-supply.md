# F1: device-side expert supply, design before code

Status: design document. No runtime change is proposed yet. The prototype that
measures overlap exists on branch `feat/w5` behind `LLAMA_MOE_SUPPLY_ORACLE`,
but its run is deferred: the read and DSP numbers that decide whether the
overlap is worth anything have to be re-taken under the reference bench protocol
(`docs/bench-protocol.md`, `bfdd971`) because the earlier ones were measured at
`-c 512 -ub 1`, without `-fa auto`, and on a thermally capped phone.

## 1. What "supply on the device" concretely means

The bank holds one `(layer, expert)` record per slot, and the expert matmul
indexes the bank by slot. The tensor that carries this is `external_slots`:

- built in `src/llama-graph.cpp:2642` as `ggml_cont(selected_experts)`, pinned to
  the CPU backend at `:2644`, registered as a supply marker at `:2645`, and
  consumed by `build_lora_mm_id` (`src/llama-graph.cpp:1944-1995`) as the `slots`
  argument of `ggml_mul_mat_id_ext` for gate/up/down (`:2695-2840`);
- filled by the host in `llama_context::sched_supply_experts`
  (`src/llama-context.cpp:3288-3316`): read the ids, call
  `llama_moe_tiled_bank::prepare()` (admission, eviction, direct read into the
  bank slots), write the slot ids back into the same tensor;
- read on the DSP by `htp_mmid_prepare_mapping` / `scan_expert_ids`
  (`ggml/src/ggml-hexagon/htp/matmul-ops.c:6569-6669` and `:6455-6500`), which
  copies the ids to a DDR scratchpad, builds `matrix_row_counts` and
  `matrix_rows`, and then indexes the bank. In this kernel the id **is** the
  `src0` row: `n_as` is the bank's `ne[2]`, i.e. the slot count, and
  `assert(i02 >= 0 && i02 < n_as)` is the only bounds check.

So "device-side supply" means: a new DSP op that reads the router's expert ids
(already device-resident: `selected_experts` comes from `GGML_OP_ARGSORT`, which
we measured running on the DSP, 40 per step) plus a device-resident
`expert -> slot` table for the current layer, and writes the slot ids tensor on
the device. The `MUL_MAT_ID` kernel then stays unchanged.

Two pieces are unavoidable in that design and they are the reason the change is
not just "move a copy":

- **The table must be maintained by the host.** Admission and eviction are host
  decisions (`llama_moe_bank::decide_layer`, `llama_moe_bank_evict`); the host
  must push the layer's 256-entry `expert -> slot` table (or a per-layer delta)
  to the device after each prepare. That is ~0.5-1 KiB per layer, cheap to send,
  but it is new state that must never get out of sync with the bank.
- **A miss must come back to the host, because the host owns the read.** The
  bank is a cache: at 3200 slots the decode misses about one record per layer
  (39.2 misses per step over 40 layers). A missing record cannot be computed by
  the DSP; the host must read and upload it. Under device-side mapping the host
  no longer knows the ids, so the miss must be signalled device -> host (a small
  miss list) and resolved before that layer's matmul. This is still a host round
  trip, on the miss path instead of on every layer.

## 2. Can a1-arena's 300-600 lines be split into halves

It cannot be split into a "mapping half", because it is not a mapping change.
What a1 measured is the reference engine's slab machinery:

| reference piece | size (reference `origin/main`) | what it does |
|---|---|---|
| `fuse_mul_mat_id_slab_nx` (`htp-fusion.cpp:309-376`) | ~68 lines | fuses the two slab `MUL_MAT_ID` ops of gate and up into one `MUL_MAT_ID_SLAB_NX` op |
| slab side table + registry (`htp-slab-table.h` 54, `slab-registry.c` 302, `slab-registry.h` 22) | ~380 lines | maps a tensor to its per-layer backing (anchor/peer) and tracks valid bindings |
| slab meta in the backend (`ggml-hexagon-elastic.h` 65, backend promotion/ABI in `ggml-hexagon.cpp`) | several hundred lines | graph promotion, fixed VA, bind/unbind procs |

None of that turns expert ids into slots on the device. The reference engine's
id -> slot mapping is the same host round trip we have: its `map_custom1` op
(`llama-moe-slot.cpp:9048`) runs its `process()` on the CPU with a sync before
and after, 40 times per token. Its 12.99 t/s comes from the prefetch + window
path, not from device-side supply. **So there is nothing to port for F1; the
300-600 line figure is a different feature.**

A minimum viable device-side supply is new work, roughly:

| piece | lines (estimate) |
|---|---|
| new DSP opcode + host lowering for `expert -> slot` (read ids, read table, write slots, emit miss list) | 180-250 |
| host side: export the layer's residency map after prepare, push it with the split, read the miss list | 120-180 |
| miss protocol: fence/ordering so the layer's matmul waits only for its misses, plus the host fill path | 120-200 |
| correctness audit (host shadow map compared against device output) | 50-100 |
| **total** | **470-730** |

and it still leaves a stall per miss (about one per layer at 3200 slots), so the
read is not off the critical path yet.

## 3. The overlap prototype and what it will measure

The prototype is implemented on `feat/w5` behind `LLAMA_MOE_SUPPLY_ORACLE=1`
(scratch, not for main):

- in `ggml_backend_sched_copy_input`, the per-layer
  `ggml_backend_synchronize(input_backend)` is skipped for the `ffn_moe_slots`
  tensor, so the host never waits for the routing batch;
- `sched_supply_experts` clamps the (stale) ids into `[0, n_expert)` so the probe
  keeps reading valid records, then runs the normal prepare and upload;
- a sentinel line is logged on first use: the output is invalid by construction.

What it measures is the **upper bound** of the overlap: with the host no longer
waiting for ids, do the read (supply callback) and the DSP batches run
concurrently, and what does the step become? The expected result if the overlap
works is `max(read, DSP) + overhead`; if it is only partially concurrent the
step lands between `max` and `read + DSP`, and the measured fraction decides the
value of the whole direction.

It is not run yet, for two reasons:

1. the read and DSP numbers it is compared against were taken at `-c 512 -ub 1`
   without `-fa auto` on a capped phone; under the reference protocol
   (`-c 2048 -b 512 -ub 128 -fa auto -ngl 99`, fixed `GGML_HEXAGON_*` env, cap
   recorded) both components will have different sizes, so the overlap number
   measured today would not be the number that matters;
2. the device was busy with another agent's protocol runs and thermally capped
   when this was written.

The prototype measures an oracle, not a design: it assumes the ids are available
one batch early. A real device-side supply does not get the ids early; it gets
them at the same moment (end of the routing batch) and must then resolve misses.
So the oracle number is the ceiling, and the real gain is ceiling minus the miss
stalls minus any read-ahead cost (the prefetch attempt already showed +50%
bytes for prediction-driven read-ahead).

## 4. Risk: wrong device mapping is silent, not loud

This is the part that needs a gate before any code is believed.

- **In-range expert id is a valid slot.** The bank is a 3200-slot tensor, and
  expert ids are 0-255. If a device mapping forgets (or fails) to translate ids
  to slots, the kernel happily uses 0-255 as slot numbers. No assert fires, and
  the matmul reads the records of the wrong experts: **silent wrong weights**.
- **Negative id means "skip".** `scan_expert_ids_n` treats `i02 < 0` as a
  skipped row and `zero_skipped_dst_rows` writes zeros for it. A device map that
  returns -1 for a miss would silently drop that expert's contribution instead
  of failing: wrong output that still looks like a plausible forward pass.
- **Out-of-range slot is undefined, mostly silent in release.** The only bounds
  check is `assert(i02 >= 0 && i02 < n_as)` in `scan_expert_ids_n`; the HTP skel
  is built Release, so the assert is compiled out. For our single-row decode the
  mapping path is `count_skipped_ids_single` (`matmul-ops.c:6502`), which has no
  bounds check at all. An out-of-range slot then reads outside the bank buffer
  on the DSP: a DSP abort at best, silent garbage at worst.

Gating rules for any prototype or implementation:

1. `LLAMA_MOE_SUPPLY_ORACLE` (or any wrong-by-design mode) must log a sentinel
   and must never be used to report throughput or correctness; only the timeline
   measurement is read from it.
2. The real device mapping needs a **host shadow audit**: after each layer, the
   host keeps its own `expert -> slot` map and compares the device-written slots
   tensor against it; any mismatch aborts the context with a per-layer diff
   (`layer, expert, host_slot, device_slot`). This is the instrument that turns
   silent wrong mapping into a loud failure.
3. A **canary test**: force one known expert id to a known slot and verify that
   the output changes in the expected way; then corrupt one mapping entry and
   verify the audit fires. A gate that has never failed on purpose has not been
   shown to work (this project already lost time to a broken PPL gate and to a
   "silent wrong" that was the tool).
4. Acceptance for any real mapping change stays what it is for every other MoE
   change: byte-identical generated text at `-ub 1`, identical bank counters
   (hits/misses/bytes_read), and the shadow audit clean for the whole run.

## 5. Recommendation

- The device-side supply as scoped is **not the reference's feature and is not
  in its code**; the 300-600 line estimate belongs to the slab-NX fusion, which
  fuses gate/up matmuls and manages per-layer arenas. It would not remove our
  40 host round trips.
- A correct device-side supply is 470-730 new lines and still stalls the DSP
  chain on each miss (~1 per layer at 3200 slots), so it does not by itself give
  `max(read, DSP)`. The overlap needs a read-ahead schedule as well, and the one
  measured attempt at that (prediction prefetch) cost +50% bytes and was slower.
- The 17 t/s projection is therefore an optimistic bound of two changes
  together, not of device-side supply alone. Before any of it is built, the
  read/DSP sizes should be re-taken under the reference protocol, and the oracle
  prototype should be run on an uncapped, idle phone to give the ceiling.
- On reporting: when we compare against the reference under its protocol, our
  bank can be 3200 slots while its shared bank refuses more than 1280
  (`MoE shared slot bank exceeds the bank=32-per-layer RAM budget`). That is an
  architectural difference, not a tuned parameter, and it should be stated next
  to any comparison. A 256-slot run of ours should be included as the clean
  engine-to-engine control.

## Open items

1. Re-measure read and DSP under `docs/bench-protocol.md` (another agent owns
   that run) and replace the two numbers this note leans on.
2. Run the oracle prototype on an uncapped phone to obtain the overlap ceiling.
3. Only then decide between: (a) device-side supply plus a read schedule,
   (b) the reference's prefetch/window route with a fix for the byte problem,
   (c) closing F1 with the ceiling number.
