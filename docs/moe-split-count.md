# S1 closed: the 40 waits are 40 DSP batches, not sync overhead

Status: closed, no runtime change. The task was to cut the 40 per-layer
synchronization waits by reducing the number of graph splits. The measurements
below show that the number of waits is not what costs the time: the waits are the
DSP executing its batches, so merging synchronization boundaries cannot reduce
the wait line, and the one round trip per layer is forced by the graph
dependency. Nothing below proposes a code change.

## Where we are

Main `3f09d00`, health-checked session: a fixed `-n 16` baseline read
108.4 ms/token and a profiled `-n 64` decode read 101.1 ms/token (9.89 t/s),
bank counters 21902 hits / 5138 misses / 1938 evictions / 8081375232 bytes in
both. The device was healthy by the measurement rule (about 100 ms/token).

Profiled decode step on that build:

| component | ms/step |
|---|---|
| step | 100.74 |
| graph compute | 94.44 |
| supply callback (read + upload + plan) | 43.14 |
| DSP waits in input copies (40 waits) | 39.47 |
| `flush_sync` total | 45.72 |
| HTP split enqueue | 6.48 |
| CPU routing splits (40) | 5.30 |
| end-of-step sync | about 6.25 |

Splits per step: 81, of which 40 CPU and 41 HTP. One wait per CPU split,
39.47 / 40 = 0.99 ms each.

## What the splits contain, measured

Node histogram added to the P1 profiler for this task (`feat/w5`):

| side | splits/step | nodes/split | content |
|---|---|---|---|
| CPU | 40 | 1 | one `GGML_OP_CONT` per layer, 8 int32 ids = 32 bytes |
| HTP | 41 | 97.6 | the layer's expert matmuls, the next layer's attention, router and arg-sort |

HTP op counts per decode step: `MUL_MAT_ID` 120 (3 per layer: gate, up, down),
`MUL_MAT` 430, `ARGSORT` 40, `SOFT_MAX` 40, `GET_ROWS` 104, plus norms, views and
the SSM/attention chain. The arg-sort that selects the experts is already on the
DSP; the only thing that crosses to the host is the 8 ids. Option 3 of the task
("keep the arg-sort on the device while only the ids come back") is already the
current design, and the id tensor is 32 bytes, so the copy is not the cost.

## Why there is one round trip per layer

The HTP batch between two routing boundaries contains layer L's expert matmul
and layer L+1's attention, router and arg-sort. The host needs the ids from that
arg-sort to choose layer L+1's slots, and the next HTP batch (layer L+1's expert
matmul) cannot be enqueued until the slot records are uploaded. So a host
round trip per layer is exactly the data dependency:

```
HTP batch: expert L + attention L+1 + router L+1
host:      sync, ids, choose slots, read+upload records for L+1
HTP batch: expert L+1 + attention L+2 + router L+2
```

Two layers cannot share one boundary: the second boundary's ids are router L+2,
which needs attention L+2, which needs expert L+1, which needs the supply of
L+1 to have happened first. That is circular. Merging is not expressible in this
graph without moving the supply itself off the host.

## What the wait actually is: the DSP executing one batch

The hexagon profile (`GGML_HEXAGON_PROFILE=1`) reports per-batch DSP time. One
decode step has 41 batches (one per HTP split). The batch times summed over a
decode step in a health-checked session:

| decode step | batches | DSP time summed |
|---|---|---|
| 1 | 41 | 42.85 ms |
| 2 | 41 | 42.89 ms |
| 3 | 41 | 42.99 ms |

Mean batch 0.91 - 1.05 ms, largest 6.25 ms. The host-side wait on the same build
is 39.47 ms across 40 waits plus the end-of-step drain (total `flush_sync`
45.72 ms). The two accounting methods agree on the size of the block to within
the 2-3 ms that the profiled build differs from the plain one; the point is that
the 40 waits are 40 of those 41 batches, not a per-sync overhead. This
agrees with the queue-depth measurement from `moe-routing-drain.md`: the queue
holds one batch at every drain, and the wait is that batch.

Consequence: fewer synchronization boundaries would mean fewer, longer waits over
the same 43 ms of DSP work. The wait line cannot drop by merging syncs, and the
6.3 ms "end-of-step sync" is the same DSP time seen once more, not a separate
overhead. Removing the CPU split entirely (reading the ids directly in the supply
callback) would take the split count from 81 to 41 and leave the 40 waits in
place; it is not worth code.

## The reference engine has the same round trips

The reference engine runs 40 slot-runtime `process()` calls per token with a
synchronize before and after each, and reaches 10.5 t/s with its per-layer window
and no prefetch, against our 10.0. Its structure is the same one-round-trip-per-
layer design (its routing node is one `ggml_map_custom1` per layer,
`llama-moe-slot.cpp:9048`). The difference between 10.5 and 12.99 t/s is the
prefetch path, and w3 measured that the prefetch itself is structurally blocked:
at 87.8% hit rate the predictions that are right are mostly already resident, so
a prefetch reads 50% more bytes for 32% coverage and makes the step slower.

## What would actually help, with the numbers

The 43 ms of DSP time and the 47.8 ms of record read are both on the critical
path and alternate with each other because of the round trip. Only moving the
supply to the device removes the alternation and lets the read overlap the DSP:

```
today:   read 47.8 + DSP 43.0 + enqueue/CPU/sync ~10  = 100.7 ms
fusion:  max(read 47.8, DSP 43.0) + ~10               = about 58 ms  (17 t/s)
```

That is the 300-600 line device-side mapping fusion a1-arena sized, with device
risk; it is the only path that touches this line. There is no split-merging or
sync-narrowing change below it that can remove the 43 ms.

## Recommendation

Close S1 with no code change. Do not attempt to reduce the split count: the
measurement shows the waits are DSP execution, one batch per layer, and the
one-round-trip-per-layer structure is the data dependency, not a scheduler
artifact. If the remaining gap matters, the work item is the device-side supply
fusion, not the split count. The health-check rule in
`docs/backend/snapdragon/README.md` was corrected in the same commit: the
measurement baseline, not the cooling sensors, decides whether the device is
usable.

## Instrumentation

On `feat/w5`, not for main: P1's profiler from `scratch/p1-profile` (`6cf4bcf`)
plus the split/node counters added for C1 and S1, and the existing
`GGML_HEXAGON_PROFILE=1` per-batch DSP timing. Runs on canoe `10AG9L1QAA003LR`,
`--ub 1 -c 512`, 3200 slot bank, `GGML_HEXAGON_MBUF=8G`.
