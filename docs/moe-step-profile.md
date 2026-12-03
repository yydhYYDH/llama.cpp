# Decode step profile at a 3200 slot external MoE bank

Status: measurement only. The timing hooks live on scratch branch `scratch/p1-profile`
(commit `6cf4bcf`), not here. Nothing in this document changes the runtime.

## Question

At 3200 slots the shared bank reaches the reference engine's hit rate (81.0% versus
78%) but not its throughput (6.2 t/s versus 13.6 t/s on the same device and model).
Hit rate no longer explains the gap. This document breaks one decode step into wall
time per component and ranks the costs.

## Setup

- Device: Canoe, serial `10AG9L1QAA003LR`, vivo SM8850, HTP v81, Android.
- Model: `minicpm47-les-hexagon.gguf` plus the `experts-htp-tiled` pack:
  15 GB, 40 MoE layers, 256 experts per layer, top-8, 3 tensors per expert
  (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`), one 1572864 B record per
  (layer, expert).
- Build: `feat/p1` (`4e65162`) plus the scratch instrumentation on `scratch/p1-profile`.
  Android preset (`arm64-android-snapdragon-release`), NDK 25.2.9519653
  (`ANDROID_PLATFORM=android-33`), Hexagon SDK 6.7.0.0, `GGML_OPENCL=OFF`,
  `GGML_HEXAGON=ON`, `-O3`, built with `-j 2` / `-j 3`.
- Run:

```
LD_LIBRARY_PATH=/data/local/tmp/p1/bin
GGML_HEXAGON_LIBHTP_DIR=/data/local/tmp/p1/lib
GGML_HEXAGON_MBUF=8G
llama-cli -lv 4 --no-warmup -m minicpm47-les-hexagon.gguf \
    --moe-experts experts-htp-tiled --moe-slot-bank 3200 --device HTP0 \
    -ngl all -c 512 -ub 1 -b 8 -n 64 --temp 0 --seed 42 \
    -p 'Explain how rain forms in clear simple English.'
```

- Prompt 20 tokens, 64 sampled. The profile averages 65 decode steps (`-n 64` runs one
  extra forward that produces no sampled token), and the CLI eval number covers 64.
- Timing is off unless `LLAMA_MOE_STEP_PROFILE=1` and `GGML_HEXAGON_STEP_PROFILE=1`.
  With them off the same binary reproduces the harness counters below.

## Harness check

Shared-mode counters, profile hooks off, `-ub 1 -b 8 -n 64`. Counters are
deterministic, so these are independent of page cache and thermal state.

| slots | hits / misses / bytes_read measured | expected | result |
|---|---|---|---|
| 1024 | 14922 / 12118 / 19059965952 | 14922 / 12118 / 19059965952 | match |
| 640 | 11990 / 15050 / 23671603200 | 11990 / 15050 / 23671603200 | match |
| 1600 | 17837 / 9203 / 14475067392 | 17837 / 9203 / 14475067392 | match |
| 3200 | 21902 / 5138 / 8081375232 | 81.0% of 27040 demands | 81.0% hit |

The 1024 counter set was reproduced on both builds used here (before and after the
scheduler instrumentation), so the numbers are comparable to earlier rounds.

## Step shape

From the per-step line, every decode step at 3200 slots:

```
n_tokens=1 n_ubatch=1 n_splits=81 (40 CPU splits + 41 HTP splits)
prepares=40  read_calls=23.7  upload_calls=117.5  misses=39.2
```

One row per step is confirmed. The step is not paying for a larger batch anywhere:
`n_tokens` and `n_ubatch` are 1, and the 81 splits are the 40 layer routing splits on
CPU plus the 40 layer compute splits on HTP (plus one input split).

A correction to the expectation in the task: at 81.0% over the whole session the 5138
misses do not divide as 80 per decode step. The bank starts empty, so the 20 prompt
steps carry 2592 of the misses (129.6 per step while the bank fills) and the 65 decode
steps carry 2546 (39.2 per step, 61.6 MB read per step). The steady-state decode read
is 61.6 MB/token, not 126 MB/token; the 8.08 GB session total is dominated by the
first pass filling 3200 slots.

## Step breakdown

Decode steps at 3200 slots, profile on. `r5` is the quiet-device run (loadavg 8.3,
6.15 t/s), `r4` the same build and config on a slightly busier device (loadavg 8.2,
5.79 t/s), shown to show which parts move. Rows are disjoint and sum to the measured
step.

| line item | r5 ms/step | r5 share | r4 ms/step | r4 share |
|---|---|---|---|---|
| `read_records` of the misses (23.7 calls, 61.6 MB) | 71.56 | 43.9% | 88.24 | 51.1% |
| `flush_sync` drain before each CPU routing split (40 per step) | 37.64 | 23.1% | 37.35 | 21.6% |
| CPU routing splits, 40 per step (router matmul, top-k, softmax) | 35.70 | 21.9% | 28.81 | 16.7% |
| HTP split enqueue, 41 per step | 7.94 | 4.9% | 8.29 | 4.8% |
| `flush_sync` at the end of the step (scheduler synchronize) | 6.26 | 3.8% | 6.28 | 3.6% |
| upload memcpy, `set_tiled_expert`, 117.5 calls | 3.51 | 2.2% | 3.23 | 1.9% |
| `flush_sync` inside `set_tiled_expert`, 117.5 calls | 0.04 | 0.0% | 0.02 | 0.0% |
| copies, prepare bookkeeping, scheduler loop | 0.36 | 0.2% | 0.36 | 0.2% |
| **measured decode step** | **163.00** | **100%** | **172.57** | **100%** |

Sum check: `71.56 + 37.64 + 35.70 + 7.94 + 6.26 + 3.51 + 0.04 + 0.36 = 163.01`,
against a measured 163.00 ms. For `r4`: `88.24 + 37.35 + 28.81 + 8.29 + 6.28 + 3.23 +
0.02 + 0.36 = 172.58`, against 172.57 ms.

Nesting, so the counter names are unambiguous:

```
step          = scheduler graph_compute wall + end-of-step synchronize + setup
graph_compute = read + upload + CPU routing + HTP enqueue + flush drains in copies + slivers
supply (post-split callback, 40 per step) = prepare = read + upload + plan/bookkeeping
upload        = flush_sync in set_tiled_expert + memcpy
```

The `graph_compute` wall time is 156.7 ms of the 163.0 ms step (96.1%). That is the
container, not an explanation: 71.6 ms of it is record reads and 37.6 ms of it is DSP
drain waits, both measured directly.

## flush_sync: calls and cost

| quantity | value |
|---|---|
| `flush_sync` calls per decode step | 198.5 |
| total `flush_sync` wall time per step | 43.94 ms (27.0% of the step) |
| calls above 1 ms | 8.6 per step, 14.52 ms total, max 7.1 ms |
| calls from `set_tiled_expert` per step | 117.5 |
| `set_tiled_expert` flush time per step | 0.04 ms (0.02% of the step, 0.3 us per call) |
| flush time in the input-copy phase | 37.64 ms |
| flush time at the end of the step | 6.26 ms |

The line the task pointed at is

```cpp
// ggml/src/ggml-hexagon/ggml-hexagon.cpp:3619, inside ggml_backend_hexagon_set_tiled_expert
sbuf->sess->flush_sync();
```

It costs 0.04 ms per step across 117.5 calls. It is cheap because the DSP has already
been drained earlier in the same layer, before the upload runs, so the queue is empty
by the time this line executes. Stopping that one flush would save 0.04 ms of a
163 ms step.

The drains that actually cost 43.9 ms are paid by the scheduler copy path, once per
CPU routing split:

```cpp
// ggml/src/ggml-backend.cpp:2214, inside ggml_backend_sched_copy_input
ggml_backend_synchronize(input_backend);
```

The CPU backend has no `cpy_tensor_async`, so this synchronize reaches

```cpp
// ggml/src/ggml-hexagon/ggml-hexagon.cpp:2772, inside ggml_backend_hexagon_synchronize
sess->flush_sync();
```

and waits for all queued DSP work before the router output is copied to the host.
Smaller amounts come from the prefetch path (`ggml_backend_hexagon_get_tensor_async`,
`ggml-hexagon.cpp:3166`) and from host-buffer `set_tensor` (`ggml-hexagon.cpp:944`).
At 40 routing splits per step the copy-phase drain costs 37.64 ms, about 0.94 ms per
layer, and the DSP is idle for the whole host read and routing window that follows.

So the "one pipeline drain per layer" hypothesis is right about the mechanism and
wrong about the site: the drain is not the upload's `flush_sync`, it is the HTP-to-CPU
copy of the router ids that the synchronous supply needs before it can plan slots.

## Ranked costs

1. `read_records` of the missing expert records: 71.6 ms, 43.9% of the step
   (23.7 calls, 61.6 MB, 0.86 GB/s effective). This is on the critical path: the
   record must be read and uploaded before the layer's expert matmul can run.
2. `flush_sync` DSP drains: 43.9 ms total, 27.0% of the step, of which 37.6 ms
   (23.1%) is the per-layer drain before the routing copy, 6.3 ms (3.8%) is the
   end-of-step drain, and 0.04 ms is the suspected upload line.
3. CPU routing splits: 35.7 ms, 21.9%.

The two named top costs are 115.5 ms, 70.9% of the step. The rounded CPU routing cost
is a close third, and it is serial behind the drain because the routing needs the
router output.

## What this says about the 2x

Measured step: 162.5 ms/token (6.15 t/s) at 3200 slots, quiet device, 4.9 GB of system page cache before the run. Reference engine: 73.5 ms/token
(13.6 t/s) at 78% window hit. Ratio 2.21x.

- The step is a plain serial sum. Read (71.6) + drains (43.9) + CPU routing (35.7) +
  HTP enqueue (7.9) + upload memcpy (3.5) = 163.0 ms, and nothing in it overlaps
  anything else. Every drain forces the DSP idle while the host reads records and
  computes routes; every read happens while the DSP has already gone idle.
- Bytes are not the problem. Steady-state decode reads 61.6 MB/token, below the
  reference's ~71 MB/token. At the measured 0.86 GB/s the reference's 71 MB would cost
  about 82 ms if it were serialized, and its whole step is 73.5 ms, so it must overlap
  reads with compute. We cannot: the supply is synchronous and drains the DSP 40 times
  per step.
- The flush wait cannot be split further from the host side. The 43.9 ms is wall time
  spent waiting for the DSP to become idle, 40 times per step. Some of it is real DSP
  work that a pipelined design would still pay; the host-side counters cannot tell
  useful DSP work from drain overhead.
- Arithmetic bound on overlap alone: if record reads were hidden behind the other
  91.4 ms, the step would be 91.4 ms, 10.9 t/s. That is necessary but not sufficient
  for 13.6 t/s; the residual 18 ms must be a cheaper non-read chain (drain plus CPU
  routing plus enqueue), which this profile cannot attribute further without DSP-side
  counters.
- Cache state matters for the t/s column, not for the counters. Another agent measured
  1024 slots at 1.04 t/s cold versus 5.2 t/s hot with identical counters
  (14922/12118/19059965952). This profile's t/s numbers are therefore only meaningful
  with their conditions attached; all runs here are listed below. The component
  proportions held in both the busy and the quiet run (read 43.9-51.1%, drains
  25.3-27.0%, CPU routing 16.7-21.9%), so the structural finding does not depend on
  cache state.

Run conditions for every measured run (cache is `Cached` from `/proc/meminfo` before
the run, load is the 1 min loadavg before the run):

| run | slots | hits/misses | eval ms/token | t/s | Cached | MemAvailable | loadavg |
|---|---|---|---|---|---|---|---|
| p3200-r1 | 3200 | 21902/5138 | 205.01 | 4.88 | 4148 MB | 10320 MB | 31.3 |
| p3200-r2 | 3200 | 21902/5138 | 196.43 | 5.09 | 4601 MB | 11135 MB | 22.8 |
| p3200-r3 | 3200 | 21902/5138 | 208.88 | 4.79 | 4818 MB | 11410 MB | 17.5 |
| p3200-base-hot (profile off) | 3200 | 21902/5138 | 199.03 | 5.02 | 7362 MB | 11502 MB | 12.2 |
| p3200-r4 | 3200 | 21902/5138 | 172.61 | 5.79 | 4383 MB | 11522 MB | 8.2 |
| p3200-r5 | 3200 | 21902/5138 | 162.50 | 6.15 | 4983 MB | 11563 MB | 8.3 |
| chk-1024 | 1024 | 14922/12118 | 220.97 | 4.53 | 4900 MB | 11476 MB | 15.5 |
| chk-640 | 640 | 11990/15050 | 181.26 | 5.52 | 7973 MB | 11501 MB | 13.2 |
| chk-1600 | 1600 | 17837/9203 | 223.74 | 4.47 | 8838 MB | 11516 MB | 11.4 |
| chk2-1024 | 1024 | 14922/12118 | 188.61 | 5.30 | 5124 MB | 11539 MB | 9.6 |

The 3200 slot t/s moves from 4.79 to 6.15 across these runs with identical counters,
following device background load. The earlier capacity sweep's 1.2 t/s at 1600 slots
did not reproduce here (4.47 t/s), and the task table's 6.5 t/s at 3200 slots is 6.15
t/s on the quietest run, which is the same measurement within this run-to-run spread.

## What to fix, with the measured size

1. Remove the per-layer DSP drain before the routing copy. Worth 37.6 ms/step (23.1%).
   This needs the router ids on the host without a full `flush_sync`: predict the next
   layer's routes while the current layer computes, or keep the routing on the DSP.
   Stopping the upload's own `flush_sync` is not this fix; it is worth 0.04 ms/step.
2. Overlap the record reads with DSP work. Worth up to 71.6 ms/step (43.9%) on the
   critical path; alone it caps the step at about 91 ms (10.9 t/s).
3. Both together leave the DSP compute and the CPU routing chain on the critical path.
   The profile puts that at up to 88 ms (about 11 t/s) unless routing moves off the
   serial path too. Reaching 73.5 ms needs a shorter non-read chain than this tree has
   today; that is an inference from the arithmetic, not a measured result.

## Caveats

- The profile adds one scheduler synchronize at the end of each step. The profiled
  decode mean (163.0 ms) is within 0.5 ms of the CLI eval time for the same run
  (162.5 ms), so the hooks do not measurably change the step.
- The 65-step decode mean includes one forward with no sampled token; the CLI number
  covers 64 sampled tokens.
- All numbers are one device, one pack, `-ub 1`, `-c 512`. The step shape (1 row, 81
  splits) is checked per step, but the split count depends on the graph.
- The official engine's 13.6 t/s was not measured in this task. Its cache and thermal
  state must be recorded before the 2.21x ratio is used as a steady-state claim.

## Update: the breakdown on current main (`3f09d00`)

The table above was taken with the old read protocol. main now reads the shard parts
straight into their slots with four parallel preads over O_DIRECT, so the read and the
CPU split changed. Re-measured with the same instrumentation, medians of the 64 decode
steps, warm page cache (4.8-5.4 GB `Cached`), device loadavg 5.8-8.9:

| line item | old protocol ms/step | current main ms/step | share |
|---|---|---|---|
| read_records of the misses | 77.1-85.3 | **47.8** | 43% |
| DSP drain waits (`flush_sync`) | 43.7 | **44.1** | 40% |
| CPU routing splits | 9.8-18.7 | **3.5** | 3% |
| HTP split enqueue | 8.1-8.6 | **9.5** | 8.5% |
| end of step synchronize | 6.3 | **6.3** | 6% |
| measured decode step | 143.6-160.3 | **111.8** | 100% |

Same session, same binary, the arm is switched by env (`LLAMA_MOE_IO_CRC=1
--moe-io-threads 1 --no-moe-io-direct` against the defaults). The bank counters are
identical in both arms (21902 hits, 5138 misses, 8081375232 bytes).

Two corrections to the old table follow from this. First, the CPU routing was not
35.7 ms of real work: part of it was page-cache churn from the buffered staging reads,
and it goes to 1.5-5.5 ms once the reads are unbuffered and direct. Second, the read
is no longer dominant on its own; the read (47.8) and the exposed DSP execution (44.1)
are now balanced, and together they are 82% of the step.

The step is still a plain serial sum, so hiding the read inside the DSP wait would put
the step at about 63 ms (15.9 t/s). The per-layer window is 1.1 ms, which at the current
1.3-1.6 GB/s per record covers 0.9-1.2 records, against the 1.2 records a layer
actually misses. Lookahead that reads the predicted top-8 needs 2.0-2.9 records to
cover 0.6-1.2 of them, which is why it costs 50% more bytes and loses; see
docs/moe-prefetch-tail.md.
