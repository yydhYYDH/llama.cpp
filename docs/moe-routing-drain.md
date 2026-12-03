# D1 closed: the drain is exposed DSP compute, not waste

Status: closed with no runtime change. The task was to remove or shrink the
43.94 ms of `flush_sync` DSP drains per decode step (27.0% of a 162.5 ms step).
The measurement below shows the drain cannot be narrowed from the host side, and
names what can hide it instead.

## What was measured

Same instrumentation as the step profile in
[moe-step-profile](moe-step-profile.md): the scratch profiler from
`scratch/p1-profile` (`6cf4bcf`), gated by `LLAMA_MOE_STEP_PROFILE` and
`GGML_HEXAGON_STEP_PROFILE`, plus two read-only counters added for this task:

- `copy_wait_us` / `copy_data_us` / `copy_n`: inside
  `ggml_backend_sched_copy_input` (`ggml/src/ggml-backend.cpp`), the time in
  `ggml_backend_synchronize(input_backend)` versus the time in the actual
  `ggml_backend_tensor_copy`.
- `pending_calls` / `pending_sum` / `pending_max` / `wait_first_us` /
  `wait_rest_us`: inside `ggml_hexagon_session::flush_pending`, the number of
  in-flight DSP batches when the drain starts and the split between waiting for
  the first response and the rest.

Run: Canoe `10AG9L1QAA003LR`, MiniCPM Q3 pack, `-moe-slot-bank 3200`,
`--device HTP0 -ngl all -c 512 -ub 1 -b 8 -n 64 --temp 0 --seed 42`,
`GGML_HEXAGON_MBUF=8G`, profile on, 65 decode steps averaged. This run was on a
busier device than the profile's quiet run (`read_us` 110.9 ms against 71.6 ms,
step 186.4 ms against 163.0 ms), so all rows below are that run's own numbers;
the drain is the one quantity that reproduced the profile exactly (43.58 ms
against 43.94 ms), which is why it is the quantity this note is about.

## Wait versus copy

Per decode step, averaged over 65 steps:

| quantity | value |
|---|---|
| copy phase total, 40 copies | 38.79 ms |
| wait in `ggml_backend_synchronize(input_backend)` | 38.71 ms |
| actual `ggml_backend_tensor_copy` | 0.009 ms (9 us total, 0.22 us per layer) |

The wait is 99.98% of the copy phase. The copied tensor is the routing id tensor:
8 ids of 4 bytes. Option "keep the routing on the device and bring back only the
ids" has nothing to win, because only the ids are copied already.

## Queue depth: the narrow-synchronize option is a no-op

The drain calls `flush_sync(all = true)`. A narrower synchronize would wait only
for the split that produces the ids instead of the whole queue. That only helps
if the queue holds other work:

| quantity | value |
|---|---|
| drains with a non-empty queue per step | 40.76 |
| sum of batches pending at those drains | 40.76 |
| batches pending at each drain | exactly 1 |
| time to the first (and only) response | 43.30 ms |
| time after the first response | 0.001 ms |

The queue always holds exactly one batch at the drain, so "wait for the producing
split" and "wait for the whole queue" are the same instruction. That is why the
task's option 2 is closed: there is no ordering to exploit, and no unrelated
work to skip. `wait_first_us` also shows the whole wait is the first response;
there is no second batch being drained afterwards.

## What the 38.7 ms is

It is 0.97 ms per layer of DSP execution time for the HTP split that sits between
two CPU routing splits: the split carries layer L's expert matmul and layer L+1's
attention and router, and the next CPU split cannot copy the ids until that split
has finished. The host graph is serial at that point: the host has nothing to do
between enqueueing that HTP split and needing its router ids, so the DSP time is
exposed in the step instead of overlapping with host work.

The other numbers from the same run, for the rest of the drain budget: `flush_us`
43.58 ms across 262.1 calls, `flush_slow_us` (calls >= 1 ms) 16.79 ms with
`flush_max_us` 5.29 ms, `set_flush_us` 0.032 ms, and the end-of-step residual
43.58 - 38.71 = 4.87 ms.

## Why the reference engine does not pay this as extra time

The reference engine has the same 40 routing round trips per token (its slot
runtime `process()` is called once per layer with a synchronize before and after
the id exchange), so the synchronize itself is not the difference. What differs
is when its reads run: the reference issues its record reads before the
synchronize that waits for the DSP, so the read runs while the DSP executes and
the 38.7 ms window is already occupied. Its 95 ms step therefore has no separate
read time on the critical path, while our step is a serial sum:
read 71.6 + drain 38.7 + CPU routing 35.7 + rest.

## What to do instead: issue the read before the sync

D1 should not become a narrower synchronize. It should become "the read is in
flight before the host blocks".

The timing arithmetic, at the profile's numbers:

| change | step | t/s |
|---|---|---|
| today | 162.5 ms | 6.15 |
| hide the read in the 38.7 ms DSP window: max(71.6, 38.7) instead of 71.6 + 38.7 | 123.8 ms | 8.1 |
| read protocol also faster, 71.6 -> 26.8 ms, fully hidden | 90.9 ms | 11.0 |
| both, read 26.8 fully hidden in the window (upper bound, ignore residual) | 52.2 ms | 19.2 |

The window is only 38.7 ms, so it cannot hold the current 71.6 ms read: the read
protocol work and the read/DSP overlap are complementary, not alternatives. The
first row and the last row are the same mechanism at different read costs.

Where the read must be posted: the drain is
`ggml_backend_synchronize(input_backend)` in
`ggml_backend_sched_copy_input` (`ggml/src/ggml-backend.cpp`), reached from the
copy phase of the CPU routing split. A read that is posted before that call runs
concurrently with the 38.7 ms of DSP work; a read posted after it only overlaps
the CPU routing window. The predicted ids for layer L+1 are available on the host
at the end of layer L's supply callback (`llama_context::sched_supply_experts`),
which is before that layer's expert matmul and the next attention split are
enqueued, so posting the prefetch there gives the worker the whole 38.7 ms window.

## What was not done

No runtime change. The narrow synchronize was measured, not implemented, because
the queue-depth counter shows it cannot save anything. The device-side mapping
alternative (compute top-k and slot ids on the DSP, as the reference engine does)
was ruled out by another worker at 300-600 lines plus device risk; the
instrumentation here also says the drain is not where a mapping change would win
first, because the DSP time it waits for is real work either way.

The profiler counters are on branch `feat/w5`, not on main. This document is the
deliverable.
