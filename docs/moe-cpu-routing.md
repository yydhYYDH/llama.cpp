# C1 closed: the CPU routing split was a read-protocol artifact

Status: closed, no runtime change. The 35.70 ms of "CPU routing splits" that this
task set out to remove does not exist on current main. It was a side effect of
the old expert-read protocol, and it disappeared with the read rewrite
(`3f09d00`, "read expert records straight into their bank slots"). Nothing below
proposes a code change.

## The number that started the task, and the number now

| step component | old read protocol | current main `3f09d00` |
|---|---|---|
| step | 143.6 - 160.3 ms | 111.8 ms |
| read | 77.1 - 85.3 ms | 47.8 ms |
| DSP wait (the drains) | 43.7 ms | 44.1 ms |
| CPU routing splits | 9.8 - 18.7 ms | 3.5 ms |
| HTP enqueue | 8.1 - 8.6 ms | 9.5 ms |
| end-of-step sync | 6.3 ms | 6.3 ms |

The 35.70 ms row in `moe-step-profile.md` is a different, older run of the same
instrumentation on the staging read protocol. On main the same line is 3.5 ms.

## Attribution: the old read protocol made the CPU splits pay

The expert read used to stage records through host memory with a buffered read
and a copy into the bank. At the 3200 slot bank that churns about 66 MB of page
cache per step. The CPU routing split is where that cost surfaced: the same
`async_cpu_us` counter that this task was asked to attack measured

| read protocol | `async_cpu_us` per step, pair 1 | pair 2 |
|---|---|---|
| old staging read | 46.3 ms | 55.3 ms |
| direct read into slots (`3f09d00`) | 11.2 ms | 0.2 ms |

Same binary, switched by environment, so the CPU split itself did not change;
what changed is that it no longer absorbs the page-cache churn of the staging
read. That is the whole of the 35.70 ms.

The old figure is also load dependent, which is why it looked like a stable cost:
on a busy device the same measurement reads 46.3 ms against 11.2 ms on an idle
one. It is not a constant of the split structure.

## What the split is, structurally

The structural description from the node counters still holds and is worth
keeping: each of the 40 CPU splits per decode step contains exactly one graph
node, `GGML_OP_CONT`, which copies the 8 int32 ids of `external_slots =
ggml_cont(selected_experts)` from the HTP result to the host tensor that the
supply callback reads. The arg-sort and the weight chain run on the HTP backend,
not in the split. There is no per-split allocation and no graph rebuild; the
residual scheduler cost around the splits is below 0.2 ms per step.

What does not hold is the interpretation of that structure as a cost worth
optimizing. At 3.5 ms per step (3%) a single-node CONT split is no longer a
lever, and the measurements that suggested a large per-split dispatch cost were
taken under the old read protocol and, in one later session, on a degraded
device where every number was low by about 4x. No fix is proposed on the basis
of either.

## The reference engine comparison, for the record

The reference engine runs 40 slot-runtime `process()` calls per token and its
per-call cost is 1.19 ms, almost entirely record install (1.18 ms), with its id
read and write syncs effectively free in its counters. Its routing is built as
one `ggml_map_custom1` node per layer (`llama-moe-slot.cpp:9048`,
`build_slot_ids_tensor`), the same one-node-per-layer shape as ours. Its CPU
threadpool is never paused (`llama-context.cpp:2822-2824` only attaches it)
while this tree pauses after each submit. None of that is a lever now: the
CPU-routing line is 3% of a step on both engines' terms.

## What remains, and why this line is closed

On current main the step is dominated by two items:

```
read        47.8 ms  43%
DSP wait    44.1 ms  40%
```

The read is latency bound (1.2-1.5 records per call, one 1.57 MB O_DIRECT pread
about 1 ms, serial across layers; more readers do not help), and the DSP wait is
real DSP execution (the queue holds exactly one batch at every drain, measured in
`moe-routing-drain.md`). Together they are 82% of the step. The only remaining
structural lever named by the profile is fewer, larger splits, which would reduce
both the split count and the number of drains; that is a separate design question
and it needs a trustworthy device to measure.

## The 4x session was a thermal cap, not the code

One session on the same binary read 488 ms/token where the same binary had read
104-114 ms twenty minutes earlier, with identical bank counters and the read
unchanged. That session is also why no measurement from it is used above. The
cause is the vendor thermal engine, not another agent and not the skin
temperature: the `cdsp` cooling device was pinned at `12/12`, capping the DSP
clock (the DSP wait went 44 -> 136 ms per step), and `cpu-cluster1` was at
`10/28`, capping one CPU cluster (the CPU split line went 3.5 -> 279 ms). The
skin sat at 32-33 C and `dumpsys thermalservice` reported `mStatus=0` for every
zone while the caps were active. See "Device health before a measurement" in
`docs/backend/snapdragon/README.md` for the check to run before any benchmark.

C1 is closed: the thing it was asked to remove is gone, and the part of it that
survives is 3% of the step.
