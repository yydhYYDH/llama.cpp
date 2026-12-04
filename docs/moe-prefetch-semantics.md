# How the reference engine's prefetch actually works

Source: `/home/yydh/moe-exp` at `origin/main`, `src/llama-moe-slot.cpp` (14204 lines).
Line numbers below are from that file. Written for the W2P/prefetch round so the next
attempt is not another guess.

## Why this matters, in one measured paragraph

The reference gains 1.40x with prefetch when its per-layer window is on, and 1.38x
with `WINDOW=0` (shared bank), at the same cap and the same protocol, -ub 1, no spec
on either side. So the window is not what makes prefetch pay. Its shared-bank mode
uses the same 16 tail slots our failed attempt used (`depth=8`, `2*depth=16`), so the
difference is not size either. It is the plumbing described below, and the two things
that matter are: the demand allocator is forbidden from touching the tail, and the
demand path consumes a completed prefetch by publishing the tail slot into the
residency map, so there is no second read and no data copy.

## 1. Where the bytes go: a tail the demand path may not allocate

```c
// slot.cpp:1407-1408
int32_t slot_floor() const { return n_slots - 2 * depth; }
int32_t bank_base(int k) const { return slot_floor() + depth * (k & 1); }
```

- tail = `[slot_floor, n_slots)`, two banks of `depth` slots each, `16` slots total at
  `depth=8` and 3200 bank slots. The bank is chosen by **layer parity**
  (`bank_base(layer & 1)`), so the job for layer L+1 and the results of layer L never
  share a bank.
- the demand allocator is capped below the tail:

```c
// slot.cpp:13496-13499
int32_t alloc_hi = pimpl->n_slots;
...
} else if (lookahead_step && !pimpl->lookahead.window_mode) {
    alloc_hi = pimpl->lookahead.slot_floor();
}
```

This is the rule we broke: in our attempt the demand path could allocate and evict the
prefetch slots, and with 40 layers of churn the prefetched record was gone before its
layer ran. Here demand installs only below `slot_floor`, so a prefetched record
survives until its layer arrives.

## 2. How a prefetch job is armed and read

`arm(layer_next, pred, epoch, rows)` (slot.cpp:2002):

- one **task per expert**, pushed into a FIFO served by persistent
  `io_threads` readers (default 8, `LLAMA_MOE_IO_THREADS`), not one thread per job;
- reads at most `read_n` experts per arm (`LLAMA_MOE_PREFETCH_READ`, default = depth);
  duplicated and out-of-range ids are dropped;
- in ping-pong mode at most **one job in flight** (`cap = 1`), because the tail is a
  fixed `[base, base+depth)` region and two layers of the same parity would collide.
  In window mode the cap is `queue_cap` and several layers may be in flight;
- the tail bank is fixed at arm time (`bank_base(layer_next & 1)`), and `to_window` is
  frozen per task, so a mode flip between arm and read cannot write to the wrong place.

The worker reads **without holding the lock** (slot.cpp:10461-10524 for the window
case, slot.cpp:3281 for the ping-pong case: `read_expert_directv(layer, expert, slot)`
then return `published`). This is the other rule we broke: our worker held the bank
mutex for the whole read, so the main thread could only wait for it.

## 3. What `take()` accepts, and what it returns

`take(layer, out)` (slot.cpp:1715-1762), ping-pong branch (slot.cpp:1737-1760):

```c
// accept only if nothing is in flight and the finished job is exactly this layer
if (!jobs.empty()) { return; }                 // still reading: do not wait
if (arm_layer != layer || arm_n <= 0) { arm_layer = -1; arm_n = 0; return; }

const int32_t base = bank_base(arm_bank);
for (int k = 0; k < arm_n; ++k) out.push_back({ arm_expert[k], base + k });
arm_layer = -1; arm_n = 0;
```

- `arm_layer`, `arm_bank`, `arm_n`, `arm_expert` are written when the **whole job**
  completes (slot.cpp:2146-2152), not per expert.
- **It never waits.** If a job is in flight, or the completed job belongs to another
  layer, `take` returns nothing and the demand path reads those records itself. The
  comment is explicit about why: waiting for the whole batch cost 54.6 ms/token at K=8
  and 259 ms/token at K=16, which is longer than the whole step. "Do not wait" is a
  hard requirement, not an optimisation. Our DSP window is about 1.1 ms per layer and a
  layer's read about 1.2 ms, so any wait eats the entire gain.
- the returned hit is `{expert, tail slot}`; the tail slot is a real slot of the bank
  tensor, so the graph can use the number directly.

## 4. How demand consumes a hit: publish into the map, then normal lookup

slot.cpp:13457-13476, non-window branch:

```c
if (lookahead_step && !window_mode && !pimpl->direct_prefetch) {
    std::vector<lookahead_expert_prefetch::hit> hits;
    pimpl->lookahead.take(layer, hits);
    for (const auto & h : hits) {
        if (h.expert < 0 || h.expert >= pimpl->n_expert) continue;
        if (!requested[h.expert] || state.expert_to_slot[h.expert] >= 0) continue;
        state.slot_to_expert[h.slot] = h.expert;
        state.expert_to_slot[h.expert] = h.slot;
        state.slot_age[h.slot] = state.touch_age();
        ++pimpl->lookahead.n_hits;
    }
}
```

Then the ordinary demand loop finds `state.expert_to_slot[expert] >= 0` and writes
that slot index into the output (slot.cpp:13640-13644). So:

- the answer to "direct slot ids or cache lookup" is **both, in this order**: `take`
  hands over the tail slot, the demand path *publishes* it into the residency map (only
  for experts in this layer's request, only if not already resident), and then the
  normal lookup returns it. There is no data copy and no second read.
- `expert_to_slot` is therefore updated by the **demand path at take time**, not by the
  worker at publish time. For the ping-pong mode the worker only writes bytes.
- only demanded experts are published; prefetched experts the layer does not use stay
  unmapped in the tail and die there when the tail is re-armed. That is why the
  discarded half costs only the read, never a map entry.

## 5. Pending slots (`kSlotPending`)

```c
// slot.cpp:858-862
kSlotFree    = -1;  // empty
kSlotPending = -2;  // claimed by the prefetch worker, contents not written yet
```

Window mode only (slot.cpp:1723-1736): the worker claims a slot and marks it
`kSlotPending`; the demand allocator and the evictor both skip it
(slot.cpp:5412, 7197, 7265, 7488, and the evictor at slot.cpp:13660-13678). A
half-written slot is never treated as a residency entry. If the demand wants that
expert before the worker publishes, it is a miss and the demand reads it itself; the
worker then publishes into a slot that the demand may already have filled, and the
map is guarded so the later publish does not overwrite a valid entry.

In ping-pong mode there is no pending marker in the shared map at all: the tail slots
are outside the demand allocator, so they cannot be confused with residency. The
finished-but-unconsumed state is only `arm_*`.

## 6. Difference table against what we built

| | reference, shared bank | our attempt (scratch/w3-prefetch-tail) |
|---|---|---|
| tail size | 2 x depth = 16 slots | 16 slots |
| who may allocate the tail | nobody in demand; `alloc_hi = slot_floor` | demand could allocate and evict it |
| tail parity | two banks by layer parity | one shared ring, any layer |
| jobs in flight | 1 (ping-pong), 8 readers | 1 job, one worker thread holding the bank mutex during the read |
| wait on demand | never; accept finished-only for this layer | never, but the mutex serialised demand behind the read |
| consumption | take -> publish tail slot into map -> normal lookup | we installed every prefetched pair at publish time, demanded or not |
| duplicates | at most one duplicate read per late record | same |
| measured | 1.38x at WINDOW=0, 1.40x with window | 50% more bytes, 2.4x slower, 32% of reads used |

The three changes with the highest expected value, in order:

1. **cap the demand allocator below the prefetch tail** so a prefetched record cannot be
   evicted before its layer runs, and give the tail two banks by layer parity;
2. **publish only demanded prefetched hits into the residency map at take time**, instead
   of installing every prefetched record when it is written;
3. **read off the bank lock**, and never let a demand call wait on the reader.

Also worth copying: per-expert tasks in a FIFO with persistent reader threads and a
job cap of 1, and `read_n <= depth` so a prediction can be read only partially.

## 7. What the 1.38x does not tell us

The reference also runs `read_n`, lookahead horizon 2, a dynamic window, ready
grouping and a prefetch refresh in the same arms; the ablation that separates them is
not in this file. The 1.38x is the whole bundle at `PREFETCH=1` against `PREFETCH=0`,
not the tail alone. Our test of the tail alone already exists: it was negative, and the
table above says which of its properties were wrong.

## 8. What the reference's own counters say about the 1.38x (shared-bank mode)

These are the reference's summary lines from the two WINDOW=0 arms of the block in
section 0, so both are the same engine, same cap, same protocol, -ub 1:

| counter | PREFETCH=0 | PREFETCH=1 |
|---|---|---|
| `lookahead-prefetch` | off | `depth=8 reserved=[240,256) workers=8 queue_cap=4`, armed 6547, read 5591, published 5591 |
| `cache-summary` hits / misses | 22108 / 5732 | 25445 / 2395 |
| `slot-manager` reused / reads / pf_reads / own_reads | 22108 / 5732 / 0 / 5732 | 25445 / 7281 / 5591 / 1690 |
| `io-summary` requested bytes | 9015656448 (8.60 GB) | 11452022784 (10.92 GB) |
| `total[final]` bytes / pread | 8598.0 MiB / 13856 ms | 10921.5 MiB / 15185 ms |
| Generation t/s | 10.2 | 14.0 |

Read this as: **the prefetch is additive bytes that are mostly hidden.** Total bytes go
up 27% and total read time goes up 10%, while the demand path's *own* reads drop from
5732 to 1690 (70% less exposed I/O), which is where the 1.38x comes from. Of the 5591
records the reader published, 3337 became hits (60%), and the leftover 40% cost only
the read, never a residency entry.

`reserved=[240,256)` also confirms the layout: with the shared bank at 256 slots and
`depth=8`, `slot_floor = 240` and the tail is the last 16 slots, exactly
`n_slots - 2*depth`.

## 9. The one hazard the reference does not remove

`read_expert_directv` (slot.cpp:11513) states its normal path as "preadv writes
directly into the slot tensor (GPU-visible)", and it runs on a worker thread with no
DSP flush. So the reference does not synchronise the reader with the DSP. What keeps it
safe is slot ownership:

- in window mode the reader writes the *target layer's* own region, which the DSP is not
  reading yet;
- in ping-pong mode the two banks are chosen by target-layer parity. The arm for target
  `layer + horizon` (horizon 2 by default) is issued at the *end* of `process(layer)`
  (slot.cpp:14014, 14027), i.e. after that layer's `take()`, and it writes the bank of
  the same parity as `layer`. The layer whose matmul reads that bank is `layer` itself,
  which is already being supplied.

That last point is a real race in the reference's design if the worker starts writing
before the DSP finishes layer `layer`'s expert matmul, and it is the same race that
corrupted our counters under load (the same configuration produced 12.1 GB in one run
and 5.1 GB in another, with the tail-0 arm bit identical). For our engine the safe
variant is to arm the job for `layer + 2` at the *start of the next* supply call, not at
the end of this one: the scheduler drains the DSP before every CPU routing split, so an
arm issued at the next call cannot overwrite a bank the DSP is still reading. The cost
is one layer of lead time, which the horizon-2 scheme has to spare.

## Correction: the reference has no shared-bank decode mode

An earlier block reported the reference prefetching 1.38x with `WINDOW=0`,
described as shared-bank mode, and that reading was used to cancel a per-layer
window build. The claim is withdrawn. The reference's own startup log from those
runs shows the arena was still built per layer:

```
decode-cache: 预读与缓存共用一个 LRU 窗口（窗口 72 slot，K=0）
decode-cache: on cache=72 + prefetch=0 slots/layer x 40 layers = 2880 slots
decode-cache: 窗口 80 slot，K=8
decode-cache: on cache=72 + prefetch=8 slots/layer x 40 layers = 2880 slots
```

`resolve_decode_window` does not read the runtime environment for the width. It
takes `model.moe_decode_window()`, which is fixed at model load and treats 0 as
auto, meaning the maximum. So `LLAMA_MOE_DECODE_WINDOW=0` still produced a
per-layer arena with 72 cache slots per layer. The two arms named WINDOW=0 were
the same two configurations as the WINDOW=72 arms, run twice, and the agreement
between them (10.17 against 10.10, 14.07 against 14.10) is noise.

Two consequences.

`BANK` is the prefill bank. Decode uses a separate per-layer arena of
`cache + prefetch` slots per layer, 2880 to 3200 in total, and `park_window`
keeps the prefill bank resident. The reference has no mode where decode runs out
of the shared bank at all. So its 79% hit rate at `BANK=256` comes from that
arena, not from 256 slots. A 256 slot shared bank here gives 0% hits because that
is 6.4 slots per layer across 40 layers; that is arithmetic, not a defect, and it
is not comparable to the reference's 256. Capacity comparisons against the
reference must be stated as slots per layer, never as one shared slot count.

The prefetch ablation also has to hold arena width constant, because enabling
prefetch widens the arena from 72 to 80 slots per layer. The clean pair is
`WINDOW=80 PREFETCH=0` against `WINDOW=72 DEPTH=8 PREFETCH=1`, both 80 slots per
layer and both 4800 MiB. Until that runs, the 1.40x cannot be attributed to
prefetch rather than to the extra eight slots.
