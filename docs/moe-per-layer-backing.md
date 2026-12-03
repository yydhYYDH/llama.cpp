# Per layer expert backings: do we need them?

Short answer: no. On this tree and this device a single shared bank of 3200 slots
(4.8 GB) allocates, maps and runs, so the per layer backing and the decode window
that were planned to make 3200 slots reachable are not needed. The premise that
started this investigation (1600 slots / 2.4 GB collapses to 1.2 t/s because the
bank leaves the HTP session address window) does not reproduce.

The capacity and hit rate measurements behind this note live in
[moe-bank-capacity](moe-bank-capacity.md). This note records only what the
investigation asked and what it found.

## What was asked

A 3200 slot decode window is 40 layers x 80 slots, about 4.8 GB, which does not
fit in the 512 MiB `GGML_HEXAGON_MBUF` default buffer. The question was whether
the binding limit is that buffer default or the HTP session address window (about
3.5 GiB), whether 40 per layer buffers of about 120 MiB can be mapped at once,
what an unmap/remap costs, and what the smallest backend change would be.

## What the device shows

1. The binding limit at 1600 and 2048 slots is the `GGML_HEXAGON_MBUF` default,
   and it is a per bank buffer limit, not a run limit. This pack has three
   geometry banks of about 0.5 MiB per slot, so 1024 slots is exactly 512 MiB per
   buffer and passes at the default; 1600 slots is 800 MiB per buffer and fails
   at context creation with `external MoE physical bank size disagrees with
   backend`. With `GGML_HEXAGON_MBUF=1G` the 1600 and 2048 slot runs allocate and
   execute; with `4G` the 3200 and 4800 slot runs allocate and execute. The
   session address window never enters: 3200 slots (4.8 GB total, 1.6 GB per
   buffer) runs at 81.0% hit rate.

2. A single bank buffer is capped by the session `max_vmem`, about 3.117 GiB at
   the default `GGML_HEXAGON_VMEM` (`GGML_HEXAGON_VMEM` unset). That is about
   6384 slots at 0.5 MiB per slot. A 6400 slot bank allocates after
   `GGML_HEXAGON_VMEM=8G`, but the 9.6 GB bank leaves no RAM for the page cache
   and decodes at 2.72 t/s, and an 8000 slot bank did not complete on this
   15.6 GB phone. So the real ceiling is RAM, at about 4800 slots, not the VA
   window.

3. The 1.2 t/s reading at 1600 slots was a cold page cache measurement, not a
   bank property. The same 1600 slot run decodes at 5.05 t/s cold and 3.06 t/s warm
   with bit identical counters (17837 hits, 9203 misses, 14475067392 bytes read),
   and those are the same counters the 1.2 t/s log has. A t/s difference at
   identical counters and identical bytes is host state. At a fixed bank state
   (1024 slots) the same effect reads 1.04 t/s right after idle and 5.2 t/s warm.
   The shared counters are the harness check: 640 -> 11990 / 15050 / 23671603200,
   1024 -> 14922 / 12118 / 19059965952, 1600 -> 17837 / 9203 / 14475067392,
   3200 -> 21902 / 5138 / 8081375232.

4. An interleaved A/B over 8 passes (order rotated, `GGML_HEXAGON_MBUF=8G`) gives
   1024: 4.74 t/s, 2400: 4.66 t/s, 3200: 5.29 t/s, with 95% CIs of +/- 1.36,
   +/- 0.31 and +/- 0.22. Paired over the passes, 3200 - 2400 is +0.63 t/s with a
   95% CI of +/- 0.16, and 3200 - 1024 is +0.56 t/s with a CI of +/- 1.31 that
   contains zero (the first 1024 run is a cold outlier; dropping it, 1024 is
   5.27 t/s). 3200 slots is the most stable and the fastest, and it reads 8.08 GB
   against 19.06 GB at 1024.

## Why no backend change is needed

The per layer backing plan assumed that only about 27 layers of 120 MiB fit in
the VA window, so the runtime would have to unmap the inactive layers and remap
the active one each step. The measurements do not support the premise: expert
weights are extended mapped on v81 (they do not count against the skel `max_vmem`
accounting), the total 4.8 GB maps without failure, and the shared bank reaches
81.0% hit rate, above the official engine's 78.3%. There is nothing left for a
per layer window to buy. No backend change was made for this conclusion; the
probe branch that would have exposed an explicit unmap proc was not carried
forward.

## Remaining gap and what it is not

The same 3200 slot run decodes at about 5.3 t/s while the official engine was
previously reported at 13.6 t/s without speculation. That comparison is being
re-measured with both engines in the same page cache state before anyone treats
the factor as real. It is not hit rate (81.0% against 78.3%), not capacity, and
not a VA window; the per step pipeline, owned by the step profile, is where the
difference would be. Every t/s number in this note is only comparable at
the same page cache state: this pack is 15.7 GB on a 15.6 GB phone, so a cold run
of any configuration can read 1.0-1.4 t/s at unchanged counters.

Recommendation for capacity: close the per layer backing work (U6/W5) with no
code. Do not plan capacity work around an address window.

## Update: the per layer arena is a speed lever, not a capacity lever

A later measurement changes which part of this conclusion matters. At matched
page cache state and N=64, the official engine's per layer decode arena (80 slots
per layer, 40 arenas) runs at 10.5 t/s at our batch shape against our 5.05 t/s
shared 3200 slot bank, while the two engines' shared bank paths are equal (4.65
against 5.05). So the arena buys about 2.08x in step time at the same hit rate
level, and prefetch adds about 1.39x on top (see
[moe-official-comparison](moe-official-comparison.md)).

That does not make per layer backing necessary for capacity: 3200 shared slots
still reach 81.0% without one. It makes the per layer arena the leading candidate
for the remaining throughput gap, for a different reason: writing a layer arena
that the DSP is not currently reading may avoid the per layer `flush_sync` that
the shared bank needs. That mechanism is a hypothesis until the step profile
confirms it; if it does, the next work item is the arena, not a bigger bank.
