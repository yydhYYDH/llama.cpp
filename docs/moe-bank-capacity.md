# External MoE bank: capacity and the per layer partition

Two questions measured on the device: is a bigger shared bank still worth it, and
does giving each layer its own window of slots raise the hit rate at the same
total capacity.

Answer: the partition is not the lever, capacity is. A 3200 slot shared bank
reaches 81.0% hit rate at 4.8 GB, above the official engine's 78.3%, with no per
layer backing and no decode window. Partitioning a bank of the same total size
adds 3.2 points at 16 slots per layer, 1.7 at 25, 1.1 at 40 and costs 1.1 at 80.

## Method

Device Canoe (vivo, SM8850, Hexagon v81), MiniCPM Q3 external pack, 40 layers,
top 8, default `lru` policy, 27040 expert demands per run.

```
llama-cli -m <model> --moe-experts <pack> --moe-slot-bank <N> --device HTP0
  -ngl 99 -c 512 -ub 1 --no-warmup -st --simple-io
  -p "Explain how rain forms in clear simple English."
  -n 64 --temp 0 --seed 42 -lv 4
```

`-ub 1` is mandatory: above it the ubatch clamp changes the batch shape and the
outputs diverge. `-b 1` is absent on purpose: on this tree it aborts (exit 134) in
`common_batch::get_sub_batch` during `load_model`, and the same abort reproduces
on a build without the change below, so it is a tool defect and not the bank.
With `-ub 1` the graph is one row either way, and every run below produced the
same generated text, so the batch path is identical across configs.

The per layer mode is `LLAMA_MOE_BANK_PARTITION=1`: layer L owns slots
`[L * floor(N / 40), (L + 1) * floor(N / 40))` and an install evicts only inside
that window, with the same LRU order as the shared bank. Slots the floor division
leaves over stay idle (24 of 1024, 0 of 640 and 1600). It exists to produce these
numbers and stays on branch `feat/w2a`, not on main.

`hits`, `misses` and `bytes_read` are bank counters read from the line logged when
the context is freed, so they carry no run to run noise; repeats were bit
identical. `Generation` t/s is one sequential run each and is not a performance
claim.

t/s is only comparable at the same page cache state. The pack is 15.7 GB on a
15.6 GB phone, so whether its pages are resident dominates every other variable.
At a fixed bank state (1024 slots, counters 14922 / 12118 / 19059965952 in every
run), the first run after the phone sat idle reads 1.04 t/s and a warm run reads
5.2 t/s. A cold run of any config below can read 1.0-1.4 t/s while its counters
and its read bytes stay exactly the same, so a single t/s number says nothing
about a bank unless the cache state is named.

## Result

| slots | slots per layer | mode | hits | misses | hit rate | bytes read | read per token | Generation t/s |
|---|---|---|---|---|---|---|---|---|
| 640 | 16 | shared | 11990 | 15050 | 44.34% | 23.67 GB | 369.9 MB | 7.1 |
| 640 | 16 | per layer | 12859 | 14181 | 47.56% | 22.30 GB | 348.5 MB | 5.3, 6.7 |
| 1024 | 25 | shared | 14922 | 12118 | 55.18% | 19.06 GB | 297.8 MB | 5.3, 5.2 |
| 1024 | 25 | per layer | 15366 | 11674 | 56.83% | 18.36 GB | 286.9 MB | 7.9, 5.2 |
| 1600 | 40 | shared | 17837 | 9203 | 65.97% | 14.48 GB | 226.2 MB | 5.1 |
| 1600 | 40 | per layer | 18138 | 8902 | 67.08% | 14.00 GB | 218.8 MB | 5.8 |
| 3200 | 80 | shared | 21902 | 5138 | 81.00% | 8.08 GB | 126.3 MB | 6.7, 6.5 |
| 3200 | 80 | per layer | 21609 | 5431 | 79.91% | 8.54 GB | 133.5 MB | 6.3, 6.6 |

All runs produced byte identical text, so the partition is a cache layout change
only. The shared counters reproduce the recorded sweep exactly (see below), so
the two data sets are comparable.

## The partition gain decays with capacity

Gain of the partition over the shared bank at the same total size:

| total slots | per layer | hit rate gain | bytes change |
|---|---|---|---|
| 640 | 16 | +3.22 points | -5.8% |
| 1024 | 25 | +1.65 points | -3.7% |
| 1600 | 40 | +1.11 points | -3.3% |
| 3200 | 80 | -1.09 points | +5.7% |

A shared slot can hold the record of any layer, so global LRU gives a layer
temporal leeway across its neighbours: a pair that leaves one layer's hot set can
still survive on the strength of being recent somewhere else. A partition spends
that leeway: each layer is capped at 1/40 of the capacity, so a layer's working
set has to fit inside the cap on its own. When the cap is tight the protection
wins, because a layer's hot pairs are no longer evicted by the churn of 39 other
layers; when every layer's working set fits inside the cap, the cap only costs,
and the shared bank wins.

The practical reading: a decode window built on the partition would start at
about 57% at 1024 slots, still far from 78%, so the partition does not justify
the window.

## The 1600 slot collapse does not reproduce

The previous sweep recorded 1600 slots as 66.0% with 14.5 GB read but 1.2 t/s,
and explained the drop as the 2.4 GB bank leaving the HTP session address window.
That was read as a hard capacity ceiling and as the reason a per layer backing is
needed before capacity can go up.

It did not reproduce in this session or on this build. Same command, same pack:

| slots | bank | hits / demands | hit rate | bytes read | Generation t/s |
|---|---|---|---|---|---|
| 1600 | 2400 MiB | 17837 / 27040 | 65.97% | 14.48 GB | 5.1 |
| 3200 | 4800 MiB | 21902 / 27040 | 81.00% | 8.08 GB | 6.7, 6.5 |

The 4.8 GB allocation succeeds and serves records at 81.0% hit rate, and the
single run t/s does not collapse: 5.1 at 1600 and 6.7 at 3200 against 5.2 to 5.3
at 1024. The t/s column is one sequential run each and cannot prove a speedup,
but it is enough to say that the earlier collapse is not a property of the bank
size on this build. The address window limit is therefore not established, and
capacity work must not be planned around it.

The 1.2 t/s reading is a cache and load artifact, not bank state. The 1600 slot
run was repeated with the expert shards pushed out of the page cache first
(`dropcache` on the pack directory) and then again warm. The counters and the
bytes are bit identical in the two runs and equal the counters of the old 1.2 t/s
log, so the bank state of that log is known exactly:

| 1600 slots, shared | hits / demands | hit rate | bytes read | Generation t/s |
|---|---|---|---|---|
| cold page cache | 17837 / 27040 | 65.97% | 14.48 GB | 5.05 |
| warm page cache | 17837 / 27040 | 65.97% | 14.48 GB | 3.06 |

A five fold t/s difference at identical counters and identical bytes cannot come
from the bank. The warm row here happened to be slower than the cold one, which
is the same point from the other side: t/s is host state (page cache, device
load), not bank state.

An interleaved A/B makes the same comparison load balanced. Eight passes, the run
order rotated each pass, one run per capacity per pass, same command and
`GGML_HEXAGON_MBUF=8G` for every run:

| pass | order | 1024 | 2400 | 3200 |
|---|---|---|---|---|
| 1 | 1024, 2400, 3200 | 1.04 | 4.29 | 5.03 |
| 2 | 3200, 2400, 1024 | 4.35 | 4.46 | 5.22 |
| 3 | 1024, 2400, 3200 | 5.89 | 4.56 | 5.08 |
| 4 | 3200, 2400, 1024 | 4.85 | 4.75 | 5.23 |
| 5 | 1024, 2400, 3200 | 5.99 | 4.52 | 5.20 |
| 6 | 3200, 2400, 1024 | 4.89 | 4.63 | 5.25 |
| 7 | 1024, 2400, 3200 | 6.06 | 4.56 | 5.50 |
| 8 | 3200, 2400, 1024 | 4.83 | 5.52 | 5.83 |
| mean | | 4.74 | 4.66 | 5.29 |
| 95% CI | | +/- 1.36 | +/- 0.31 | +/- 0.22 |

3200 slots is the most stable column and the fastest: paired over the eight
passes, 3200 - 2400 is +0.63 t/s with a 95% CI of +/- 0.16, which excludes zero.
Against 1024 the paired difference is +0.56 t/s with a CI of +/- 1.31, which
contains zero because pass 1 contributes a cold 1024 outlier; drop that pass and
1024 averages 5.27 t/s, equal to 3200 within noise. Either way 3200 slots never
collapses, and it reads 8.08 GB against 19.06 GB at 1024, so at equal t/s it is
the better bank. The old 1.2 t/s row is one cold cache measurement, not a
capacity ceiling.

Consequence: 3200 shared slots already reach 81.0%, above the official engine's
78.3%, so hit rate parity is reached without per layer backings and without a
per layer window.

## Allocating past 3200 slots

The 512 MiB `GGML_HEXAGON_MBUF` default is a limit on one bank buffer, not on the
run. This pack has three geometry banks of about 0.5 MiB per slot each, so 1024
slots is exactly 512 MiB per bank and works at the default, while 1600 slots
(800 MiB per bank) fails at context creation with `external MoE physical bank
size disagrees with backend`. Raising `GGML_HEXAGON_MBUF` alone moves that gate:
1G passes the size gate at 1600 and 2048 slots (2048 ran end to end, 1600 ran end
to end at 4G), and 4G passes it at 3200 and 4800. Each of those runs then maps
and executes, so the mbuf default, not the session VA window, is what stops 1600
and 2048 slots from being created.

A second gate is the session's `max_vmem`, about 3.117 GiB with the default
`GGML_HEXAGON_VMEM`. That caps one bank buffer at about 6384 slots (0.5 MiB per
slot), so a 6400 slot bank (3200 MiB per buffer) fails at the default and
allocates after `GGML_HEXAGON_VMEM=8G`. The third gate is system RAM:

| slots | bank | environment | hits / demands | bytes read | Generation t/s |
|---|---|---|---|---|---|
| 3200 | 4800 MiB | MBUF 8G | 21902 / 27040 | 8.08 GB | 5.29 (A/B mean) |
| 4000 | 6000 MiB | MBUF 8G | 22434 / 27040 | 7.24 GB | 6.01 |
| 4800 | 7200 MiB | MBUF 8G | 22462 / 27040 | 7.20 GB | 5.83 |
| 6400 | 9600 MiB | MBUF 8G, VMEM 8G | 22462 / 27040 | 7.20 GB | 2.72 |
| 8000 | 12 GiB | MBUF 8G, VMEM 8G | did not complete | - | - |

The t/s column here is one run each, measured right after the interleaved A/B
block, so it is a warm cache reading and is not a performance claim. At 4800
slots every demand of the 84 evaluated tokens fits: 0 evictions, 22462 hits and
4578 misses. The 6400 slot run completes but decodes at 2.72 t/s
because the 9.6 GB bank leaves no RAM for the page cache, and an 8000 slot run
produced no output on this 15.6 GB phone. So 4800 slots is the largest bank this
machine can still run, and 3200 is the largest one that stays fast; slot count is
no longer the limit for hit rate either way.

## Memory: where the capacity ceiling is

First measured with the default mbuf, corrected below. The bank is allocated on
HTP0 and its pages come out of the same RAM pool as everything else. Both figures
are from the memory breakdown line of the runs and are the default mbuf
occupancies:

| slots | bank | HTP0 breakdown (MiB) | HTP0 used | share of arena |
|---|---|---|---|---|
| 1600 | 2400 MiB | `8192 = 8192 + (3886 = 1411 + 2472 + 2)` | 3886 / 8192 | 47.4% |
| 3200 | 4800 MiB | `8192 = 8192 + (6286 = 1411 + 4872 + 2)` | 6286 / 8192 | 76.7% |

The context figure is the bank plus 72 MiB of other context, so 2472 = 2400 + 72
and 4872 = 4800 + 72. The model figure is the non expert weights on HTP0.

Host side at 3200 slots: `llama-cli` peak RSS 505 MiB, the 15 GB pack stays on
flash and is read through the page cache, the 1.66 GB model file is mapped.
System RAM is 15.60 GB in total: `MemAvailable` was 11.55 GiB before the run,
5.00 GiB at the lowest sample during it, and 8.50 GiB after exit, so the run costs
about 6.5 GB of the phone's RAM in total.

The first reading of these two rows said "3200 slots is the ceiling of this
machine, because a 4800 slot bank necessarily overflows the 8192 MiB arena". That
was wrong, and the reason is the mbuf default: the 512 MiB `GGML_HEXAGON_MBUF`
default caps one bank buffer at 1024 slots, so none of these runs was allowed to
try a bigger bank. Raising the default makes the arena figure a reporting number,
not a wall: with `GGML_HEXAGON_MBUF=4G` a 4800 slot bank (7200 MiB, 7.2 GB) runs
at 5.83 t/s with zero evictions (see "Allocating past 3200 slots"). The ceiling
is therefore configurable, not a hardware wall, and what remains at 4800 slots is
system RAM: a 6400 slot bank needs `GGML_HEXAGON_VMEM=8G` and decodes at 2.72 t/s
because it pushes the page cache out, and an 8000 slot bank produced no output on
this 15.6 GB phone. Capacity therefore cannot close the remaining throughput gap;
the pipeline work has to.

## Harness baselines

The shared bank counters below were reproduced exactly on this build, and are the
values to check a future harness against:

| slots | hits | misses | bytes_read |
|---|---|---|---|
| 640 | 11990 | 15050 | 23671603200 |
| 1024 | 14922 | 12118 | 19059965952 |
| 1600 | 17837 | 9203 | 14475067392 |

## Open item

Hit rate is no longer the gap: 81.0% at 3200 slots matches the official engine's
78.3%, but the same run decodes at about 6.5 t/s against the official engine's
13.6 t/s without speculation. The remaining 2x is not in the hit rate. A per step
timing breakdown of one 3200 slot run (read, upload, number of `flush_sync` calls,
graph compute) is under measurement; the hypothesis is that the upload path
synchronizes the DSP once per layer, which would drain the pipeline 40 times per
token. If that is confirmed, the next change is to remove that synchronization,
not to add capacity.
