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

Consequence: 3200 shared slots already reach 81.0%, above the official engine's
78.3%, so hit rate parity is reached without per layer backings and without a
per layer window.

## Memory: where the capacity ceiling is

The bank is allocated on HTP0 and its pages come out of the same RAM pool as
everything else. Both figures are from the memory breakdown line of the runs:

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

**The HTP0 arena is 8192 MiB. 3200 slots uses 76.7% of it, and a 4800 slot bank
(7.2 GB) necessarily overflows it. With system RAM down to 5.0 GiB available
during the run, 3200 slots is the ceiling of this machine.** Capacity therefore
cannot close the remaining throughput gap; the pipeline work has to.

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
