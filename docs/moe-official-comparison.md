# Our engine against the official engine at matched page cache state

The question is how far our external MoE decode actually is from the official
engine. Earlier answers compared two t/s numbers that were each taken in an
unknown page cache state, and on this pack that state moves a single
configuration by up to 5x. This note measures both engines with the page cache
state controlled, decomposes the gap into window, prefetch and speculation, and
records the mixed variables that remain.

## Why a controlled comparison was needed

At a fixed bank state the same 1024 slot run reads 1.04 t/s right after the phone
sat idle and 5.2 t/s warm, with bit identical counters (14922 / 12118 /
19059965952). So a t/s number without its cache state cannot support a statement
about engine speed. The previous "we are 2.1x behind" came from a 6.5 t/s number
against a 13.6 t/s number whose cache states were not recorded.

## Setup

Device Canoe (vivo, SM8850, Hexagon v81), MiniCPM Q3 external pack, 40 layers,
top 8. Prompt `Explain how rain forms in clear simple English.`, `-n 64`,
`--temp 0 --seed 42`, `--no-warmup`, `-lv 4`. Both engines read the same model
and the same tiled expert pack.

Our command:

```
llama-cli -m <model> --moe-experts <pack> --moe-slot-bank 3200 --device HTP0
  -ngl all -c 512 -ub 1 -b 8 -n 64 --temp 0 --seed 42 --no-warmup
  -p "Explain how rain forms in clear simple English."
```

with `GGML_HEXAGON_MBUF=8G`.

The official engine is the release build from `3d023e27c` in
`/data/local/tmp/u3ref/release-v81-main-3d023e27c`, driven by
`/data/local/tmp/u3ref/ref2.sh` with:

```
SPEC=0 WINDOW=80 PREFETCH=0 REFRESH=0 N=64
```

which is no speculation, no prefetch, 80 cache slots per layer. Its own defaults
are `-c 2048 -b 512 -ub 128`, so it differs from us in batch and context shape;
the ablation below removes that confound. Our runs carry `-ub 1` because above it
the external MoE ubatch clamp changes the batch shape.

Protocol per pair: drop the expert shard page cache (`/data/local/tmp/dropcache`
on the pack directory), run one identical warm decode (ours, 3200 slots, 16
tokens, output discarded), then run ours and the official engine back to back,
alternating the order each pair (ABBA). `Cached` and `MemAvailable` are sampled
after every run. Ours reports hits 21902, misses 5138, bytes_read 8081375232 in
every run, which is the harness check.

Two operational traps: `ref2.sh` must be invoked as `sh ref2.sh` (a direct exec
returns 126), and `PREFETCH=0` on the official engine requires `REFRESH=0`, or
context creation fails with "PREFETCH_REFRESH requires Ready window, split=0,
horizon>1, prefetch/read>0".

## Result: 6 pair ABBA, both engines in the same page cache state

| pair | order | ours 3200 t/s | official window t/s | Cached before | Cached after ours | Cached after official |
|---|---|---|---|---|---|---|
| 1 | ours, official | 4.77 | 8.91 | 4996 MiB | 5017 MiB | 4004 MiB |
| 2 | official, ours | 5.08 | 8.85 | 5039 MiB | 5091 MiB | 4245 MiB |
| 3 | ours, official | 5.03 | 8.77 | 5039 MiB | 5033 MiB | 4065 MiB |
| 4 | official, ours | 5.12 | 8.92 | 5024 MiB | 5014 MiB | 4133 MiB |
| 5 | ours, official | 5.11 | 9.44 | 5020 MiB | 5029 MiB | 4054 MiB |
| 6 | official, ours | 5.16 | 9.17 | 4981 MiB | 5054 MiB | 4197 MiB |

| engine | mean t/s | 95% CI |
|---|---|---|
| ours, 3200 shared slots, no prefetch | 5.045 | +/- 0.149 |
| official, window 80 per layer, no prefetch | 9.010 | +/- 0.262 |

Paired difference (official - ours): +3.965 t/s with a 95% CI of +/- 0.249.
Per pair ratio: 1.87, 1.74, 1.74, 1.74, 1.85, 1.78, mean 1.79. The gap is not
noise and it is stable.

Note on what the cache control means for each engine: the official engine reads
the pack with O_DIRECT (`[moe-ssd] O_DIRECT: on`), so its misses never are served
by the page cache, while ours reads through it. The controlled cache state
therefore favours us, not the official engine, and the 1.79x gap is measured
despite that advantage.

## Decomposition

All rows N=64, warm state, same protocol. "Official shared" is the official
engine with `WINDOW=0`, which turns its decode cache off and runs its ordinary
shared bank (it refuses a bank larger than 32 slots per layer in that mode:
`--moe-slot-bank 3200 WINDOW=0` fails at load with "MoE shared slot bank exceeds
the bank=32-per-layer RAM budget"). "Matched" means `-ub 1 -b 8 -c 512`, our batch
and context shape.

| engine and mode | t/s | step ratio |
|---|---|---|
| ours, shared bank 3200, no window, no prefetch | 5.05 | - |
| official, shared bank (window off), no prefetch | 4.65 | 0.92x vs ours |
| official, window 80 per layer, official `-ub 128 -c 2048` | 9.01 | 1.79x vs ours |
| official, window 80 per layer, matched `-ub 1 -b 8 -c 512` | 10.81, 10.47 | 2.08x vs ours |
| official, window + prefetch, matched `-ub 1` | 14.60 | 1.39x over window |
| official, window + prefetch, `-ub 128` | 12.59, 12.67 | 1.40x over window |
| official, window + prefetch + speculation | 13.6 (old row, not re-measured here) | - |

The two shared bank implementations are equal: official 4.65 against ours 5.05 is
1.08x. The whole gap appears when the official engine turns its per layer decode
window on, and it is not a batch shape artifact: at our own `-ub 1 -b 8 -c 512`
the official window is 10.5 t/s, faster than its 9.0 at its own `-ub 128`.
Prefetch then adds about 1.40x on top of the window.

So the ladder is: base engine parity, then the per layer window (~2.1x over the
shared bank), then prefetch (~1.4x), then speculation (small on top).

The base engines are equal: our shared 3200 slot bank at 5.05 t/s against the
official engine's own shared bank path (window off, 256 slots) at 4.65 t/s, a
ratio of 1.09. The entire remaining gap is the per layer decode arena at 2.08x,
with prefetch a 1.39x add-on on top.

That parity is measured at different capacities: the official shared path is
limited to 256 slots (1280 total) by its own RAM budget, so it is "same level of
engine cost", not an equal-capacity comparison. A 3200 slot shared bank cannot be
run on the official engine at all.

This also explains why the two implementations diverge. The window is the only
way the official engine reaches 3200 slots, because its shared path refuses banks
above 32 slots per layer; our tree is the one that can run a 3200 slot shared
bank without any window. The official route is not more advanced for having an
arena; it needed one to open a big bank.

## What the comparison mixes, and what it does not

The official window leg is not only "a partition of slots". It is a per layer
decode arena: 40 independent 80 slot arenas, 4800 MiB total, with the active
layer's arena written while the previous layer computes. It also uses its own
`-c 2048 -b 512 -ub 128` in the 6 pair table; the matched-batch ablation shows
that is not where the difference comes from, but the two engines still differ in
context size and in the window implementation itself. The 2.1x should therefore
be read as "the official per layer window implementation costs much less per
step than our shared bank", not as a clean window-on/window-off ablation of one
variable.

The official engine's window-off path also cannot reach 3200 shared slots on this
build because of its own RAM budget check, so an equal-capacity comparison of two
shared banks is impossible on the official side. Our tree is the one that can run
a 3200 slot shared bank at all.

## A smoke run is not a baseline

An N=4 smoke run of the same official configuration read 6.44 t/s. At N=64 the
same configuration reads 9.01. The short run does not reach a steady warm state
and has too few tokens for its own timer, so it must not be used as any leg of a
performance attribution. Every number above is N=64.

## ABBA against window + prefetch

The same protocol, with the official engine at `SPEC=0 WINDOW=80 PREFETCH=1
REFRESH=1 N=64` (its script defaults `-ub 128 -c 2048`), 6 pairs:

| pair | order | ours 3200 t/s | official window+prefetch t/s | Cached before | Cached after ours | Cached after official |
|---|---|---|---|---|---|---|
| 1 | ours, official | 6.78 | 13.02 | 4653 MiB | 4865 MiB | 3587 MiB |
| 2 | official, ours | 5.74 | 12.80 | 4945 MiB | 4922 MiB | 3616 MiB |
| 3 | ours, official | 6.16 | 13.38 | 4899 MiB | 4984 MiB | 3578 MiB |
| 4 | official, ours | 5.27 | 12.97 | 4961 MiB | 4998 MiB | 3709 MiB |
| 5 | ours, official | 5.46 | 13.13 | 4958 MiB | 4997 MiB | 3589 MiB |
| 6 | official, ours | 5.28 | 12.63 | 4997 MiB | 5073 MiB | 3625 MiB |

| engine | mean t/s | 95% CI |
|---|---|---|
| ours, shared 3200 | 5.78 | +/- 0.62 |
| official, window + prefetch | 12.99 | +/- 0.27 |

Paired difference: +7.21 t/s with a 95% CI of +/- 0.56. Per-pair ratio: 1.92,
2.23, 2.17, 2.46, 2.40, 2.39; geometric mean 2.26 with a 95% CI of [2.05, 2.49].
The earlier "2.5x" figure is at the top edge of that interval; the point estimate
is 2.26x.

A two-pair secondary block with the official engine at our batch shape
(`-ub 1 -b 8 -c 512`, same window+prefetch) reads 13.47 and 13.48 t/s against
ours 5.16 and 3.81; two pairs are too few for a CI, but they show the prefetch
gain is not a batch shape artifact either.

## Consequence

The remaining gap is not hit rate (our 3200 slot bank is at 81.0%, the official
window at 78.3%) and it is not the base engine (the two shared bank paths are
1.08x apart). It sits in the per layer window execution, which writes an arena
that the DSP is not currently reading, and in prefetch. The step profile owns the
proof; this note only fixes the size of the two blocks at about 2.1x and 1.4x.
