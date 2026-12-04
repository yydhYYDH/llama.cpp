# Bench protocol, taken from the reference engine's own skill

The reference project keeps its benchmark method in `skills/bench/SKILL.md` and
its scripts in `bench/`. This file records the parts that decide whether a
number means anything, because measurements taken without them are not
comparable to the reference's published figures.

Source: `/home/yydh/moe-exp` at `origin/main`, `skills/bench/SKILL.md`.

## 1. The fixed command line

The reference fixes these and never varies them in a comparison:

```
--seed 42 --temp 0 --single-turn --reasoning off
--device HTP0 -ngl 99
-c 2048 -b 512 -ub 128 -fa auto
-fit off --no-warmup
GGML_HEXAGON_DEVICES=1  ARCH=81  HOSTBUF=1  OPPOLL=1
```

Its variable knobs, with the defaults that produce the published numbers:

| knob | environment name | default |
|---|---|---|
| generated tokens | `N` | 64 |
| slot bank | `BANK` | 256 |
| decode window per layer | `WINDOW` | 80 |
| prefetch depth per layer | `DEPTH` | 8 |
| read width per layer | `READ` | 8 |
| read threads | `IO_THREADS` | 4 |
| speculative decoding | `SPEC` / `SPECN` | 1 / 3 |

Measured per-layer width is `WINDOW + DEPTH`, not `WINDOW`: the defaults give 88
slots per layer, so asking for 80 means `WINDOW=72`.

## 2. What to read off the run

The `Generation:` and `Prompt:` tokens per second on the native eval line. Not
wall clock latency around the process.

## 3. The confound that decides comparability: `cpu_cap_mhz`

The phone caps CPU frequency in steps, and a benchmark heats it into the next
step by itself. The reference recorded the decay while idle:

| time | battery | cpu0 zone | small core cap | large core cap | tok/s (n=64, W=80, D=8) |
|---|---|---|---|---|---|
| 19:23 | 35.4 C | 37.8 C | 2361 | 2438 | 19.6-19.9 |
| 19:34 | 31.8 C | 33.6 C | 3628 (full) | 3648 | 20.2-20.6 |

Full speed is 3628 MHz on the small cluster and 4608 MHz on the large cluster.
Three consecutive 9 second runs are enough to push the cap from 3628 to 2668, so
either leave 15 to 20 seconds of cooling between runs, or only compare runs whose
cap is identical.

Rules:
- Record `scaling_max_freq` of cpu0 and cpu6 for every run, next to the result.
- A comparison is only valid between runs at the same cap.
- Killing background applications does not help. The cap is thermal, and the
  system restarts those applications anyway.

Read it on the device:

```
adb shell 'cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq;
           cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq'
```

## 4. Fixing the cache state

The reference drops the expert shard pages before a measured block. This tree's
pack is 15.7 GB on a phone with 15 GB of RAM, so the cache state dominates the
answer: the same configuration measured 1.04 tok/s right after the phone sat idle
and 5.2 tok/s warm, with identical bank counters.

## 5. The hard memory gate

The reference refuses more than 96 slots per layer (`WINDOW + DEPTH > 96`)
without an explicit override, and says plainly that this was learned the hard
way: at higher per-layer widths the dmabuf margin runs out and anonymous pages
start refaulting, which costs more than the wider window gains.

## 6. What this means for the numbers in this repository

Every throughput figure recorded before this protocol was adopted was measured
with `-c 512 -ub 1 -b 8`, without `--single-turn`, `--reasoning off`, `-fa auto`,
`-fit off`, without the `GGML_HEXAGON_*` environment, and without recording the
thermal cap. Those numbers are internally consistent, because the comparisons
were made within one session at one cap, but they are not comparable to the
reference's published figures and should not be quoted against them.

The relative conclusions drawn from them still stand where they were measured as
paired comparisons in one session. The absolute figures need re-taking under this
protocol.
