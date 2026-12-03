# Lookahead prefetch into a reserved bank tail: negative result

Status: negative. The code is on branch `scratch/w3-prefetch-tail` at `d429775` and
does not go into main. The read protocol work that this was meant to complement is
in main as `3f09d00`.

## What was built, and where the read was posted

`ggml_backend_sched_copy_input` waits for the DSP with
`ggml_backend_synchronize(input_backend)` (ggml/src/ggml-backend.cpp, ~2214) before
every CPU routing split, and w5 measured that wait as 38.71 ms per step: the DSP is
executing the layer's attention and router split, and the host is idle. 0.97 ms per
layer, queue depth exactly one batch, so a narrower synchronize does not help.

The reader was posted inside that window: in `llama_context::sched_supply_experts`,
in the `moe_predict_ids` branch, where the prediction of layer L+1 is read. That runs
after `prepare(L)` and before the HTP split of L is enqueued, so the read overlaps
the DSP work of layer L. The bank got a reserved tail of k slots (env
`LLAMA_MOE_PREFETCH_SLOTS`), covered by the buffers and by the residency map. A
single reader thread claims a tail slot with a pending marker: `llama_moe_bank_evict::drop`
removes the pair it held, the pair is not in the map while the record is written, the
claim is passed to `llama_moe_bank_evict::victim` through the `reserved` array so a
demand call cannot plan into it, and the free count of the admission check is reduced
by the open claims. After the read the pair is installed and the slot is marked as
written by the reader. Consumption is non-blocking by construction: a pair still
being read is a miss that the demand path reads itself, and the reader drops its copy
when it publishes.

## Two-arm result

Canoe, MiniCPM Q3 pack, `--ub 1 -c 512 -n 64`, 3200 slot bank, same session, same
binary, prediction depth 1 in both arms (so the graph work is identical).

| arm | hits | misses | bytes_read | evictions | eval ms/token | t/s |
|---|---|---|---|---|---|---|
| prediction on, tail 0 | 21902 | 5138 | 8081375232 | 1938 | 134.50 | 7.44 |
| prediction on, tail 16 | 19343 | 7697 | 12106334208 (+50%) | 4497 | 207.97 | 4.81 |
| prediction on, tail 32 | 19800 | 7240 | 11387535360 (+41%) | 4040 | 203.59 | 4.91 |

Reader counters at tail 16: `jobs 2024, skipped 1018, claimed 6821, read 6380,
used 2069, late 2586, lost 441, failed 0`.

- coverage, reader records the demand took / reader records read = 2069 / 6380 = 32.4%
- coverage against the demand path = 2069 / (2069 + 7697) = 21.2%
- late, demand records still in flight when the layer was supplied = 2586 / 7697 misses = 33.6%
- 50% of the predictions were dropped unfetched (`skipped 1018 / jobs 2024`): the
  reader could not keep up with the per-layer window.

Six interleaved pairs, tail 0 against tail 16, same binary:

| pair | tail 0 ms/token | tail 16 ms/token | difference |
|---|---|---|---|
| 1 | 111.45 | 193.49 | 82.04 |
| 2 | 136.05 | 206.15 | 70.10 |
| 3 | 136.27 | 564.02 | 427.75 |
| 4 | 544.50 | 578.93 | 34.43 |
| 5 | 540.64 | 574.50 | 33.86 |
| 6 | 543.37 | 571.13 | 27.76 |

The tail-16 arm is slower in 6 of 6 pairs (sign test p = 0.016), but pairs 3 to 6 were
taken while the device degraded from load 11.2 to 13.9 and both arms slowed by 4x, so
their differences are not comparable in magnitude. Pairs 1 and 2 are the usable
throughput numbers: 1.7x and 1.5x slower with the reader on. The byte count is the
load-independent statement and it grows in every clean run: 8.08 GB to 11.5-12.1 GB.

## Why it loses: at 87.8% hit rate the misses are the unpredictable ones

The prediction has 81% precision: 81 out of 100 predicted ids are ids the next layer
really selects. But at 87.8% window hit rate, 81% of the pairs the next layer selects
are already resident. So the pairs a prefetch can usefully read are the intersection
of "predicted right" and "not resident", which is 8 x 0.81 x 0.19 = 1.2 pairs per
layer, while the pairs it must read to get them are "predicted and not resident" =
8 x (1 - 0.81 x 0.878) = 2.3 pairs per layer. Measured: 6821 claims / 85 forwards / 40
layers = 2.0 per layer, and 32.4% of them were used, which is the 1.2/2.3 ratio.

The window arithmetic closes the case on its own. w5 measured 1.6 ms of host idle time
per layer (0.97 DSP wait + 0.45 CPU routing + 0.18 enqueue). At the read protocol of
main (0.86 GB/s before it, ~1.3 GB/s after) 1.6 ms is 1.3 to 2.1 MB, that is 0.8 to 1.3
records. The demand path itself needs 1.2 records per layer, so even a perfect,
byte-free lookahead only just fits. A real one needs 2.0 to 2.9 records to cover 0.6
to 1.2 of them, which is 50% more bytes than the step reads today, and flash time is
the wall the step is already against: the extra bytes extend the step instead of
hiding in it. This is why the tail-32 arm is worse than tail-16 rather than better,
which rules out "the window is too small" and "the tail is too small" as explanations.

The same reasoning explains why prefetch pays in the reference engine and not here:
the reference runs at 74.4% hit rate, so about a quarter of its demand misses are
predictable. The 13.4 points of hit rate we have over it are exactly the predictable
part, already served by residency. Lookahead has nothing left to aim at.

## A second, independent problem: the reader writes without a DSP flush

The upload path (`ggml_backend_hexagon_set_tiled_expert`) calls `sess->flush_sync()`
before it writes, so it never overwrites a slot the DSP is still reading. The reader
had to stay off the DSP drain (draining from a worker is the one thing the profile
told us not to do), so its writes go in unflushed. Under load the tail-16 arm
produced different bank counters for the same configuration: tail 16 read 12.1 GB in
one run and 5.1 GB in another, with hits 19343 against 23793, while the tail-0 arm was
bit identical in all runs. A residency map cannot explain that; the likely cause is
the reader overwriting a slot the DSP is still reading, which corrupts the expert
outputs and changes the routing. So even if bytes were free, this design needs a
flush discipline that it cannot have without putting the write back on the main
thread, which removes the overlap.

## What would change the verdict

- A hit rate low enough that the miss set is predictable. At 74% the useful-to-read
  ratio would be about 3x better and the bytes would close.
- A prediction that names the misses rather than the selection: the current predictor
  reproduces the router, so it inherits the hit rate. Predicting "which of the top-8
  is not resident" would need residency inside the graph.
- A larger DSP window per layer (fewer, larger splits), which raises the byte budget
  the reader may spend. That is a scheduler/routing change, not a prefetch change.
