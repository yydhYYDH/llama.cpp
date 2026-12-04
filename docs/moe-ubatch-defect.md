# The ubatch 4 correctness defect: cause and fix

Status: fixed. The cause is in our own host code, not in the Hexagon kernels and not
in the reference's indirection. Section "The cause" has the one-line version; the
sections after it are the measurement trail that got there and are kept because two of
the hypotheses in it were wrong and cost device time.

## The cause

`llama_moe_tiled_bank::prepare` reused one array for two different maps. `assign()`
fills `selection.slots[position]` with the index of the expert in the call's unique
list, which is what a position map is. The planning loop then wrote the *bank slot* of
each unique expert into the same array at the *unique index*
(`selection.slots[index] = slot`), and the function copied that array to `output`.

- With one row of 8 distinct experts the two maps coincide (position i is unique
  expert i), so nothing was wrong.
- With several rows the same expert appears once per row, so the unique list is
  shorter than the position list. Positions past `uniq.size()` still answered a unique
  index instead of a bank slot, and positions below it answered the slot of the i-th
  unique expert instead of the slot of their own expert. The graph then read another
  expert's record for part of the batch.

That exactly matches the symptom the Lead corrected: the output stays coherent and the
first token changes, because most of the batch is fine and the affected rows carry the
wrong weights.

The fix keeps the two maps apart: `uniq_slots[unique index]` holds the bank slot, the
selection keeps the position map, and the output is translated once at the end
(`output[i] = uniq_slots[selection.slots[i]]`).

The gate: new host test `check_multi_row` in `tests/test-moe-tiled-bank.cpp` seeds the
bank so expert 2 and expert 3 own slots 0 and 1, then asks for two identical rows
`{0,1,2,3,0,1,2,3}` and four rows with a reversed one. It failed before the fix at
`output[index] == output[index + 4]`, and passes after. On the device the repro prompt
now produces the same text at -ub 1, 2, 3, 4, 8, 32 and 128, and the -ub 1 bank
counters are unchanged at 21902 hits / 5138 misses / 8081375232 bytes.

Below is the measurement trail that led here.

## The defect

Correct output at ubatch 1, 2, 3; wrong at 4 and above. The threshold is the number
of activation rows in one forward, not the `-ub` value by itself. Checked with two
prompts whose token counts are known from the prompt eval line: "The capital of
France is" is 15 tokens, "Hello" is 11 tokens (the CLI applies a chat template, so
even "Hello" is 11). With `-ub 4` the first forward has 4 rows in both cases and both
break; with `-ub 3` the largest forward has 3 rows and both are correct.

```
-ub 1,3     "[Start thinking] Thinking Process: ..."        correct
-ub 4       "The capital of France is The capital of France" wrong, echoes the prompt
-ub 8,16+   "It seems like your message ..."                 wrong
```

Repro, about 15 s per run, no cache or thermal control needed:

```
./bin/llama-cli -lv 1 --no-warmup -m minicpm47-les-hexagon.gguf \
  --moe-experts experts-htp-tiled --moe-slot-bank 3200 --device HTP0 -ngl all \
  -c 512 -b 512 -ub 4 -n 8 --temp 0 --seed 42 --moe-io-threads 4 \
  -p 'The capital of France is'
```

## What is excluded, each by a run

| hypothesis | test | result |
|---|---|---|
| chat template / `--reasoning off` | chat mode at -ub 1 | correct reference answer ("Rain forms through the water cycle ...") |
| flash attention | `-fa off` at -ub 4 | still wrong |
| model offload | `-ngl 0` at -ub 4 | still wrong (the expert bank is HTP-only, so the select path still runs on the DSP) |
| graph reuse / realloc | `LLAMA_GRAPH_REUSE_DISABLE=1`, `GGML_SCHED_DEBUG_REALLOC=1` | still wrong |
| HMX kernel | `GGML_HEXAGON_MM_SELECT=1` (HVX only) and `=2` | both wrong; `=0` refuses to start for the external bank |
| HVX quant variant (block vs row) | `GGML_HEXAGON_NHVX=1` at -ub 1, `=2` at -ub 2 | correct, so the row variant is not broken by itself |
| weights | served from the same Q3 pack, byte identical per the Lead's hashes | not it |
| dense core path | qwen2.5-0.5b on CPU, -ub 4..24 | correct; wrong at -ub 32 (separate, higher threshold, unconfirmed, may be unrelated) |
| spec as a workaround | `-ub 2` + `--spec-draft-n-max 1` | aborts: `llama-batch.cpp:764 GGML_ASSERT(n_ubatch > n_keep_tail)`, so spec needs n_ubatch >= 4, which is exactly the broken band |

## The measurement that points at the cause

At -ub 4 the outcome depends on the **bank slot count**, which is the tensor's
`ne[2]` and the `n_as` the `MUL_MAT_ID` path uses:

| bank slots | -ub 4 output |
|---|---|
| 3200 | "The capital of France is The capital of France" (echo, wrong) |
| 1280 | "The capital of France is **" (wrong) |
| 1024 | "[Start thinking] The capital of France is **Paris**." (correct) |
| 320 | "[Start thinking] **Paris** The capital of France" (partly wrong) |

Nothing in the model or the routing depends on the bank size; only the slot ids do.
So the corruption scales with the size of the per-slot mapping arrays that
`htp_mmid_prepare_mapping` builds in DDR scratch pad (`matrix_row_counts`, `n_as *
mapping_stride` entries) and with the `for cur_a in 0..n_as` sweep in
`op_matmul_id`. A correct mapping must produce the same answer for any bank size,
because the record that a slot holds is what the kernel reads.

The reference engine has explicit support for exactly this indirection:
`op_matmul_id` there reads `const int n_as = (int) mmctx->n_as;` with the comment
"logical slot capacity (with indirection != ne02)", and its `mmctx` carries the
logical slot count separately from the tensor's `ne[2]`. This tree uses
`const int n_as = ne02;` and has no notion of a logical slot capacity. The reference
added that for its own window mode; the external bank here is the same kind of
indirection, and it is the newest thing in the path.

## Next steps, in order

1. Diff the whole `MUL_MAT_ID` path against the reference's indirect-addressing
   version: `op_matmul_id`, `hmx_mm_op_matmul_id`, the HVX select kernel entry, and
   `mmctx->n_as`. The reference files are
   `/home/yydh/moe-exp` at `origin/main`, `ggml/src/ggml-hexagon/htp/matmul-ops.c`
   (`op_matmul_id` and the mapping functions differ substantially from this tree).
2. Probe with a smaller bank while fixing: the 1024-against-1280 result at -ub 4 is a
   20-second A/B that says whether a change fixed the mapping.
3. Gate: there is no host test that can see a DSP-side mapping bug, so the gate must
   be the device repro. If the fix moves to host code (the kparams decision for
   `n_as`, `act_nrows`, `is_batched`), add a host test for that decision, as the
   earlier `htp-mm-dispatch.h` work did.
4. After the fix, the full gate from the task: correct text at -ub 1 through 128, and
   the -ub 1 counters unchanged (21902 hits / 5138 misses / 8081375232 bytes at 3200
   slots, N=64), then re-run the spec matrix and the two-engine comparison, which are
   both currently blocked on this.
