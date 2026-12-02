# MobiInfer CLI migration baseline

| Role | Repository and revision |
| --- | --- |
| Stock build and full GGUF reference | [`ggml-org/llama.cpp` at `9a278b0`](https://github.com/ggml-org/llama.cpp/tree/9a278b02b83d476d7c9758c8c91e32392f896e66) |
| External expert release reference | [`IPADS-SAI/Mobiinfer-Android` v0.4.7 at `61b9a2c`](https://github.com/IPADS-SAI/Mobiinfer-Android/tree/61b9a2c37a702eec985703434e7e4a440a413b41) |
| Migration candidate | A branch of [`yydhYYDH/llama.cpp`](https://github.com/yydhYYDH/llama.cpp) based on `9a278b02b83d476d7c9758c8c91e32392f896e66` |
| Research source | `yydhYYDH/moe-exp` at `c939dcfa64c16a0d98b8b0ef3ae2f0761a714aad`. See the [engine sync](https://github.com/IPADS-SAI/Mobiinfer-Android/pull/11) for the changes imported into the release. |

## Build identity

For each engine, build `llama-cli`, its host libraries, and the v81 skel from the same checkout. Use the Android release preset in the [Snapdragon build guide](README.md#manual-cmake-build) and the [MobiInfer standalone CLI build instructions](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/61b9a2c37a702eec985703434e7e4a440a413b41/DEPLOY.md#62-独立构建-hexagon-引擎命令行). Both fixed source trees supply the `arm64-android-snapdragon-release` preset and `htp-v81` target.

Record the source SHA, patches, CMake configure command, CMake cache, compiler/NDK and Hexagon SDK/tool versions, and SHA-256 of the CLI and deployed libraries, including `libggml-htp-v81.so`. Keep the launch settings and deployed package for each run. Use the device arch and placement logs to confirm the loaded path.

## Benchmark inputs

Run the release and candidate on the same v81 device using one session for each external expert configuration. Freeze the dense GGUF, expert manifest, every referenced shard, and DSpark draft by SHA-256. The [release catalog](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/61b9a2c37a702eec985703434e7e4a440a413b41/Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt) defines the text bundles below.

| Bundle | Dense model | Expert files | Draft |
| --- | --- | --- | --- |
| [MiniCPM-V 4.7 Q3](https://modelscope.cn/models/fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon) | `minicpm47-les-hexagon.gguf` | `experts-htp-tiled/` | `dspark-MiniCPM-V-4_7-q8_0.gguf` |
| [MiniCPM-V 4.7 Q2](https://modelscope.cn/models/fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon-q2k) | `dense/minicpm47-q2kdense-q1exp-30tps.gguf` | `experts/` | `dense/dspark-MiniCPM-V-4_7-q2k-q4km.gguf` |

Use `Explain how rain forms in clear simple English.` as the initial text fixture. Save the exact prompt file, rendered token IDs, seed, sampling options, and output token target. Run the full GGUF regression separately on stock and candidate using the same full GGUF, with the expert cache disabled. Each external bundle uses its own matched assets.

Capture argv, effective inference environment, actual device placement, ctx/batch/ubatch, expert window and bank sizes, and draft settings. Record the SoC, ROM, temperature and cache state for each sample. Save raw stdout, stderr and the native exit code in a distinct result directory per request. Use the [release bench runner](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/61b9a2c37a702eec985703434e7e4a440a413b41/bench/README.md) with explicit values to freeze the run configuration.

## Check a model and expert pack pair

```sh
llama-cli --check-moe-experts dense/minicpm47-q2kdense-q1exp-30tps.gguf experts/
```

The check opens local GGUF metadata and validates the external manifest against the decoder layers of a Qwen3 MoE or Qwen3.5 MoE model. It checks the router, expert count, top-k and routed tensor geometry, including split and fused gate/up weights where supported. The CLI exits after the metadata check, before creating an inference context. Use the release `SHA256SUMS` separately to verify the exact model, manifest and shard contents.

## Run synchronous external experts on v81

```sh
llama-cli -m dense/minicpm47-q2kdense-q1exp-30tps.gguf \
    --moe-experts experts/ --moe-slot-bank 16 \
    --device HTP0 -ngl all -c 512 -ub 2 --no-warmup \
    --single-turn --simple-io -p 'Explain how rain forms.' -n 8
```

Use a matching dense GGUF and tiled Q2_K/Q3_K expert pack. `LLAMA_MOE_HTP_PACKED_DIR` supplies the pack path when the CLI option is absent. The CLI uses one local sequence and one selected HTP device. The bank defaults to the model's top-k. When the bank has fewer slots than the expert count, the runtime caps `ubatch` at `slots / top-k` so every possible routed union fits. It logs the effective size and bank allocation.

The router produces model expert IDs for combining the outputs. A CPU split selects the distinct IDs and loads their tiled records into the shared device bank. The expert matmuls use the corresponding slot IDs. Prefill and decode reuse these same physical buffers. A supply error stops the graph and requires a fresh context. This synchronous path is a correctness baseline for later scheduling and performance comparisons. Automatic fit, speculative decoding and the GGUF MoE cache are unavailable in this mode.

## Validate a captured sample

Use the native timing lines for one completed text request. Pass the expected processed prompt and generated token counts from the fixture. If the CLI reuses a cached prefix, count only the prompt tokens it processes in this request. Prompt and decode measurements represent the CLI's reported prompt processing and generation phases. They exclude process startup and model load.

Both engines start the decode timer at the first sampled token. The JSON preserves the reported token count and duration and uses `eval.tokens - 1` as `eval.timed_tokens` to calculate throughput consistently. The validator requires at least two generated tokens. Published headline results may use a different numerator. [Release timer](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/61b9a2c37a702eec985703434e7e4a440a413b41/tools/server/server-context.cpp#L3664) · [Upstream timer](https://github.com/ggml-org/llama.cpp/blob/9a278b02b83d476d7c9758c8c91e32392f896e66/tools/server/server-context.cpp#L4857)

```sh
python3 scripts/snapdragon/cli-bench-result.py \
    --stderr run/stderr.log --exit-code "$(cat run/exit-code.txt)" \
    --prompt-tokens 22 --eval-tokens 64 \
    --require-stderr 'ggml-hex: HTP0 hwinfo:' \
    --require-stderr 'draft acceptance =' >run/result.json
```

The numbers above illustrate a 22-token prompt and a 64-token output target. For each engine, set additional `--require-stderr` markers for its active expert pack and draft where applicable. Markers are literal checks on the captured stderr. Use the saved fingerprints and placement evidence to qualify the full run.

Exit code `0` emits prompt and decode timing with `valid: true`. Exit code `1` emits an invalid result with the original exit code and reason. Exit code `2` indicates invalid input to the validator. This offline check has no device dependency.
