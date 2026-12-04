# Snapdragon-based devices

## Setup

The cross-compilation toolchain images are provided by the
[Qualcomm Snapdragon Toolchain registry](https://github.com/snapdragon-toolchain).
These Docker images include the Android NDK, OpenCL SDK, Hexagon SDK, CMake, and the necessary cross-compilers:

* **Android toolchain**: `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`
* **Linux toolchain**: `ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`

The unified build utility (`scripts/snapdragon/build.py`) automatically pulls
and orchestrates these containers to perform target compilation.
You only need to ensure that Docker (or Docker Desktop on macOS/Windows) is running on your host machine.
Specific setup, build, and installation details for Linux and Windows on Snapdragon platforms are documented in:
* [Linux on Snapdragon guide](linux.md)
* [Windows on Snapdragon guide](windows.md)

## How to Build

### Using build.py script (Recommended)

The easiest way to build llama.cpp is by using the `scripts/snapdragon/build.py` script. It automatically copies the CMake presets,
launches the correct compilation Docker container, builds the libraries and tools,
installs them, and optionally pushes them to your ADB device.

Build and deploy for Android target (accepts `android` or `adb` alias):
```
$ ./scripts/snapdragon/build.py --target adb --push
```

Build and deploy for Linux target (accepts `linux` or `lnx` alias):
```
$ ./scripts/snapdragon/build.py --target linux:user@host --push
```

### Manual CMake Build

Alternatively, you can build llama.cpp manually by entering the cross-compilation Docker container and running the CMake commands:

```bash
# Start the cross-compilation container manually:
~/src/llama.cpp$ docker run -it --rm -u $(id -u):$(id -g) --volume $(pwd):/workspace --platform linux/amd64 ghcr.io/snapdragon-toolchain/arm64-android:v0.8

# Inside the container, build the project using presets:
[d]/workspace> cp docs/backend/snapdragon/CMakeUserPresets.json .

[d]/workspace> cmake --preset arm64-android-snapdragon-release -B build-snapdragon
Preset CMake variables:
  ANDROID_ABI="arm64-v8a"
  ...
  CMAKE_TOOLCHAIN_FILE="$env{ANDROID_NDK_ROOT}/build/cmake/android.toolchain.cmake"
  GGML_HEXAGON="ON"
  GGML_OPENCL="ON"
  GGML_OPENMP="OFF"
  HEXAGON_SDK_ROOT="$env{HEXAGON_SDK_ROOT}"
...
-- Including OpenCL backend
-- Including Hexagon backend
...
-- Build files have been written to: /workspace/build-snapdragon

[d]/workspace> cmake --build build-snapdragon
...
[144/356] Performing build step for 'htp-v73'
[1/16] Generating htp_iface_skel.c, htp_iface_stub.c, htp_iface.h
[2/16] Building C object CMakeFiles/ggml-htp-v73.dir/hvx-sigmoid.c.obj
[3/16] Building C object CMakeFiles/ggml-htp-v73.dir/htp-dma.c.obj
[4/16] Building C object CMakeFiles/ggml-htp-v73.dir/worker-pool.c.obj
...
-- Installing: /workspace/build-snapdragon/ggml/src/ggml-hexagon/libggml-htp-v73.so
-- Installing: /workspace/build-snapdragon/ggml/src/ggml-hexagon/libggml-htp-v75.so
...
```

To generate an installable "package" simply use cmake --install:

```
[d]/workspace> cmake --install build-snapdragon --prefix pkg-android/llama.cpp
-- Install configuration: "Release"
-- Installing: /workspace/pkg-android/llama.cpp/lib/libggml-cpu.so
-- Installing: /workspace/pkg-android/llama.cpp/lib/libggml-opencl.so
-- Installing: /workspace/pkg-android/llama.cpp/lib/libggml-hexagon.so
-- Installing: /workspace/pkg-android/llama.cpp/lib/libggml-htp-v73.so
-- Installing: /workspace/pkg-android/llama.cpp/lib/libggml-htp-v75.so
-- Installing: /workspace/pkg-android/llama.cpp/lib/libggml-htp-v79.so
-- Installing: /workspace/pkg-android/llama.cpp/lib/libggml-htp-v81.so
-- Installing: /workspace/pkg-android/llama.cpp/lib/libggml.so
...
-- Installing: /workspace/pkg-android/llama.cpp/bin/llama-bench
-- Installing: /workspace/pkg-android/llama.cpp/bin/llama-cli
...
```

### Build without Docker

The presets only need `ANDROID_NDK_ROOT`, `HEXAGON_SDK_ROOT` and `HEXAGON_TOOLS_ROOT`. Point them at a local
installation and build on the host directly:

```bash
~/src/llama.cpp$ export ANDROID_NDK_ROOT=/path/to/android-ndk
~/src/llama.cpp$ export HEXAGON_SDK_ROOT=/path/to/hexagon/SDK
~/src/llama.cpp$ export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/<version>

~/src/llama.cpp$ cp docs/backend/snapdragon/CMakeUserPresets.json .
~/src/llama.cpp$ cmake --preset arm64-android-snapdragon-release -B build-android
~/src/llama.cpp$ cmake --build build-android -j $(nproc)
```

`scripts/snapdragon/build.py --no-docker` wraps the same steps and adds `--push`.

The HTP skels are not signed on Linux or Android builds. `GGML_HEXAGON_HTP_CERT` only applies to the Windows
installation branch, so no certificate is needed to produce a working `libggml-htp-v*.so`.

#### Hosts with an older NDK or without an OpenCL SDK

The preset targets `android-34` and enables `GGML_OPENCL`. Both settings come from the Docker toolchain image,
which ships NDK r28b and an OpenCL SDK. A host with a different setup needs two overrides:

```
$ cmake --preset arm64-android-snapdragon-release -B build-android \
      -DANDROID_PLATFORM=android-33 -DGGML_OPENCL=OFF
```

* `ANDROID_PLATFORM=android-33`: NDK r25 and older refuse `android-34` with
`android-34 is above the maximum supported version 33`. This is a toolchain limit, not a project requirement.
Keep the default on a current NDK.
* `GGML_OPENCL=OFF`: required when no OpenCL SDK is installed, since the preset enables the OpenCL backend.
This drops the Adreno GPU backend and leaves CPU and Hexagon.

Neither override changes the compile flags in the preset (`-march=armv8.7a+fp16+dotprod+i8mm`, `-ffp-model=fast`,
`-flto`), so the Hexagon code is built exactly as in the container.

## How to Install

### Android

For this step, your device needs to be configured for on-device development.
Please see https://developer.android.com/studio/debug/dev-options for details.

Once ADB is enabled, use `adb push` to install `pkg-android` on the device.
**Note that the toolchain Docker image doesn't have ADB and doesn't set up the ADB bridge. Please use native ADB on the host.**

```
~/src/llama.cpp$ adb push pkg-android/llama.cpp /data/local/tmp/
pkg-android/llama.cpp/bin/: 67 files pushed, 0 skipped. 190.2 MB/s (919095042 bytes in 4.607s)
pkg-android/llama.cpp/include/: 19 files pushed, 0 skipped. 20.5 MB/s (255173 bytes in 0.012s)
pkg-android/llama.cpp/lib/: 16 files pushed, 0 skipped. 144.4 MB/s (43801382 bytes in 0.289s)
102 files pushed, 0 skipped. 186.9 MB/s (963151597 bytes in 4.914s)
```

At this point, you should also install some models:

```
~/src/llama.cpp$ wget https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf
...
2025-10-11 12:04:52 (10.7 MB/s) - ‘Llama-3.2-1B-Instruct-Q4_0.gguf’ saved [773025920/773025920]

~/src/llama.cpp$ adb push Llama-3.2-1B-Instruct-Q4_0.gguf /data/local/tmp/gguf
Llama-3.2-1B-Instruct-Q4_0.gguf: 1 file pushed, 0 skipped. 38.3 MB/s (773025920 bytes in 19.250s)
```

### Windows

All artifacts are already installed in the `pkg-wos` folder.
To run, you can use the `scripts/snapdragon/run.py` runner script (see details below).

## How to Run

The easiest way to run llama.cpp cli tools is using the provided `scripts/snapdragon/run.py` wrapper script. This script automatically
maps CLI options to environment variables, resolves executable paths, and runs the command locally, via ADB, or remotely via SSH on the
target device.

llama.cpp supports three backends on Snapdragon-based devices: CPU, Adreno GPU (GPUOpenCL), and Hexagon NPU.
You can select which backend(s) to run the model on using the `--device` option of the tool (or `--devices` option in `run.py`).

Hexagon NPU behaves as a "GPU" device when it comes to `-ngl` and other offload-related options.

Here are some examples of running various llama.cpp tools.

Generating a completion with Gemma on Android (relying on default `HTP0:0` device and default thread count `-t 6`):

```
~/src/llama.cpp$ ./scripts/snapdragon/run.py --target adb -- llama-completion -m models/gemma-2-2b-it-Q4_0.gguf -f prompts/sample_prompt_1024.txt --jinja -st
...
ggml-hex: Hexagon backend (experimental) : allocating new registry : ndev 1
ggml-hex: Hexagon Arch version v79
ggml-hex: allocating new session: HTP0:0
...
load_tensors: offloading output layer to GPU
load_tensors: offloaded 27/27 layers to GPU
load_tensors:          CPU model buffer size =   300.00 MiB
load_tensors:      HTP0:0 model buffer size  =  1400.26 MiB
...
llama_perf_context_print: prompt eval time =     320.00 ms /  1024 tokens (    0.31 ms per token,  3200.00 tokens per second)
llama_perf_context_print:        eval time =     2100.00 ms /   100 runs   (   21.00 ms per token,    47.62 tokens per second)
```

Simple question for Llama-3.2-1B:

```
~/src/llama.cpp$ ./scripts/snapdragon/run.py --target android --devices HTP0 -- llama-cli -m Llama-3.2-1B-Instruct-Q4_0.gguf -p "what is the most popular cookie in the world?"
...
ggml-hex: Hexagon backend (experimental) : allocating new registry : ndev 1
ggml-hex: Hexagon Arch version v79
ggml-hex: allocating new session: HTP0
ggml-hex: new session: HTP0 : session-id 0 domain-id 3 uri file:///libggml-htp-v79.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0 handle 0xb4000072c7955e50
...
load_tensors: offloading output layer to GPU
load_tensors: offloaded 17/17 layers to GPU
load_tensors:          CPU model buffer size =   225.49 MiB
load_tensors:         HTP0 model buffer size =   504.26 MiB
...
I hope this helps you understand the world's most popular cookies! [end of text]
...
llama_perf_sampler_print:    sampling time =      30.08 ms /   487 runs   (    0.06 ms per token, 16191.77 tokens per second)
llama_perf_context_print:        load time =     617.94 ms
llama_perf_context_print: prompt eval time =      80.76 ms /    11 tokens (    7.34 ms per token,   136.21 tokens per second)
llama_perf_context_print:        eval time =    9210.59 ms /   475 runs   (   19.39 ms per token,    51.57 tokens per second)
llama_perf_context_print:       total time =    9454.92 ms /   486 tokens
llama_perf_context_print:    graphs reused =        473
llama_memory_breakdown_print: | memory breakdown [MiB] | total   free    self   model   context   compute    unaccounted |
llama_memory_breakdown_print: |   - HTP0 (Hexagon)     |  2048 = 2048 + (   0 =     0 +       0 +       0) +           0 |
llama_memory_breakdown_print: |   - Host               |                  439 =   225 +     136 +      77                |
```

Op test for MUL_MAT:

```
~/src/llama.cpp$ ./scripts/snapdragon/run.py --target adb --devices HTP0:0 -- test-backend-ops -b HTP0:0 -o MUL_MAT
...
Backend 2/3: HTP0:0
Device description: Hexagon
Device memory: 2048 MB (2048 MB free)
MUL_MAT(type_a=q4_0,type_b=f32,m=16,n=1,k=256,bs=[1,1],nr=[1,1],per=[0,1,2,3],v=0,o=1): OK
MUL_MAT(type_a=q4_0,type_b=f32,m=16,n=2,k=256,bs=[1,1],nr=[1,1],per=[0,1,2,3],v=0,o=1): OK
MUL_MAT(type_a=q4_0,type_b=f32,m=16,n=3,k=256,bs=[1,1],nr=[1,1],per=[0,1,2,3],v=0,o=1): OK
```

Expert slot upload and `MUL_MAT_ID` on the device, from a build configured with `-DGGML_BACKEND_DL=ON`:

```bash
~/src/llama.cpp$ adb push build-android/bin/. /data/local/tmp/llama.cpp/bin/
~/src/llama.cpp$ adb shell "cd /data/local/tmp/llama.cpp && \
      LD_LIBRARY_PATH=./bin GGML_HEXAGON_LIBHTP_DIR=/data/local/tmp/lib \
      ./bin/test-hexagon-expert-upload ./bin/libggml-hexagon.so --compute"
q2_K: 2688 bytes/slot, upload and MUL_MAT_ID OK
q3_K: 4096 bytes/slot, upload and MUL_MAT_ID OK
```

The test builds its own quantized tiles, so it needs no model or expert pack. Pass `--compute` to run the
`MUL_MAT_ID` step on the NPU; without it only the upload path runs. It takes the loaded `libggml-hexagon.so` as its
only argument.

Llama benchmark:

```
~/src/llama.cpp$ ./scripts/snapdragon/run.py --target adb --devices HTP0 -- llama-bench -p 128 -n 64 -m Llama-3.2-1B-Instruct-Q4_0.gguf
...
ggml-hex: Hexagon backend (experimental) : allocating new registry : ndev 1
ggml-hex: Hexagon Arch version v79
ggml-hex: allocating new session: HTP0
ggml-hex: new session: HTP0 : session-id 0 domain-id 3 uri file:///libggml-htp-v79.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0 handle 0xb400007d4b231090
| model          |       size | params | backend    | ngl | threads | n_batch | mmap |  test |           t/s |
| ---------------| ---------: | -----: | ---------- | --: | ------: | ------: | ---: | ----: | ------------: |
| llama 1B Q4_0  | 729.75 MiB | 1.24 B | HTP        |  99 |       4 |     128 |    0 | pp128 | 169.42 ± 1.75 |
| llama 1B Q4_0  | 729.75 MiB | 1.24 B | HTP        |  99 |       4 |     128 |    0 |  tg64 |  51.54 ± 1.13 |
```

For MobiInfer text generation comparisons, see the [CLI baseline and result validator](mobiinfer-cli-baseline.md).

## Device Differences

### HTP library search path

`GGML_HEXAGON_LIBHTP_DIR` tells the backend where to find `libggml-htp-v<arch>.so`. Some SoCs expose the NPU through
a single named FastRPC domain instead of the static `cdsp:3` domain. On those devices the backend loads the skel
through the DSP search path, and that path must be short.

Point the variable at a shallow directory such as `/data/local/tmp/lib` on those devices. A deeper directory makes the
session open fail with `error 0x80000600` when the backend tries the absolute path, and the process aborts. Deploy the
skels to `/data/local/tmp/lib` and pass `--hex-libhtp-dir /data/local/tmp/lib` to `run.py`.

Confirm the domain in the startup log. A static CDSP device prints `domain=cdsp:3`; a device with a named NPU domain
prints `domain=nsp<id>:<id>`. Both are correct, this is a device topology difference rather than a backend fault.

## Sharing the devices between agents

Two phones are attached and every agent shares them. A run that collides with
another agent's run on the same phone produces numbers that mean nothing: the
DSP is a single resource, and a second session fails with `open_shell failed
for domain 3` followed by `user err 0x80000600`.

`devlock` serializes runs. It lives in `/home/yydh/bin/devlock` and is modelled
on the lock that already worked in the omni tree
(`equiv-prep/run-equiv.sh`).

```sh
export PATH=/home/yydh/bin:$PATH

devlock status                 # who holds what
devlock acquire <serial> 600 <owner>   # 0 = acquired, 3 = busy after waiting
devlock release <serial> <owner>

# or wrap the whole run, which releases on exit even after a failure
devlock run <serial> <owner> -- ./llama-bench -m model.gguf -p 64 -n 4 -r 2
```

Why `mkdir` and not `flock`: on the device `/system/bin/sh` is mksh and a file
descriptor opened with `exec 8>file` is CLOEXEC there, so toybox `flock(1)`
reads a closed descriptor and fails. The lock here is a host-side `mkdir(2)`,
which is atomic and needs no descriptor.

The lock waits, then gives up: `devlock run` exits with status 3 and does NOT
run the command when it cannot get the lock, so a busy phone never produces a
measurement that is silently mixed with another run. A holder that died, or a
lock past its deadline, is stolen.

Pass the serial and an owner name so `devlock status` says who is using which
phone. A bare `devlock acquire` holds the phone until `devlock release`, and the
lock carries a deadline rather than a process id, because `acquire` itself is a
short lived process.

### Who uses which phone

| phone | serial | who | why |
|---|---|---|---|
| canoe | `10AG9L1QAA003LR` | expert residency and eviction work | it holds the 15 GB tiled expert pack those experiments need, and only ~10 GB is free so the pack cannot be copied off |
| sun | `EP0110MZ0BB291368W` | kernel, dispatch and fusion work | 211 GB free, and operator counts and kernel timing do not need a particular HTP arch |

The split follows the model assets, not the HTP version: a phone that holds a
pack nobody can move stays with the work that needs it. Either phone can run a
correctness gate. Take the one you were assigned for benchmarks, and only borrow
the other after saying so on the task card.

Before starting, also check for processes another agent started outside the lock:

```sh
adb -s <serial> shell 'ps -A -o NAME | grep -i llama'
```

Never kill another agent's process. Wait, or use the other phone.

### Builds

The machine has 14 GB of RAM shared by every agent. Cap the build at `-j 4`,
and drop to `-j 2` if `free -g` shows less than 2 GB available. Each worktree
needs its own build directory.

### Transient session failures

The NPU can reject a new session right after a large `adb push` or a heavy run, reporting `open_shell failed for
domain 3` and then `user err 0x80000600` before aborting. Open sessions recover within a few seconds, and the same
command then passes. Wait about ten seconds after deploying files, then retry once before treating a failure as a
regression. A failure that repeats on every attempt is real.

### Device health before a measurement

The sensors are not a verdict. On canoe the vendor thermal engine can pin the
`cdsp` cooling device at a high state while a session still runs at full speed,
and a capped session can look identical on the sensors. The reliable check is a
short fixed benchmark compared against a known value.

Run this first, with the exact command and binary you are about to measure:

```sh
adb -s <serial> shell 'cd /data/local/tmp/w5 &&
  LD_LIBRARY_PATH=bin GGML_HEXAGON_LIBHTP_DIR=lib GGML_HEXAGON_MBUF=8G \
  ./bin/llama-cli -lv 4 --no-warmup -m <model> --moe-experts <pack> \
    --moe-slot-bank 3200 --device HTP0 -ngl all -c 512 -ub 1 -b 8 -n 16 \
    --temp 0 --seed 42 -p "Explain how rain forms in clear simple English." \
    > /tmp/health.log 2>&1; grep -o "eval time =.*" /tmp/health.log | tail -1'
```

Known value on canoe: an `-n 16` run of the external MoE decode at the 3200 slot
bank reads about 100 ms/token (`-n 64` is the same; the counters are hits 21902,
misses 5138, bytes_read 8081375232). Treat the device as unusable when the same
command is more than 20% off that value, whatever the sensors say. Re-run the
baseline immediately before and after an A/B block so a drift is visible.

The cooling states below are useful as a reference for what a capped state looks
like and to tell the two failure modes apart, not as a pass/fail condition:

```sh
adb -s <serial> shell '
  for c in 12 13 14 2 37 38 39 40; do
    printf "cd%s=%s/%s " $c $(cat /sys/class/thermal/cooling_device$c/cur_state 2>/dev/null) \
                               $(cat /sys/class/thermal/cooling_device$c/max_state 2>/dev/null)
  done; echo " load=$(cut -d" " -f1 /proc/loadavg)"'
```

| cooling device | type | observed values | meaning |
|---|---|---|---|
| `cooling_device38` | `cdsp` | 0-5 / 12 on a healthy session; 12/12 on a capped one | DSP clock cap: DSP wait per step went 44 -> 136 ms when it sat at 12/12 |
| `cooling_device37` | `cdsp_hw` | 0 / 1 | hard DSP thermal stop |
| `cooling_device39`/`40` | `cdsp_sw_hvx`/`cdsp_sw_hmx` | 0/11, 0/12 | software HVX/HMX throttle requests |
| `cooling_device12`/`13` | `cpu-cluster0`/`cpu-cluster1` | 0/27, 0-10 / 28 | CPU caps; host-side work slows with them |
| `cooling_device14`, `2` | `ddr-cdev`, `ufs` | 0/1, 0/2 | memory and storage caps |

The 12/12 example is recorded because it did slow a session: with `cdsp` at
12/12 and `cpu-cluster1` at 10/28 the same binary read 488 ms/token at 32 C skin
temperature, with identical bank counters. A non-zero `cdsp` alone is not that
case; the baseline is.

Recovery from a real cap is a reboot: the caps are history based and did not
decay over minutes on an idle, cool phone.

### Reading the external MoE bank counters

The external MoE bank logs its counters when the context is freed, in one line:

```
llama_context: external MoE bank: hits 0, misses 27040, evictions 26912, unchanged 0, union_max 8, bytes_read 42530242560
```

The hit rate is `hits / (hits + misses)`.

`llama-cli` drops the INFO messages of libllama by default, and libllama maps its own INFO level to
`LOG_LEVEL_TRACE`, so a run needs `-lv 4` for that line and for the `ggml-hex` startup messages. `-lv 3` only shows
the messages of the tools themselves. A run without `-lv 4` silently has no counters.

## Throughput Baseline

These numbers only check that the HTP path is healthy on a given device. They use a dense 0.5B model, so they do not
describe MoE expert supply and must not be used as a MoE performance baseline. Establish a new baseline per MoE model.

```bash
# sun: skels sit next to the binaries
~/src/llama.cpp$ ./scripts/snapdragon/run.py --target android:<serial> --devices HTP0 \
      -- llama-bench -m <model.gguf> -p 32 -n 8 -r 2

# canoe: point at the shallow skel directory
~/src/llama.cpp$ ./scripts/snapdragon/run.py --target android:<serial> --devices HTP0 \
      --hex-libhtp-dir /data/local/tmp/lib -- llama-bench -m <model.gguf> -p 64 -n 4 -r 2
```

| SoC | HTP arch | Test | Throughput |
| --- | --- | --- | --- |
| `canoe`, SM8850 | v81 | `pp64` | ~5157 t/s |
| `canoe`, SM8850 | v81 | `tg` | ~146 t/s |
| `sun`, SM8750 | v79 | `pp32` | ~2065 t/s |
| `sun`, SM8750 | v79 | `tg` | ~116 t/s |

All rows use `qwen2.5-0.5b-q4km.gguf` (630M params, 462.96 MiB). `pp128` aborts on `canoe`; keep prompt sizes at 64 or
below there. Use `-r` of at least 2 and report the standard deviation, a single repetition is not a usable measurement.

## Multi-Device Execution Modes

The Hexagon backend supports multiple execution and partitioning modes to accommodate different model sizes, memory
constraints, and single- or multi-NPU hardware topologies:

### 1. Single-Device Mode with Dynamic Buffer Mapping

Runs the model on a single NPU session (e.g. `HTP0` or `HTP0:0`).

A single NPU session provides ~3.5GB of available virtual address space. For models larger than 3.5GB, the backend
automatically maps and unmaps weight buffers during graph execution. This allows large models to run on a single NPU
without manual configuration:

```bash
./scripts/snapdragon/run.py --target adb --devices HTP0:0 -- \
    llama-cli -m models/Llama-3.2-3B-Instruct-Q4_0.gguf -ngl 99 -p "Hello"
```

### 2. Layer-Split Mode across Virtual Sessions (`HTP0,HTP1,...` or `HTP0:0,HTP0:1,...`)

Partitions model layers at load time across multiple virtual sessions hosted on a single physical NPU.

Each virtual session acts as an independent backend device from llama.cpp's perspective (similar to multiple GPUs).
Because layers are permanently distributed across sessions, each session's allocated weights remain within its private 3.5GB
address space window, eliminating runtime buffer re-mapping overhead.

Here is an example of running the GPT-OSS-20B model on a Snapdragon device using 4 virtual sessions on a single NPU:

```bash
./scripts/snapdragon/run.py --target adb \
    --devices HTP0:0,HTP0:1,HTP0:2,HTP0:3 -- \
    llama-cli --load-mode none -m /data/local/tmp/gguf/gpt-oss-20b-Q4_0.gguf -t 4 \
    --ctx-size 8192 --batch-size 128 -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -no-cnv -f surfing.txt
```

Log output snippet:

```
...
llama_model_loader: - type  f32:  289 tensors
llama_model_loader: - type q4_0:   96 tensors
llama_model_loader: - type q8_0:    2 tensors
llama_model_loader: - type mxfp4:  72 tensors
...
load_tensors: offloaded 25/25 layers to GPU
load_tensors:          CPU model buffer size =  1182.09 MiB
load_tensors:       HTP0:1 model buffer size =  2512.58 MiB
load_tensors:       HTP0:3 model buffer size =  2093.83 MiB
load_tensors:       HTP0:0 model buffer size =  2931.34 MiB
load_tensors:       HTP0:2 model buffer size =  2512.58 MiB
...
llama_perf_context_print: prompt eval time =    3843.67 ms /   197 tokens ( 19.51 ms per token, 51.25 tokens per second)
llama_perf_context_print:        eval time =    1686.13 ms /    31 runs   ( 54.39 ms per token, 18.39 tokens per second)
llama_perf_context_print:       total time =    6266.30 ms /   228 tokens
llama_memory_breakdown_print: | memory breakdown [MiB] | total   free    self   model   context   compute    unaccounted |
llama_memory_breakdown_print: |   - HTP0:0 (Hexagon)   |  2048 = 2048 + (   0 =     0 +       0 +       0) +           0 |
llama_memory_breakdown_print: |   - HTP0:1 (Hexagon)   |  2048 = 2048 + (   0 =     0 +       0 +       0) +           0 |
llama_memory_breakdown_print: |   - HTP0:2 (Hexagon)   |  2048 = 2048 + (   0 =     0 +       0 +       0) +           0 |
llama_memory_breakdown_print: |   - HTP0:3 (Hexagon)   |  2048 = 2048 + (   0 =     0 +       0 +       0) +           0 |
llama_memory_breakdown_print: |   - Host               |                 1476 =  1208 +     105 +     162                |
```

### 3. Tensor-Split Mode across Physical Devices (`HTP0:0,HTP1:0,...`)

Distributes model tensors across distinct physical NPU hardware cores using llama.cpp's tensor parallelism
(`--split-mode tensor`).

Tensors are partitioned across physical NPUs for parallel execution (proportions are distributed equally by default without
needing an explicit `--tensor-split` option):

```bash
./scripts/snapdragon/run.py --target adb \
    --devices HTP0:0,HTP1:0 -- \
    llama-cli -m models/Llama-3.2-3B-Instruct-Q4_0.gguf --split-mode tensor -ngl 99 -p "Hello"
```

### 4. Row-Split Multi-Device Mode via Device Grouping (`HTP0[0-1]`)

Groups multiple physical NPU cores into a single logical device using bracket notation (`HTP0[0-1]` or `HTP0[0,1]`).

Unlike host-level tensor-splitting, row-splitting is executed entirely inside the Hexagon backend:

```bash
./scripts/snapdragon/run.py --target adb \
    --devices 'HTP0[0-1]' -- \
    llama-cli -m models/Llama-3.2-3B-Instruct-Q4_0.gguf -ngl 99 -p "Hello"
```

You can also combine row-splitting with layer-splitting across multiple grouped devices (e.g. `--devices 'HTP0[0-1],HTP1[2-3]'`
on 4 physical NPUs, or `--devices 'HTP0[0-1:0],HTP1[0-1:1]'` on 2 physical NPUs using virtual sessions 0 and 1).

## Numerical Precision and End-to-End Accuracy

By default, the Hexagon backend is tuned for higher NPU throughput and lower memory bandwidth while preserving strong
end-to-end accuracy across typical models. Specifically, batched matrix multiplications default to `W8A8` integer HMX
(`--hex-mm-select 3`), which dynamically quantizes activations into 8-bit (`uint8` x `int8`) blocks with a 2048-element
`K`-group scale (using HVX when `M <= 4`),
and internal `FP32` activation tensors within each HTP subgraph are automatically lowered in-place to `FP16`
(`--hex-oplower 1`). If a particular model or workload exhibits accuracy degradation (for example due to large activation
outliers or `FP16` residual overflow), try stepping down to higher-precision configurations in the following order:

1. `--hex-mm-select 4 --hex-oplower 1`: pure `W8A8` INT HMX everywhere + internal `FP16` lowering (maximum prefill speed)
2. `--hex-mm-select 3 --hex-oplower 1` (default): hybrid `W8A8` INT HMX (FP16 HMX on post-GLU / `GGML_PREC_F32` projections) + internal `FP16` lowering
3. `--hex-mm-select 3 --hex-oplower 0`: hybrid `W8A8` INT HMX + `FP32` intermediate activations
4. `--hex-mm-select 2 --hex-oplower 1`: `FP16` HMX everywhere + internal `FP16` lowering
5. `--hex-mm-select 2 --hex-oplower 0`: `FP16` HMX everywhere + `FP32` intermediate activations

## Environment variables

- `GGML_HEXAGON_DEVICES` (default: not set, defaults to HTP0 session)
  Controls which NPU devices and sessions to allocate. Configurable via `--devices` in `run.py`:
  - `N` (single integer): Allocates `N` virtual sessions named `HTP0`, `HTP1`, ..., `HTP<N-1>` on physical NPU 0.
  - `HTP<phys>:<virt>,...`: Comma-separated list of individual devices specifying physical and virtual index:
    - `HTP0:0,HTP0:1`: Two virtual sessions on physical NPU 0 (layer-split on single NPU).
    - `HTP0:0,HTP1:0`: One session on physical NPU 0 and one on physical NPU 1 (tensor-split across physical cores).
  - `HTP<name>[<phys_spec>]`: Device grouping syntax for row-split multi-device execution:
    - `HTP0[0-1]`: A single logical device `HTP0` that groups physical cores 0 and 1.
    - `HTP0[0-1],HTP1[2-3]`: Two layer-split devices across 4 physical NPUs (cores 0-1 and 2-3).
    - `HTP0[0-1:0],HTP1[0-1:1]`: Two layer-split devices across 2 physical NPUs using virtual sessions 0 and 1.

- `GGML_HEXAGON_NDEV` (deprecated)
  Replaced by `GGML_HEXAGON_DEVICES`. Controls the number of virtual sessions to allocate on physical NPU `0`.
  Allocates sessions named `HTP0`, `HTP1`, etc.

- `GGML_HEXAGON_NHVX=0`
  Controls the number of HVX hardware threads to use. The default is all (actual number varies depending on the hardware version).

- `GGML_HEXAGON_VTCM_SIZE=0`
  Overrides the VTCM size used by each session. Accepts `K`, `M` and `G` suffixes; a plain number is in MB.
  The default (0) uses the size the hardware reports. Values above the hardware size will fail to start the session.

- `GGML_HEXAGON_HOSTBUF=0` (default: 1, enabled)
  Controls host buffer (`HTP*-HOST`) allocation in shared FastRPC memory to avoid host-device tensor copies.
  CPU-assigned weights (input embeddings like `token_embd` and `per_layer_token_embd`, and tensors overridden with `-ot ...=CPU`)
  are placed in host buffers as well. On older drivers/FW, large models can run out of IOVA space when these are mapped.
  Pass `--no-host` to keep CPU-assigned weights in regular CPU memory (`-ot ...=CPU` alone is not sufficient).

- `GGML_HEXAGON_DMA64=0` (default: enabled on v81+)
  Disables 64-bit DMA for model weights. Set to `1` to enable it explicitly on a supported architecture.

- `GGML_HEXAGON_POWER_MODE=default`
  Controls the DCVS/HMX power mode requested from the HTP DSP for the session. Modes are listed
  from lowest to highest power. All modes except `burst` leave DCVS enabled and keep the HTP awake.

  - `low_power_saver`
  - `power_saver`
  - `high_power_saver`
  - `low_balanced`
  - `balanced`
  - `high_performance`
  - `sustained_high_performance`
  - `burst` (maximum clocks, disables DCVS; may thermal-throttle on sustained workloads)
  - `default` (currently aliases to `burst`)

  Unknown values are logged as a warning and fall back to `burst`.

  This must be set in the environment before the process initializes the backend registry, so
  there is no `llama-*` CLI flag for it. The `run.py` runner exposes it as `--hex-power-mode`.

  Examples:

      `GGML_HEXAGON_POWER_MODE=balanced llama-completion ...`
      `./scripts/snapdragon/run.py --hex-power-mode sustained_high_performance ...`


- `GGML_HEXAGON_VERBOSE=1`
  Enables verbose logging of Ops from the backend. Example output:

  ```
  ggml-hex: HTP0 graph-compute n_nodes 2
  ggml-hex: HTP0 matmul : blk.27.ffn_up.weight x ffn_norm-27 -> ffn_up-27 : 3072:8192 x 3072:1 -> 8192:1 : q4_0 x f32 -> f32 : HTP0 x HTP0 -> HTP0 : flags 0x1
  ggml-hex: HTP0 matmul : blk.27.ffn_gate.weight x ffn_norm-27 -> ffn_gate-27 : 3072:8192 x 3072:1 -> 8192:1 : q4_0 x f32 -> f32 : HTP0 x HTP0 -> HTP0 : flags 0x3
  ggml-hex: HTP0 graph-compute n_nodes 1
  ggml-hex: HTP0 matmul : blk.27.ffn_down.weight x ffn_gate_par-27 -> ffn_out-27 : 8192:3072 x 8192:1 -> 3072:1 : q4_0 x f32 -> f32 : HTP0 x HTP0 -> HTP0 : flags 0x0
  ggml-hex: HTP0 get-tensor result_output : data 0x7592487000 offset 0 size 513024
  ```

- `GGML_HEXAGON_PROFILE=1`
  Enables Op profiling (configurable via `--hex-profile` in `run.py`):

  - `1`: Basic profile with per-op `usecs` and `cycles` counters
  - `2`: Extended profile with per-op `usecs`, `cycles` and default PMU counter data
  - `0x1,...,0x8`: Extended profile with per-op `usecs`, `cycles` and custom PMU counter data

  The logging output can be saved to a file or piped directly into the post-processing script:

  ```bash
  ./scripts/snapdragon/run.py --target adb --hex-profile 1 -- llama-cli ... |& \
      ./scripts/snapdragon/ggml-hexagon-profile.py -
  ```

- `GGML_HEXAGON_OPFILTER=regex`
  Filters (disables) Ops matching the regex pattern (configurable via `--hex-opfilter` in `run.py`):

  ```bash
  # Disable Flash Attention on Hexagon (falls back to CPU or GPU)
  ./scripts/snapdragon/run.py --target adb --hex-opfilter "FLASH_ATTN_EXT" -- llama-cli ...

  # Disable ADD and SUB on Hexagon (fall back to CPU or GPU)
  ./scripts/snapdragon/run.py --target adb --hex-opfilter "ADD|SUB" -- llama-cli ...
  ```

- `GGML_HEXAGON_OPLOWER=N`
  Controls internal FP32-to-FP16 activation tensor lowering inside HTP opbatches (configurable via `--hex-oplower` in `run.py`):

  - `0`: Disabled - keep internal activations in FP32
  - `1`: Enabled (default) - lower internal `FP32` activation tensors across the opbatch to `FP16` while respecting `GGML_PREC_F32` hints

- `GGML_HEXAGON_MM_SELECT=N`
  Selects the matrix multiplication engine on HTP (configurable via `--hex-mm-select` in `run.py`):

  - `0`: Disabled (falls back to CPU or GPU)
  - `1`: HVX vector kernels only
  - `2`: FP16 HMX matrix engine (`M > 4`) with HVX decode (`M <= 4`)
  - `3`: Hybrid INT HMX `W8A8` (`uint8` activations x `int8` weights) with FP16 HMX fallback on post-GLU / `GGML_PREC_F32` projections and HVX decode (`M <= 4`) (default; automatically defaults to 2 on multi-session v73 hardware unless overridden)
  - `4`: Pure INT HMX `W8A8` everywhere (`M > 4`) with HVX decode (`M <= 4`)

- `GGML_HEXAGON_OPPOLL=N`
  Controls host polling while waiting for HTP opbatch completion (configurable via `--hex-oppoll` in `run.py`):

  - `0`: Blocking wait (lowest host CPU usage)
  - `1`: Full polling (keeps the host CPU awake for minimum wakeup latency; best for peak benchmarking and profiling)
  - `> 1`: Hybrid polling budget in milliseconds - polls for up to `N` ms per opbatch before falling back to a blocking wait (default: `50` when supported by the FastRPC driver, `0` otherwise)

  The default (`50`) is tuned for general performance and thermal/power balance (covers decode batches while letting the CPU sleep during longer prefills). For benchmarking, consider more aggressive settings like `10`-`20` or `1` for full polling.
