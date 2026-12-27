# AMD Radeon (HIP) build

**Experimental.** The Qwen4 and Flash Next engines compile and link for AMD. Qwen4-35B-A3B at `AD-IQ2_XS` and `AD-IQ3_S` have run short tests on an RX 6700 XT under Windows. Everything else is untested.

`native-v2` derives from [Strata](https://github.com/Niko1221/Strata) v0.2.24, which supports AMD through HIP. The kernels here kept their AMD code paths. This build restores the parts that were missing around them:

| Part | Location |
| --- | --- |
| `WIZZA_ENABLE_HIP` option | `native-v2/engine/CMakeLists.txt`, `cmake/hip_backend.cmake` |
| CUDA names mapped to HIP | `native-v2/engine/include/wizza/hip_compat/` |
| AMD-only kernels | `src/kernels/hip/`, `src/prefill/{moe_f16_kq,moe_p1a,wmma_gemm}.cu` |
| Card listing and self-test | `wizza-device` |

The option is off by default. NVIDIA builds use the same sources and flags as before.

## Build on Windows

Install Visual Studio 2022 Build Tools with the C++ workload, CMake, Ninja and Python 3.10+. Then, from the repository folder:

```bat
native-v2\build-amd.cmd
```

This targets `gfx1031` (RX 6700 XT). For another card, set `HIP_ARCHS` first, for example `set HIP_ARCHS=gfx1100` for an RX 7900. The engine goes to `bin\amd`, beside any NVIDIA engine.

AMD's HIP SDK installer does not include BLAS kernels for `gfx1031`. The script uses AMD's ROCm wheels instead.

## Build on Linux

With ROCm 7, hipBLAS, rocBLAS, CMake 3.24+ and Ninja installed:

```bash
cmake -S native-v2/engine -B native-v2/build-amd -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DWIZZA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1031 -DWIZZA_GEOMETRY=q4_lite
cmake --build native-v2/build-amd --target wizza wizza-device
```

## Check the card

```bat
call bin\amd\env.cmd
bin\amd\wizza-device.exe --list-devices
bin\amd\wizza-device.exe --selftest
```

An integrated Radeon can be device 0. Set `HIP_VISIBLE_DEVICES` to the number of the card you want.

## First model run (Windows)

`start-amd.cmd` starts the server with the AMD engine and a 32K context. It needs both shards of a Qwen4-35B-A3B GGUF in one folder:

```bat
start-amd.cmd models\qwen4-35b-a3b-iq2-xs-atomic
```

Drafting uses the model's own MTP layer and is on when the GGUF has one. Turn it off with `start-amd.cmd nomtp`.

`AD-IQ3_S` has a larger Q8_0 draft layer. With it, the first reply crashed. Start `AD-IQ2_XS` once first, and `AD-IQ3_S` then uses its draft layer. `WIZZA_AMD_DRAFT_FROM` picks a model folder, or `own` for the model's own layer. On Windows, a model file over 40% of RAM also gets 1,536 MiB of locked-memory headroom (`WIZZA_PIN_RESERVE_MIB`). Without that, the engine stopped with "cannot create the refill stream". `AD-IQ3_S` wrote SQL at about 52 tok/s without drafting and 75.7 tok/s with it (single runs). The cause of the first crash is not confirmed.

`WIZZA.cmd` also starts the AMD engine when `bin\amd` holds one and no NVIDIA driver is installed. Set `WIZZA_BACKEND=cuda` to prevent that, or `WIZZA_BACKEND=hip` to choose AMD on a PC with both.

## Results

RX 6700 XT 12 GB, 32 GB RAM, Windows, `AD-IQ2_XS`, 32K context, 2026-12-26.

| Test | Drafting off | MTP drafting |
| --- | --- | --- |
| Coding prompt, run 1 | 55.6 tok/s | 86.1 tok/s |
| Coding prompt, run 2 | 59.2 tok/s | 96.2 tok/s |
| Drafts accepted | n/a | 2,560 of 3,263 |
| Experts in VRAM | 6,689 of 10,240 | 5,954 of 10,240 |

A 3,468-token prompt was read at 684 tok/s without drafting. The generated code passed its own tests and 5,000 random comparisons in all four runs. This is one prompt on one card, not a benchmark suite.

Settings are in `server/wizza_amd.py`.

## Known gaps

- AutoTune does not run on AMD. The engine uses its own defaults for each architecture.
- Telemetry reads the driver's ADL library on Windows and sysfs on Linux. PCIe traffic is not reported.
- `rtx_tune.cpp` skips cards without "RTX" in their name. AMD uses the default kernel layouts.
- DFlash2 for Qwen4 is untested on AMD. Strata does not offer that combination and uses MTP drafting.
- The Muse and Mistral workers are separate CUDA builds and are not covered.
- RX 6000 with several requests at once: Strata reports a rare "AQL packet is malformed" stop on the RX 6700 XT, avoided with `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0`.
- Strata's RX 6000 work after v0.2.24 is not included.
