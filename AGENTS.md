# brotensor — Agent Instructions

`brotensor` is the shared C++20 tensor and op library for the `bro` ecosystem (`brolm`, `brodiffusion`, `brosoundml`, `brovisionml`, `broimage`, `bro`). Everything lives in flat namespace `brotensor::` with a single unified `Tensor` carrying runtime `Device` (`CPU`, `CUDA`, `Metal`, `VULKAN`) and `Dtype` tags.

## Build & Test

```bash
# CPU-only (Ninja)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 4

# CPU + Vulkan (AMD / cross-vendor Vulkan 1.2+, 0 GLSL shaders)
cmake -S . -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON && cmake --build build_vk -j 4

# CPU + CUDA (NVIDIA; zero nvcc / CUDA Toolkit needed — pure C++ driver loader + Brass PTX)
cmake -S . -B build_cu -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_CUDA=ON && cmake --build build_cu -j 4

# CPU + Metal (macOS; zero raw MSL / MPSGraph — Brass MSL)
cmake -S . -B build_mtl -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_METAL=ON && cmake --build build_mtl -j 4

# Windows (Visual Studio multi-config; do not use MinGW)
cmake -S . -B build && cmake --build build --config Release

# Run tests (GPU parity tests skip cleanly without a GPU)
ctest --test-dir build -C Release --output-on-failure
```

## CMake Options & Targets

- **Options:** `BROTENSOR_WITH_CUDA` (OFF), `BROTENSOR_WITH_METAL` (OFF), `BROTENSOR_WITH_VULKAN` (OFF), `BROTENSOR_ENABLE_API` (ON, builds `brotensor_api` Bronze JS bindings), `BROTENSOR_TESTS` (ON when standalone), `BROTENSOR_BENCHMARKS` (OFF), `BROTENSOR_COVERAGE` (OFF). (`BROTENSOR_WITH_HIP` is a configure error.)
- **Targets:** `brotensor_core`, `brotensor_cpu`, optional `brotensor_cuda`/`brotensor_metal`/`brotensor_vulkan`, `brotensor::brotensor` (interface target that whole-archives backends so static registration survives linking), and `brotensor_api`.
- **Defines:** `BROTENSOR_HAS_CUDA`, `BROTENSOR_HAS_METAL`, `BROTENSOR_HAS_VULKAN`, umbrella `BROTENSOR_HAS_GPU`.

## Architecture & Directory Map

- `include/brotensor/`: `tensor.h` (`Tensor`, `Device`, `Dtype` incl. `FP8_E4M3` & GGUF quants), `ops.h` + `ops/*.h` (incl. `ops/fused.h`), `runtime.h`, `safetensors.h`, `gguf.h`, `json.h`, `cuda_graph.h`, `kernel_interop.h`, `vulkan.h`, `metal_interop.h`, `profile.h`, `trace.h`/`trace_*.h`, `kernel_cache.h`, `multi_gpu.h`, `backward_verify.h`, `api.h`, `detail/{op_table.h,dispatch.h,string_hash.h,cpu/}`.
- `src/`: `tensor.cpp`, `dispatch.cpp`, `init.cpp`, `ops.cpp`, `safetensors.cpp`, `gguf.cpp`, `cpu/` (always-built scalar FP32 reference), `kernels/mir_*.{h,cpp}` (single-source Brass MIR GPU kernel builders shared across Vulkan SPIR-V, CUDA PTX, and Metal MSL; `mir_key.h` is the one `MirKey`/`MirKind` and `mir_build.cpp` the one builder table every backend compiles from), `kernels/op_codes.h` (op codes shared by kernels and dispatchers), `gpu/` (ops written once for every GPU backend over `gpu::launch` / `gpu::gemm` / `gpu::flash` / `gpu::conv2d`, which each backend implements and registers; also the shared implicit-GEMM convolutions and flash-attention backward kernels), `jit/` (trace JIT + disk cache), `cuda/` / `metal/` / `vulkan/` (each backend's runtime plus its entries for the kernels it tunes; `.cpp` / `.mm` only, zero `.cu`, raw `.metal` or GLSL), `api/` (`brotensor_api`). See [architecture.md](docs/architecture.md#the-gpu-layer).
- `docs/`: [api.md](docs/api.md), [architecture.md](docs/architecture.md), [op-coverage.md](docs/op-coverage.md), [testing.md](docs/testing.md), [vulkan.md](docs/vulkan.md).

## Key Rules & Invariants

- **Single-source Brass MIR GPU kernels:** Author GPU kernels once in `src/kernels/mir_*.{h,cpp}` using `brass::codegen::KernelBuilder`; never add `.cu`, raw `.metal`, or `.glsl` shaders.
- **One canonical op table:** Add new ops to the matching `include/brotensor/ops/<category>.h` and `BROTENSOR_FOR_EACH_OP` in `include/brotensor/detail/op_table.h`, then register in `src/cpu/register.cpp` and, for the GPU, once in a `src/gpu/` fill function (`gpu::fill_vtable`); an op with a backend-specific tuned path registers in that backend's `register` file instead.
- **CPU is FP32-only:** Implement the full FP32 forward+backward surface on CPU as the parity reference; leave FP16/BF16/FP8/INT8-W8A16/GGUF-quant slots null on CPU.
- **Numerically stable reductions:** Always compute variance in two passes (sum of squared deviations from the mean), never one-pass `E[x^2] - E[x]^2` (`tests/test_layernorm_stability.cpp`).
- **No hot-path mutexes:** Keep dispatch, kernel launch, and stream recording free of global mutex contention; use lock-free/per-stream structures on hot paths.
- **Explicit sync & teardown:** GPU ops are asynchronous (`sync(dev)` / `sync_all()` before host readback). Call `brotensor::shutdown()` before process exit.
- **Error format & size limits:** Throw `std::runtime_error("brotensor: <op>: <reason>")`; keep source files under 1,000 lines.
