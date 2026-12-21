# Architecture

How brotensor is put together: one tensor type, a runtime dispatch layer, and four backends behind a single vtable, the three GPU backends sharing one kernel source and one op layer.

## One tensor, runtime tags

A `brotensor::Tensor` is a row-major `(rows, cols)` buffer carrying two runtime tags:

- `Device device`: `CPU`, `CUDA`, `Metal`, or `VULKAN` (plus a card index), indicating where the storage lives.
- `Dtype dtype`: what the elements are.

There is **no separate host/device tensor type**. Storage is a single opaque `void* data` allocated through the owning backend's allocator vtable. Rank-1 tensors are `(N, 1)`; higher-rank layouts (NCHW images, `(T*B, H)` sequences, packed heads) are flattened into the two dims by each op's documented shape contract.

Backend code treats `data` as whatever its runtime needs: the CUDA backend reads it as a raw device pointer; the Metal backend resolves it to its `MTLBuffer` via `metal_interop.h`. Host code never touches GPU storage directly; it goes through `from_host` / `to` / `copy_to_host` / `to_host_vector`.

## Dtypes

`Dtype` is `FP32 / FP16 / BF16 / FP8_E4M3 / FP8_E5M2 / INT8 / INT32 / F64` plus the opaque GGUF block-quant carriers (`Q4_0 ... Q8_K`).

- **FP32 / FP16 / BF16** are the arithmetic dtypes ops dispatch on. BF16 is GPU-only; FP16/BF16 are stored as `uint16_t` bit patterns on the host.
- **FP8_E4M3 / FP8_E5M2 / INT8 / INT32 / F64** are storage carriers: `FP8_E4M3`, `FP8_E5M2`, and `INT8` back weight-only quantized matmul/conv (W8A16 / row-quantized) and byte masks, `INT32` carries device-resident index/offset buffers (e.g. `cu_seqlens`, pool indices), and `F64` carries double-precision buffers for downstream kernels launched through `kernel_interop.h` (`device_has_float64`). No op dispatches on them.
- **GGUF quant dtypes** (`Q4_0 ... Q8_K`) are non-element-addressable block carriers (32-element legacy blocks or 256-element K-quant superblocks) consumed only by the GGUF dequant / fused-matmul ops.

Element/block sizing goes through `dtype_size_bytes` / `dtype_block_size` / `dtype_block_bytes` / `dtype_storage_bytes` / `dtype_is_quant`. Quant dtypes return 0 from `dtype_size_bytes`; use `dtype_storage_bytes` for buffer sizes.

GPU ops select their FP32 / FP16 / BF16 (/ INT8) path internally from `Tensor::dtype`. There are no per-dtype public entry points (the few `*_int8w_fp16` / `*_q4k_fp16` names are distinct ops with different operand contracts, not dtype overloads).

## Dispatch

Every public op in `<brotensor/ops.h>` is a thin wrapper that:

1. Resolves the op's device from the first **committed** operand (`data != nullptr`).
2. Verifies every other committed operand agrees (a device mismatch throws).
3. Treats an **uncommitted** output (`data == nullptr`, e.g. a default-constructed `Tensor`) as a wildcard: it is skipped by the check, then pinned to the resolved device before the backend impl allocates it.
4. Calls that backend's function pointer from its `OpsVTable`. A null slot means the backend does not implement the op, so the wrapper throws `"brotensor: <op>: not implemented on <device>"`.

A backend is an `OpsVTable` (op function pointers) plus an `AllocVTable` (alloc/free/copy), registered at runtime:

- **CPU** self-registers from a static-init object (`src/cpu/register.cpp`), so CPU tensors work without calling `init()`.
- **CUDA / Metal / Vulkan** are probed and registered inside `brotensor::init()`, if compiled in and a device is present.

### The op table is one X-macro

`include/brotensor/detail/op_table.h` defines `BROTENSOR_FOR_EACH_OP`, the single canonical op list. It expands into the `OpsVTable` struct, the public wrappers in `src/ops.cpp`, and each backend's registration table, keeping the public surface and every backend in sync by construction. Adding an op means adding one row there (see [Extending](#extending)).

### Op signatures mirror across backends

The vtable slot signature *is* the public signature: same argument order, same shape contracts, same accumulation semantics on every backend. The convention for backward ops: the caller zeros parameter gradients (`dW`, `dB`); the op **accumulates** into them. Activation/input gradients (`dX`) are overwritten. Per-op headers document any deviation.

## Backends

- **CPU**: scalar FP32, always compiled. It implements the full FP32 surface, forward and backward (including diffusion samplers, flash attention, audio, vision, LSTM, and StyleGAN primitives). It is the simple, autovectorize-friendly reference that parity tests measure GPU backends against. By design it leaves the FP16 / BF16 / INT8-W8A16 / GGUF-quant slots null.
- **CUDA** (`BROTENSOR_WITH_CUDA=ON`), **Metal** (`BROTENSOR_WITH_METAL=ON`), and **Vulkan** (`BROTENSOR_WITH_VULKAN=ON`) share one GPU layer, described below. Each adds the FP16 / BF16 / INT8-W8A16 / FP8 / GGUF-quant paths and fills all GPU-applicable op-table slots (308 of 310); `mse_scalar` and `softmax_xent_segment` take raw host pointers and always run on the CPU.

Downstream libraries and apps can also compile and launch their own Brass MIR (or raw SPIR-V / PTX / MSL) kernels in pure C++20 via `<brotensor/kernel_interop.h>` without enabling CUDA, Objective-C++, or `glslc`.

LoRA (`ops/lora.h`, header-only) is not a vtable entry but a composition of public ops, so it runs on any backend.

## The GPU layer

Every GPU kernel is a Brass MIR builder in `src/kernels/` (`mir_*.{h,cpp}`). `mir_key.h` names a kernel (`MirKey`: a `MirKind` plus op code, dtypes, lanes, flags and an aux word) and `mir_build.cpp` is the one table that builds a key's `brass::Function`; each backend lowers it to its target and caches the result (`cu_mir_cache` → PTX, `mtl_mir_cache` → MSL, `vk_mir_cache` → SPIR-V; compiled code also lands in the persistent `jit::KernelDiskCache`). `kernels/op_codes.h` holds the op codes, epilogues and activations the kernels and their dispatchers share.

The ops are written once, in `src/gpu/`, over four backend services each backend registers at `init()`:

- `gpu::launch` (`launch.h`): records one MIR kernel launch on the device's stream; `gpu::caps` reports the device's subgroup widths, resident workgroups, and shared memory for tile planning.
- `gpu::gemm`: the backend's GEMM (CUDA tensor-core MMA, Metal simdgroup matrix, Vulkan cooperative matrix, each with SIMT and skinny/GEMV forms).
- `gpu::flash` / `gpu::flash_backward` (`attention.h`): the backend's flash attention. The backward kernels themselves are shared (`flash_bwd_kernels.cpp`: cooperative matrix for 16-bit heads up to 128, FMA otherwise); each backend picks which its device runs.
- `gpu::conv2d` (`conv.h`): the backend's convolution entry, which hands most problems to the shared implicit GEMMs (`conv_igemm.cpp`, cooperative matrix and SIMT) and keeps its own fast paths (CUDA's FP32 and INT8-weight kernels, pointwise GEMMs).

`gpu::fill_vtable` (`src/gpu/ops.cpp`) fills the GPU op table from the shared ops; a backend registers its own entry first for the few slots it has a tuned kernel for, and the fill leaves those alone. A backend directory (`src/cuda/`, `src/metal/`, `src/vulkan/`) therefore holds its runtime (device, allocator, streams, kernel cache, launcher) and its entries: GEMM, flash attention forward, the convolution and quantized-linear fast paths, and the kernels that need its hardware (CUDA's hand-tiled MMA GEMMs and fused attention, Metal's simdgroup GEMMs).

## Default device and scopes

`default_device()` picks the best available backend (CUDA > Metal > Vulkan > CPU). The no-suffix factories (`Tensor::zeros`, `empty`, `from_host`) allocate there; `*_on` variants pin to an explicit device. Override the default:

- globally with `set_default_device(Device)`,
- per-scope with `DeviceScope` (RAII),
- per-process with the `BROTENSOR_DEFAULT_DEVICE` env var (`cpu` / `cuda` / `metal` / `vulkan` or `vk`, optionally `:N`).

`compute_dtype()` is the dtype a model loader should upload weights at for the current default device: FP32 on CPU, FP16 on a GPU.

## Streams and synchronization

CUDA hot ops launch asynchronously on the current stream. Vulkan records ops into a command buffer submitted when full, on a host read, or on `flush()` (`vulkan.h`). Metal batches command buffers and submits asynchronously (see `metal_interop.h` for `submit` / `flush` and the custom-kernel interop surface). `sync(Device)` / `sync_all()` drain pending work; call one before reading GPU results back to the host. They are no-ops on CPU.

## Error handling

Backend impls throw plain `std::runtime_error` with a `"brotensor: <op>: <reason>"` message for precondition and dispatch failures. CUDA calls are wrapped with `BROTENSOR_CUDA_CHECK(expr)`. Negative dimensions are rejected at allocation; `resize()` on a non-owning `view()` throws rather than silently severing the view.

## Build internals

Static libraries plus one interface target:

| Target | Role |
|---|---|
| `brotensor_core` | Tensor, dispatcher, runtime, safetensors/GGUF loaders |
| `brotensor_cpu` | CPU backend (always built) |
| `brotensor_cuda` | CUDA backend (`BROTENSOR_WITH_CUDA=ON`) |
| `brotensor_metal` | Metal backend (`BROTENSOR_WITH_METAL=ON`) |
| `brotensor_vulkan` | Vulkan backend (`BROTENSOR_WITH_VULKAN=ON`) |
| `brotensor::brotensor` | INTERFACE target consumers link |
| `brotensor_api` | Bronze JS bindings (always built; `include/brotensor/api.h`) |

The interface target **whole-archives** the backend libraries so their self-registration translation units survive the link; do not link the backend libs directly.

`BROTENSOR_WITH_CUDA`, `_METAL`, and `_VULKAN` are options (all default OFF); CUDA uses a pure-C++ driver loader + Brass PTX (no `nvcc` required) and can sit beside Vulkan, while Metal is macOS-only. Per-backend preprocessor defines: `BROTENSOR_HAS_CUDA`, `BROTENSOR_HAS_METAL`, `BROTENSOR_HAS_VULKAN`, with `BROTENSOR_HAS_GPU` as the umbrella. Most code never needs them because the unified `Tensor` and op surface compile identically regardless of backend; use the defines only to gate a path that genuinely needs a GPU present, and prefer `BROTENSOR_HAS_GPU` unless you need backend identity.

`BROTENSOR_TESTS` (default ON when built standalone) enables the test suite. `BROTENSOR_INSTALL` (default ON when top-level) generates install targets.

## Extending

**Adding a new op:**

1. Declare it in the matching `include/brotensor/ops/<category>.h` (the umbrella `ops.h` re-includes every category header; do not add declarations to `ops.h` directly).
2. Add one row to `BROTENSOR_FOR_EACH_OP` in `include/brotensor/detail/op_table.h`.
3. Implement CPU in `src/cpu/`. For the GPU, write the kernel as a Brass MIR builder in `src/kernels/mir_*.{h,cpp}`, give it a `MirKind` in `mir_key.h` and a case in `mir_build.cpp`, and write the op once in `src/gpu/` over `gpu::launch`. Match the shape contract across all backends.
4. Register the slot in `src/cpu/register.cpp` and in a `src/gpu/` fill function (`gpu::fill_vtable`). Only an op with a backend-specific tuned kernel registers in that backend's `register` file.
5. List any new source file under that backend's target in `CMakeLists.txt`, and add a test (parity test if the op exists on CPU and GPU).

FP32 ops should land on CPU too as the parity reference. FP16/BF16/INT8/GGUF-quant variants are GPU-only by design.

**Adding a new dtype path:** extend `Dtype`, update `dtype_size_bytes` (and `dtype_block_size` / `dtype_block_bytes` for a block-quant carrier), and add the path inside the relevant GPU op kernel. Don't add per-dtype public entry points.

**ABI:** downstream siblings vendor brotensor via `add_subdirectory` and build it from source alongside their own code, so a change here reaches every consumer as soon as they update their checkout. Don't break the public ABI casually.
