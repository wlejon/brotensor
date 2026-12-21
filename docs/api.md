# API reference

Portable public headers:

| Header | Contents |
|---|---|
| `<brotensor/tensor.h>` | `Tensor`, `Dtype`, `Device`, factories, migration, host accessors, dtype + bit-conversion helpers |
| `<brotensor/runtime.h>` | `init()` / `shutdown()`, device policy, `compute_dtype()`, `SideStream`, device memory, `sync` / `idle` |
| `<brotensor/ops.h>` | Device-neutral op surface, an umbrella over `<brotensor/ops/>` (incl. `ops/fused.h`, `ops/moe.h`; see [op-coverage.md](op-coverage.md)) |
| `<brotensor/kernel_interop.h>` | Zero-copy tensor buffer views (`TensorBufferView`), byte H2D/D2H helpers, `device_has_float64()`, and stream-ordered kernel dispatch (`dispatch_spirv`, `dispatch_ptx`, `dispatch_msl`) |
| `<brotensor/safetensors.h>` | safetensors reader + writer |
| `<brotensor/gguf.h>` | GGUF reader |
| `<brotensor/json.h>` | Lightweight JSON parser used by loaders and siblings |
| `<brotensor/profile.h>` | GPU timeline / per-op profiler (`profile_begin` / `profile_end`) |
| `<brotensor/trace.h>` / `<brotensor/trace_autodiff.h>` | Trace JIT recording, graph IR, autodiff, and fused execution (`begin_trace` / `end_trace`) |
| `<brotensor/kernel_cache.h>` | Persistent on-disk SPIR-V / PTX compiled kernel cache (`KernelDiskCache`) |
| `<brotensor/multi_gpu.h>` | Multi-GPU device partitioning and collective helpers |
| `<brotensor/backward_verify.h>` | Numerical gradient / backward verification helpers |
| `<brotensor/api.h>` | `brotensor_api` Bronze JS bindings registration entry point |

Backend-specific extension headers:

| Header | Contents |
|---|---|
| `<brotensor/cuda_graph.h>` | Device-neutral graph capture / replay (`CudaGraph`, `CudaGraphCapture`) on CUDA / Vulkan; gate on `graph_capture_available(Device)` |
| `<brotensor/vulkan.h>` | Vulkan batching control, `VulkanGraph`, stats, `device_info`; gate on `BROTENSOR_HAS_VULKAN` ([vulkan.md](vulkan.md)) |
| `<brotensor/metal_interop.h>` | Legacy Metal custom-kernel surface for Obj-C++ / `.mm` consumers only (pure C++20 code should use `<brotensor/kernel_interop.h>`) |

All preconditions and dispatch failures throw `std::runtime_error` with a `"brotensor: <op>: <reason>"` message.

## Tensor

A row-major `(rows, cols)` buffer with runtime `Dtype` + `Device` tags. Copyable (device-aware deep copy) and movable. Rank-1 data is `(N, 1)`; higher-rank layouts are flattened per each op's shape contract.

```cpp
enum class DeviceType { CPU, CUDA, Metal, VULKAN };
struct Device { DeviceType type; int index; };   // Device::cuda(i), ::metal(i), ::vulkan(i), ...
enum class Dtype  { FP32, FP16, INT8, INT32, BF16, F64, FP8_E4M3, FP8_E5M2,
                    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,        // GGUF legacy blocks
                    Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K };       // GGUF K-quant superblocks
```

### Factories

| Factory | Meaning |
|---|---|
| `Tensor::zeros(r, c, dt = FP32)` / `Tensor::empty(r, c, dt = FP32)` | Allocate on the **default device**. `zeros` zero-fills; `empty` leaves contents **undefined**. |
| `Tensor::zeros_on(dev, r, c, dt)` / `Tensor::empty_on(dev, r, c, dt)` | Same, pinned to an explicit device. |
| `Tensor::from_host(ptr, r, c)` (+ `_fp16` / `_bf16` / `_int8` variants) | Copy a host buffer to a new tensor on the default device. FP16/BF16 take `uint16_t` bit patterns, INT8 takes `int8_t`. |
| `Tensor::from_host_on(dev, ptr, r, c)` (+ `_fp16_on` / `_bf16_on` / `_int8_on`) | Same, pinned to an explicit device. |
| `Tensor::from_raw_bytes_on(dev, src, r, c, dt, nbytes)` | Dtype-agnostic byte-level bootstrap. Copies raw bytes rather than interpreting elements, so unlike `from_host*` it works for **any** dtype including the opaque GGUF block-quant carriers. `nbytes` must equal `dtype_storage_bytes(dt, r*c)`. |
| `Tensor::mat(r, c)` / `Tensor::vec(n)` | Zero-filled FP32 **host (CPU)** tensors. Build parameters on the host, then migrate with `to()`. |
| `Tensor::view(dev, ptr, r, c, dt)` | Non-owning view over an existing backend-resident pointer. `resize()` on a view throws. |

### Migration and readback

| Member | Meaning |
|---|---|
| `t.to(device)` | Returns a copy migrated to another backend; the source is unchanged. |
| `t.clone()` | Device-preserving deep copy. |
| `t.to_host_vector()` (+ `_fp16` / `_bf16`) | Read back to a `std::vector` (`float` / `uint16_t` bits). |
| `t.copy_to_host(dst)` (+ `_fp16` / `_bf16`) | Read back into a caller-owned buffer. |
| `t.zero()` | memset the buffer to zero over `bytes()`. |
| `t.resize(r, c, dt)` | Reshape in place; contents **undefined** afterwards (call `zero()` if needed), device preserved. Throws on a negative dimension or a non-owning view. |

`resize()` reuses storage whenever the requested shape fits the existing allocation (capacity is the high-water mark of the tensor's past sizes) and reallocates only when growing past it. It is a no-op when the shape and dtype already match. A scratch buffer cycling through shapes stabilizes at its largest size instead of reallocating every call, **and its device pointer stays stable**, making a tensor reusable across a graph-captured op sequence.

Call `sync(device)` / `sync_all()` before reading GPU results back to the host, because GPU ops are asynchronous.

CPU-resident tensors also expose direct host accessors (`host_f32_mut()`, `at()`, `operator[]`, and others; see `tensor.h`).

### Dtype helpers

Free functions for sizing a buffer without special-casing the quant carriers:

| Helper | Meaning |
|---|---|
| `dtype_size_bytes(dt)` | Bytes per element. **Returns 0 for the block-quant dtypes**, which are not element-addressable. |
| `dtype_block_size(dt)` | Elements per block (32 for the legacy quants, 256 for the K-quants, 1 otherwise). |
| `dtype_block_bytes(dt)` | Encoded bytes per block. |
| `dtype_storage_bytes(dt, n)` | Bytes needed for `n` elements. **Use this for buffer sizes**; it works for quant and non-quant dtypes alike. |
| `dtype_is_quant(dt)` | Whether `dt` is a GGUF block-quant carrier. |
| `device_name(dev)` | Backend kind as a string (`"CPU"` / `"CUDA"` / `"Metal"` / `"vulkan"`, `":N"` suffixed past card 0). |

### Bit-conversion helpers

`fp32_to_fp16_bits`, `fp16_bits_to_fp32`, `fp32_to_bf16_bits`, `bf16_bits_to_fp32`: pure-CPU scalar conversions between FP32 and half/bfloat bit patterns, for tests and small host-side preprocessing.

## Runtime

| Function | Meaning |
|---|---|
| `init()` | Idempotent. Probes and registers the CUDA / Metal / Vulkan backends. CPU is always registered (static-init), so CPU-only code works without calling it. |
| `shutdown()` | Joins the CPU backend's worker threads. Idempotent, and safe even if `init()` was never called. **Call before returning from `main()`** (see below). |
| `default_device()` | Where no-suffix factories allocate. Best available: CUDA > Metal > Vulkan > CPU. |
| `set_default_device(dev)` | Global override. Also overridable per-process via `BROTENSOR_DEFAULT_DEVICE` (`cpu` / `cuda` / `metal` / `vulkan` / `vk`, optionally `:N`). |
| `DeviceScope scope(dev)` | RAII per-scope default-device override. |
| `compute_dtype()` / `compute_dtype(dev)` | Dtype a model loader should upload weights at: FP32 on CPU, FP16 on a GPU. |
| `available_devices()` / `is_available(dev)` | Backends registered in this binary at runtime. |
| `cuda_device_count()` / `vulkan_device_count()` | Number of probed CUDA or Vulkan devices. |
| `sync(dev)` / `sync_all()` | Drain pending backend work (no-op on CPU). |
| `idle(dev)` | Non-blocking poll: true when queued work on `dev`'s current stream has finished (always true on CPU). |
| `SideStream scope(dev)` | RAII per-thread low-priority CUDA stream so background GPU work does not stall other threads (no-op on CPU/Metal/Vulkan). |
| `device_mem_info(dev, free, total)` | Device-wide free/total bytes. Returns `false` (outputs untouched) when the backend cannot report; CPU always returns `false`. |
| `memory_stats(dev)` / `reset_peak_memory_stats(dev)` | Live brotensor allocation telemetry (`live_bytes`, `peak_bytes`, `live_count`, `total_allocs`). |
| `device_mem_trim(dev, keep_bytes = 0)` | Return the allocator's cached-but-unused memory to the driver, keeping at most `keep_bytes`. Syncs the device first so stream-ordered frees are reclaimable. |
| `device_product_name(dev)` | Card's human-readable name (e.g. `"NVIDIA GeForce RTX 4090"`), distinct from `device_name()`. `""` if unavailable. |

**Shutdown.** Without `shutdown()`, the CPU worker threads live until the thread pool's Meyers-singleton destructor runs during static destruction, after the OS has suspended other threads. A suspended worker holding a global lock (such as the Debug CRT's iterator-checking mutex) can deadlock exit-time destructors. Call `shutdown()` before returning from `main()` for deterministic teardown.

**Trimming.** Call `device_mem_trim` between pipeline phases with very different scratch shapes: cached blocks count against device residency, and on Windows (WDDM) sustained near-full commit causes the OS to demote large resident allocations to shared memory, turning weight reads into PCIe traffic.

## Profiling (`<brotensor/profile.h>`)

`profile_begin()` / `profile_end(iterations)` bracket a region on the CUDA backend and return a text report of where its GPU time went, per iteration:

- **GPU timeline.** The span from the first op's start to the last op's end, the time the GPU was busy, and its idle time split into short gaps (under 20 µs: launch latency, the host issuing work no faster than the GPU retires it) and longer ones (host work, syncs, copies the host waited on).
- **Host.** The submit span, the number of kernel launches, and the time each spent in the driver. A GPU span that tracks the host span means the region is bound by the host.
- **Per op** (kernels by name, plus memcpy and memset by direction): calls, time, share of busy time, the GPU idle time just before it ran (launch-bound ops collect gaps), **fill** (the blocks it launched over the GPU's resident-block slots, per wave, from the driver's occupancy calculator: under 100% leaves SMs idle), and achieved TFLOP/s and GB/s with their share of the device's peak, for ops that report their work. GB/s counts the bytes an op must move; past 100% of DRAM peak, they came from L2.

Times are CUPTI activity records, stamped by the GPU, so the profiler adds nothing to the streams and a host-bound region is measured as it runs; tagging each launch costs the host about 0.2 µs. CUPTI loads at run time: `BROTENSOR_CUPTI` names the library, otherwise the newest under `$CUDA_PATH/extras/CUPTI/lib64` (or `/usr/local/cuda` on Linux) is used, and without one the report says so. Peaks come from the device's clocks, memory bus and SM architecture; the tensor peak is the dense FP16/BF16-in, FP32-accumulate `mma.sync` rate, which GeForce parts run at half the rate of their workstation siblings.

Vulkan and Metal report the same span, gaps and per-op table, with the GPU time of every command but without the fill, work and peak columns. On Vulkan each device's stream brackets the commands it records with two timestamp queries, named after the pipeline's shader; a graph launch is a single `graph replay` row, since its recorded command buffers carry no queries of the session (`BROTENSOR_GRAPHS=0` turns capture off, so a step runs and is timed op by op). On Metal each op's compute or blit pass carries timestamp counter samples at its start and end, and GPU ticks map to nanoseconds against the host clock over the session. A build with several GPU backends reports a section for each device that ran work.

An op reports its work with `detail::cuda::prof::work(flops, bytes, tensor_cores)` (or `gemm_work` for a GEMM shape) just before its launch (`src/cuda/cuda_profile.h`). The FP32 implicit-GEMM convs (SIMT and tensor-core) and their split-K fold, the SIMT GEMM / GEMV paths, the tensor-core GEMMs (batched, strided, split-K, NN), unary and binary elementwise ops, and row / column norms do; other kernels show time and fill only.

## safetensors (`<brotensor/safetensors.h>`)

mmap'd zero-copy reader plus a writer. Namespace `brotensor::safetensors`.

- `File`: opens and mmaps a `.safetensors` file, parses the JSON header, exposes tensors by name as `TensorView`s (name, dtype, shape, raw byte span).
- Upload helpers (view → device `Tensor`). All require an F32 / F16 / BF16 source view; brotensor is 2D-only, so the caller flattens higher-rank weights to the `(rows, cols)` layout the consuming op expects:
  - `upload(view, rows, cols, dst)`: **dtype-preserving** (`dst` gets the brotensor dtype matching the view, zero conversion: BF16 → BF16, F16 → FP16).
  - `upload_fp16(view, rows, cols, dst)`: always FP16, converting host-side from F32 if needed.
  - `upload_as(view, rows, cols, want, dst)`: converts host-side to an **explicit** arithmetic dtype (e.g. running Flux in BF16 on an FP16 pipeline).
  - `upload_compute(view, rows, cols, dst)`: uploads at `compute_dtype()` for the current default device (BF16 widens to FP32 on CPU, narrows to FP16 on a GPU).
  - `upload_compute_checked(view, rows, cols, dst, name)`: same as `upload_compute`, but validates the view's dtype and element count first, throwing with the caller-supplied `name` and safetensors key.
- `write_file(path, entries)`: writes a `.safetensors` file from host data. Each `WriteEntry` carries name, dtype (default `F16`), shape, host pointer, and byte count.
- Supported on-disk dtypes: F32, F16, BF16, I32, I64, U8, BOOL.

## GGUF (`<brotensor/gguf.h>`)

mmap'd reader for GGUF model files. Namespace `brotensor::gguf`.

- `File`: opens and mmaps a `.gguf` file, parses header and metadata, exposes tensors as `TensorInfo` (name, GGUF type, mapped brotensor `dtype`, `dtype_supported`, shape, `numel`, raw data span). Also provides `find_tensor()`, `get_tensor()`, `tensors()`, `version()`, `alignment()`, `tensor_count()`.
- Metadata: `find_meta(key)`, `get_meta(key)`, `metadata()`, returning GGUF `Value` / `ValueType`.
- `shape_to_2d(shape)`: collapses a GGUF n-d shape to brotensor's `(rows, cols)`. GGUF shapes are innermost-first, so `cols = shape[0]` and `rows = product(shape[1..])`; a 1-D shape gives `(shape[0], 1)`. Throws on an empty shape.
- `upload_raw(info, rows, cols, dst)`: uploads a tensor's raw bytes to the device at its carrier dtype with no host-side dequantization. Throws if `info.dtype_supported` is false; for a quant carrier, `cols` must be a multiple of `dtype_block_size(dtype)`.
- **Carriers the reader maps:** F32, F16, BF16, the legacy blocks Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q8_1, and the K-quant superblocks Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_K.

Carrier support is broader than *op* support: the reader loads any of the above, but only **Q4_K / Q6_K / Q8_0** are consumed by the fused dequant / matmul kernels (see [op-coverage.md](op-coverage.md)). Loading a Q5_K tensor succeeds; calling a matmul on it throws.
