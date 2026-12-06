# brotensor

[![CI](https://github.com/wlejon/brotensor/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/brotensor/actions/workflows/ci.yml)
[![CodeQL](https://github.com/wlejon/brotensor/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/brotensor/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A C++20 tensor and ops library with **one `Tensor` type** and interchangeable backends — CPU (always built), CUDA, Metal, and Vulkan. Every op is device-neutral: write `brotensor::linear_forward(W, b, x, y)` once and it dispatches on the operands' runtime `Device` tag with no `_cpu`/`_gpu` suffixes or host/device template splits.

Shared tensor layer of the [bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md) (`brolm`, `brodiffusion`, `brosoundml`, `brovisionml`, `brogameagent`, `broimage`, and `bro.tensor`). CPU is plain C++ (AVX2) with a [brass](https://github.com/wlejon/brass) fusion JIT; `src/api/` adds [bronze](https://github.com/wlejon/bronze).

## Platforms & backends

| Backend | Where | Status in CI |
|---|---|---|
| CPU | Windows, Linux, macOS (x86-64 and arm64) | built and tested on every push |
| CUDA | Windows, Linux (NVIDIA) | compiled on Linux; tested on hardware off CI |
| Metal | macOS 15+ (Apple silicon) | built and tested on macOS runner (CPU↔Metal parity) |
| Vulkan | any Vulkan 1.2+ GPU (the AMD path) | tested on hardware |

## Quick start

In CMake, declare `bro_dependency(brotensor)` (`cmake/bro_deps.cmake` resolves an existing target, sibling `../brotensor`, or `main` / `cmake/bro_lock.cmake`) and link `brotensor::brotensor`:

```cpp
#include <brotensor/tensor.h>
#include <brotensor/runtime.h>
#include <brotensor/ops.h>

using namespace brotensor;

int main() {
    init();  // probe + register GPU backends (CPU works without this)

    float w[6] = {1, 2, 3, 4, 5, 6}, v[3] = {1, 0, -1};
    Tensor W = Tensor::from_host(w, 2, 3), b = Tensor::zeros(2, 1), x = Tensor::from_host(v, 3, 1);

    Tensor y;                              // uncommitted -> allocated on operands' device
    linear_forward(W, b, x, y);            // y = W x + b
    sync_all();
    std::vector<float> out = y.to_host_vector(); // {-2, -2}
}
```

## Capabilities

- **Forward + backward core & domain ops:** dense, attention, norm, conv, loss, and SGD/Adam core, plus specialized families:
  - **LLM:** RoPE/M-RoPE, RMSNorm, SwiGLU, KV-cache, causal GQA flash-decode, causal/bidirectional GQA prefill, Gated DeltaNet, GGUF quant matmul.
  - **Diffusion & vision:** conv2d, GroupNorm, cross-attention, ResBlock, AdaLN, DDIM/Euler/DPM++ 2M, SAM/ViTDet attention, Qwen-VL spatial merge, deformable conv2d.
  - **Audio & training:** FFT/STFT, 1D/transposed/streaming causal conv, VQ/FSQ, resampling, flash-attention backward, LSTM BPTT, LoRA, StyleGAN3.
- **Precision & quantization:** complete FP32 CPU reference; GPU backends add FP16/BF16, INT8 weight-only matmul/conv (W8A16), and GGUF block-quant kernels (`Q4_K`, `Q6_K`, `Q8_0`).
- **Single-source Brass MIR kernels:** GPU ops under `src/kernels/` lower from Brass MIR to PTX (CUDA `dlopen`, zero `nvcc`), SPIR-V (Vulkan with disk cache, zero `glslc`), and MSL (Metal, zero `.metal` / `MPSGraph`).
- **Custom kernel interop:** downstream libraries dispatch custom GPU kernels in pure C++20 via `<brotensor/kernel_interop.h>` (`dispatch_spirv`, `dispatch_ptx`, `dispatch_msl`, `device_has_float64`).
- **Zero-copy model I/O:** `mmap`'d readers for **safetensors** (read + write) and **GGUF**.
- **Graph capture (`<brotensor/cuda_graph.h>`):** device-neutral capture/replay (CUDA graphs, Vulkan command buffers; gate on `graph_capture_available()`), with `Tensor::resize` preserving device pointers across shape cycles.

## Building & Testing

Requires CMake ≥ 3.24 and a C++20 compiler (no submodules; `bronze`/`brass` resolve from `../bronze`, `../brass` or fetch at configure, override via `-DFETCHCONTENT_SOURCE_DIR_BRONZE=<path>`).

```bash
cmake -B build                                              # CPU-only (any OS)
cmake -B build -DBROTENSOR_WITH_CUDA=ON                     # CPU + CUDA
cmake -B build -DBROTENSOR_WITH_METAL=ON                    # CPU + Metal
cmake -B build -DBROTENSOR_WITH_VULKAN=ON                   # CPU + Vulkan
cmake --build build --config Release
ctest --test-dir build -C Release
```

CPU is always built and GPU backends are additive (CUDA/Metal don't share a host; Vulkan sits beside either). Without CUDA, `Device::CUDA` aliases to Metal or Vulkan (`detail::resolve_device_alias`). See [docs/testing.md](docs/testing.md) for coverage, CI, and CodeQL.

## Documentation

Published at **[wlejon.github.io/brotensor](https://wlejon.github.io/brotensor/)** (rebuilt on every push to `main`).

| Doc | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Unified `Tensor`, dtypes, runtime dispatch, device policy, build internals, adding ops |
| [docs/api.md](docs/api.md) | `Tensor` factories/accessors, runtime functions, `safetensors` and `GGUF` loaders |
| [docs/op-coverage.md](docs/op-coverage.md) | Per-header op surface, backend/dtype coverage matrix, audio ops, test layout |
| [docs/testing.md](docs/testing.md) | Running tests, `gcov` coverage, GitHub Actions CI, and CodeQL static analysis |
| [docs/vulkan.md](docs/vulkan.md) | Vulkan backend design (also [docs/vulkan-bf16.md](docs/vulkan-bf16.md)) |
| [docs/jit_fusion_bench.md](docs/jit_fusion_bench.md) | Trace JIT fusion benchmarks |

## Versioning & License

Pre-1.0: the op surface and ABI can change between minor versions (`find_package(brotensor 0.1)` accepts `0.1.x` and rejects `0.2`).

[MIT](LICENSE)
