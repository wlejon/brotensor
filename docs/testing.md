# Testing, Coverage, CI & Static Analysis

## Running Tests

```bash
ctest --test-dir build -C Release
```

- CPU tests always build and run on every platform.
- CPU↔GPU parity and GPU smoke tests build whenever a GPU backend (`BROTENSOR_WITH_CUDA`, `BROTENSOR_WITH_METAL`, or `BROTENSOR_WITH_VULKAN`) is enabled and skip cleanly otherwise.
- Every op in [docs/op-coverage.md](op-coverage.md) is exercised by at least one test; see [docs/op-coverage.md#tests](op-coverage.md#tests) for the test suite layout.

## Code Coverage (`gcov`)

`-DBROTENSOR_COVERAGE=ON` instruments the core and CPU backend for `gcov` under GCC or Clang (builds at `-O0` so line attribution is not scrambled by inlining; use a fresh build directory):

```bash
cmake -S . -B build-cov -DCMAKE_BUILD_TYPE=Debug -DBROTENSOR_COVERAGE=ON -DBROTENSOR_WITH_CUDA=ON
cmake --build build-cov
ctest --test-dir build-cov
gcovr --root . --filter src/ --exclude src/cuda/ --exclude src/metal/ --exclude src/vulkan/ --print-summary
```

- **Enable a GPU backend when measuring coverage:** most of `src/cpu/` is exercised through the parity suite (every parity test invokes the CPU op as its reference), and that suite does not build without a GPU backend enabled. A CPU-only coverage run omits the majority of tests exercising `src/cpu/`.
- **Why GPU backends are excluded:** GPU kernels compile from single-source [brass](https://github.com/wlejon/brass) MIR to PTX (CUDA), SPIR-V (Vulkan), and MSL (Metal, plus Objective-C++ runtime wrappers on macOS) rather than compiling instrumented C++ through GCC/Clang, so they are not `gcov`-instrumented and are excluded from the report instead of counted as 0%.

## Continuous Integration

GitHub Actions ([ci.yml](../.github/workflows/ci.yml)) runs on `pull_request` and `workflow_dispatch`:

- **CPU tier:** Linux (GCC + Clang), Windows (MSVC), and macOS/arm64.
- **Metal backend:** built and executed on the hosted macOS runner (Apple silicon GPU), verifying CPU↔Metal parity.
- **CUDA backend:** compiled on Linux with GPU-less MIR-to-PTX verification tests (CUDA hardware parity runs off CI).
- **Coverage & Pages:** coverage summaries post to each run's job summary, and the [line-by-line coverage report](https://wlejon.github.io/brotensor/coverage/) publishes via `workflow_dispatch` on `main`.

## Static Analysis (CodeQL)

The [CodeQL workflow](../.github/workflows/codeql.yml) runs on `pull_request`, weekly on Mondays, and on `workflow_dispatch`, reporting to the repository's Security tab. It analyzes `brotensor_core`, `brotensor_cpu`, and `brotensor_api` (focusing on the `safetensors` and `GGUF` readers, which `mmap` user-supplied files and index into them using header-declared offsets).
