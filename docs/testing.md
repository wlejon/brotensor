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
- **Why GPU backends are excluded:** GPU kernels compile from single-source [brass](https://github.com/wlejon/brass) MIR to PTX (CUDA), SPIR-V (Vulkan), and MSL (Metal — plus Objective-C++ runtime wrappers on macOS) rather than compiling instrumented C++ through GCC/Clang, so they are not `gcov`-instrumented and are excluded from the report instead of counted as 0%.

## Continuous Integration

GitHub Actions builds and tests:

- **CPU tier:** Linux (GCC + Clang), Windows (MSVC), and macOS/arm64 on every push.
- **Metal backend:** built and executed on the hosted macOS runner (which has a real Apple silicon GPU), verifying CPU↔Metal parity on every push.
- **CUDA backend:** compiled on Linux (compile-only, since hosted runners have no NVIDIA GPU; CUDA parity runs on real hardware off CI).
- **Coverage reports:** coverage summaries post to each run's job summary, and the [line-by-line coverage report](https://wlejon.github.io/brotensor/coverage/) publishes on every push to `main`.

## Static Analysis (CodeQL)

The [CodeQL workflow](../.github/workflows/codeql.yml) analyses the core library and CPU backend on every push and weekly, reporting to the repository's Security tab. It focuses primarily on the `safetensors` and `GGUF` readers, which `mmap` user-supplied files and index into them using header-declared offsets.
