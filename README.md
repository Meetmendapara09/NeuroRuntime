# NeuroRuntime

A compact systems runtime for brain-inspired and autonomous AI architectures,
written in Blood 0.0.19.

NeuroRuntime provides six modules behind one native CLI/library:

| Module | Purpose |
|---|---|
| **NeuroTensor** | Shape-checked `f32` tensors: arithmetic, activations, softmax, matmul/matvec, dot/cosine, binary encoding, BLAS-style reference bindings |
| **NeuroGraph** | Weighted directed graphs: BFS, topological order, Dijkstra, PageRank, SpMV |
| **NeuroMemory** | Embedding store with tags/importance, cosine retrieval, reinforcement, pruning, binary `NRM1` persistence |
| **NeuroScheduler** | Priority-ordered dependency planning with cycle detection, wave statistics and parallel wave execution |
| **NeuroTrace** | Span trees with critical-path analysis, chronological replay events and JSON round-trips |
| **NeuroBridge** | JSON request/response driver, exported C ABI (`nr_*`), CUDA driver probe, Python and C++ bindings |

## Quick start

Requirements: Blood 0.0.19 (plus its store), a C compiler for the CUDA shim, and
optionally Rust/Cargo, Python 3 and a C++17 compiler for bridges and benchmarks.

```powershell
# Optional: keep build temp files off a full system drive
$env:TEMP = (New-Item -ItemType Directory -Force .tmp).FullName
$env:TMP = $env:TEMP
blood test
blood check
blood lint
blood build -o build/neuroruntime.exe
```

Run the CLI:

```powershell
build\neuroruntime.exe info
build\neuroruntime.exe demo
build\neuroruntime.exe selftest
build\neuroruntime.exe bench
build\neuroruntime.exe bench gemm
build\neuroruntime.exe bridge '{"op":"scale","a_shape":[2],"b_shape":[],"a":[1.5,2.0],"b":[],"alpha":3.0}'
```

`selftest` smoke-checks the public module APIs and prints one status line per
module. `bench` prints `name: reps=... total_ns=... ns_per_rep=... checksum=...`.

## Native library and bridges

Build the shared library, C header and import library:

```powershell
blood build --emit cdylib -o build/neuroruntime.dll --emit-header build/neuroruntime.h
```

The C ABI exports:

| Symbol | Semantics |
|---|---|
| `nr_version() -> u32` | ABI version (currently `1`) |
| `nr_axpy(n, alpha, x, y)` | `y += alpha * x` |
| `nr_sgemm(m, n, k, a, b, c)` | row-major `C = A * B` |
| `nr_matvec(m, n, a, x, y)` | row-major `y = A * x` |

Slice arguments are passed as `(pointer, length)` pairs; `0` means success and
`-1` reports an invalid dimension/buffer.

### Python

```powershell
python bridge\python\demo.py
```

`bridge/python/neuroruntime.py` exposes `matmul`, `matvec`, `dot`, `axpy`,
`scale` and `request` over the JSON CLI bridge, plus `NativeBridge` using
`ctypes` against the shared library. Set `NEURORUNTIME_BIN` or
`NEURORUNTIME_LIB` to override artifact discovery. Note: JSON `axpy(a, b, alpha)`
computes `a + alpha*b`, while native `nr_axpy` computes `y += alpha*x`.

### C++

```powershell
g++ -std=c++17 -O2 bridge\cpp\demo.cpp build\neuroruntime.lib -o bridge\cpp\demo.exe
$env:PATH = "$PWD\build;$env:PATH"
bridge\cpp\demo.exe
```

`bridge/cpp/nr_bridge.hpp` wraps the C ABI in the `nr` namespace (`version`,
`axpy`, `sgemm`, `matvec`). On Windows keep `build` on `PATH` when running the
demo so the DLL is found.

## Benchmarks

`benchmarks/RESULTS.md` records Blood vs Rust vs C++ results for all eight
workloads; all implementations produce identical checksums. Reproduce with:

```powershell
pwsh -NoProfile -File benchmarks\run_benchmarks.ps1 -Build -Runs 7
```

- `bench/cpp/bench.cpp`: standalone C++17 (g++ `-O2`)
- `bench/rust/src/main.rs`: standalone Rust (release)
- `src/bench.blood`: built-in Blood workloads

## Limitations

- The CUDA integration is a driver-level probe only (`nvcuda.dll` / `nr_cuda.c`);
  no CUDA kernels or GPU computation are implemented.
- The `blas` dependency is a pure-Blood naive row-major reference implementation,
  not a tuned BLAS library.
- Blood is pre-alpha; this project targets Blood 0.0.19 and uses its
  `@derive(std.Json)`, `provide`/`needs` effect system and `std.tasks` pool.
- JSON bridge requests require all `BridgeRequest` fields: `op`, `a_shape`,
  `b_shape`, `a`, `b`, `alpha`.

## Repository layout

```
src/                 Blood modules, tests, CLI and benchmark workloads
bridge/cuda/         C shim for CUDA driver probe
bridge/python/       JSON and ctypes Python bridges + demo
bridge/cpp/          Header-only C++ bridge + demo
bench/cpp, bench/rust Standalone benchmark harnesses
benchmarks/          Runner script and RESULTS.md
handoff.md           Working notes and Blood language findings
```

MIT licensed; see [LICENSE](LICENSE).
