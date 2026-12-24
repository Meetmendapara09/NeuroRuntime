# NeuroRuntime — Handoff

## What this is
A first version of **NeuroRuntime**, a systems runtime for brain-inspired / autonomous AI architectures, written in **Blood 0.0.19**. Modules: NeuroTensor, NeuroGraph, NeuroMemory, NeuroScheduler, NeuroTrace, NeuroBridge (C ABI + Python/C++ bridges).

## Status
- [x] Project scaffold (`package.blood`, `.gitignore`, `bridge/cuda/nr_cuda.c` CUDA driver shim)
- [x] `src/neurotensor.blood` + tests (8 tests green)
- [x] `src/neurograph.blood` + tests (6 tests green)
- [x] `src/neuromemory.blood` + tests (6 tests green; `MemoryStore.save` / `MemoryStore.load_from`, binary `NRM1`)
- [x] `src/neuroscheduler.blood` + tests (6 tests green: priority waves, validation/cycles, zero-cost, parallel `PoolTasks` execute matches sequential)
- [x] `src/neurotrace.blood` + tests (5 tests green: spans, children, critical path, replay, JSON round-trip/validation)
- [x] `src/neurobridge.blood` + tests (5 tests green: JSON ops matmul/matvec/dot/axpy/scale, C ABI `nr_version`/`nr_axpy`/`nr_sgemm`/`nr_matvec`, CUDA probe; 36 tests total green)
- [x] `src/main.blood` CLI (`version`, `info`, `cuda`, `demo`, `bridge <json>`, `selftest`, `bench [name]`, `help`) + `src/bench.blood` (`run_gemm/run_axpy/run_bfs/run_spmv/run_pagerank/run_memory/run_scheduler/run_trace/run_all`)
- [x] `src/selfcheck.blood`: production `selftest` reaches every public module API; verified tensor/graph/memory/scheduler/trace all ok
- [x] Python bridge `bridge/python/neuroruntime.py` (JSON subprocess + `NativeBridge` ctypes) + `demo.py`; verified on Python 3.14.0
- [x] C++ bridge `bridge/cpp/nr_bridge.hpp` + `demo.cpp`; compiled with g++ 13.2.0 and verified output
- [x] Rust/C++ benchmark harnesses (`bench/cpp/bench.cpp`, `bench/rust/src/main.rs`) with identical workload parameters/checksums; runner `benchmarks/run_benchmarks.ps1`; results in `benchmarks/RESULTS.md`
- [x] `README.md`, `LICENSE` (MIT)
- [x] Final gate green: `blood test` 36/36, `blood check` ok, `blood lint` 0 findings, CLI/library builds + Python/C++ demos verified

## Key facts
- Build/test from project root with `$env:TEMP='D:\blood-lang\utility-tool-blood\.tmp'; $env:TMP=$env:TEMP`; C: is full, keep temp/builds on D:.
- `blood test`, `blood check`, `blood lint`, `blood build -o neuroruntime.exe`.
- Layout: `src: "src"`, `entry: "neuroruntime.main"`, dependency `blas` (`.Blood`), FFI `symbols: ["nr_*"]`, C shim compiled from `bridge/cuda/nr_cuda.c`.
- Blood has no `use`/aliases: refer to names by full path `neuroruntime.tensor.fn(...)`. Companion methods are declared `pub fn Type.method(...)` and called `value.method(...)`; they are not callable as `module.method(value)`.
- Every failing call needs `?`, `?? fallback`, or `try { ... } catch { ... }`; catch arms must be exhaustive (use `err => fail err` in tests for unexpected failures).
- FFI: slice params without `@ptr` pass `(ptr, len)`; `@ptr` passes only pointer. `@export` names must match `ffi.symbols` patterns.
- `@export("name") pub fn ...` is needs-free; wrap fallible/provider work in `provide { blas.Ref } { helper(...) }` with local helpers that declare `needs { blas.Blas }`. `std.Malformed { .. } => "unknown"` avoids empty-catch lint.
- `std.tasks.par_map` cannot capture/call a generic closure param; pass concrete Copy tuples like `(u32, u64)` and compute directly in the callback.
- `std.sys.MemFs` write_atomic needs an existing parent directory; root paths like `/store.bin` work. `from_utf8` converts byte buffers to `str`; trim C NUL buffers by scanning bytes first.
- `std.os.args()` returns only user arguments (no executable path): CLI command is `args[0]`; `bridge` and `bench` options are `args[1]`.
- Benchmarks use `std.perf.now_ns()` and `wrapping_add` checksum mixing over repetitions (repeat `wrapping_add(..., r)` avoids XOR cancellation). Built CLI verified: `info` detects GTX 1650 driver 13030; `bridge` full BridgeRequest JSON works; all 8 benchmark workloads return nonzero checksums.
- `blood lint` is now clean (0 findings): `MemoryStore.save` no longer claims `MemoryError`; test needless clones removed; `src/selfcheck.blood` wires otherwise test-only public APIs into the `selftest` command.
- `std.sys.MemFs` can be provided inside a CLI subcommand block (`selftest`) for `MemoryStore.save`/`load_from` smoke checks without changing the outer `Host` provider.
- C ABI exports in `src/neurobridge.blood`: `nr_version() -> u32`, `nr_axpy(n, alpha, x, y) -> i32` (`y += alpha*x`), `nr_sgemm(m, n, k, a, b, c) -> i32` (`C = A*B`), `nr_matvec(m, n, a, x, y) -> i32` (`y = A*x`); generated header passes slice arguments as `(ptr, len)`.
- JSON bridge requires all `BridgeRequest` fields (`op`, `a_shape`, `b_shape`, `a`, `b`, `alpha`); JSON `axpy` computes `a + alpha*b` while native `nr_axpy` computes `y += alpha*x`.
- `build/neuroruntime.dll` + `build/neuroruntime.h` + `build/neuroruntime.lib` come from `blood build --emit cdylib -o build/neuroruntime.dll --emit-header build/neuroruntime.h`; C++ demo needs `build` on PATH for the DLL. Python demo auto-discovers `build/` artifacts.
- Benchmark runner: `pwsh -NoProfile -File benchmarks/run_benchmarks.ps1 -Build -Runs 7` (Blood `--release`, C++ g++ `-std=c++17 -O2`, Rust cargo release opt-level 3 + thin LTO). All 8 checksums matched across all three harnesses. Absolute timings vary noticeably with system load/CPU frequency; note standalone C++/Rust scheduler executes waves sequentially while Blood dispatches through `PoolTasks`.
- Companion constructors need full signatures: `pub fn MemoryStore.load_from(path: str) -> MemoryStore needs { std.sys.Fs } ...` (missing return type silently inferred `()`).

## Next steps
1. Clean ignored scratch artifacts (`nr_build_test.exe`, `nr_cli_test.exe`, `.scratch/`) and commit/push this milestone.
2. Optional future work: replace the naive pure-Blood BLAS reference with a tuned provider, add actual CUDA kernels once an `nvcc` toolchain is available, and expand cross-platform CI.
3. Keep this handoff updated for subsequent milestones.


