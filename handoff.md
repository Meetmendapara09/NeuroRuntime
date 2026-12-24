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
- [ ] `src/main.blood` CLI + `src/bench.blood`
- [ ] Python / C++ bridges
- [ ] Rust / C++ benchmarks + `benchmarks/RESULTS.md`
- [ ] README / LICENSE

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
- Companion constructors need full signatures: `pub fn MemoryStore.load_from(path: str) -> MemoryStore needs { std.sys.Fs } ...` (missing return type silently inferred `()`).

## Next steps
1. Implement `src/main.blood` CLI (commands: demo/bench/memory/scheduler/trace/bridge/cuda/info) + `src/bench.blood`, and `src/bench_main.blood` if needed.
2. Build Python bridge (JSON demo.py, optional ctypes via cdylib exports) and C++ bridge/bench libraries.
3. Rust/C++ benchmark harnesses, `benchmarks/RESULTS.md`, README/LICENSE, cleanup scratch, final gate.
4. Update this handoff at each milestone and commit/push incrementally.


