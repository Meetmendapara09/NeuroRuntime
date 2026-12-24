# NeuroRuntime — Handoff

## What this is
A first version of **NeuroRuntime**, a systems runtime for brain-inspired / autonomous AI architectures, written in **Blood 0.0.19**. Modules: NeuroTensor, NeuroGraph, NeuroMemory, NeuroScheduler, NeuroTrace, NeuroBridge (C ABI + Python/C++ bridges).

## Status
- [x] Project scaffold (`package.blood`, `.gitignore`, `bridge/cuda/nr_cuda.c` CUDA driver shim)
- [x] `src/neurotensor.blood` + tests (8 tests green)
- [x] `src/neurograph.blood` + tests (6 tests green)
- [x] `src/neuromemory.blood` + tests (6 tests green; `MemoryStore.save` / `MemoryStore.load_from`, binary `NRM1`)
- [ ] `src/neuroscheduler.blood`
- [ ] `src/neurotrace.blood`
- [ ] `src/neurobridge.blood`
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

## Next steps
1. Implement `src/neuroscheduler.blood` + tests (TaskSpec, Scheduler.add_task, plan -> waves/order, priority ordering, cycle errors, cycle-safe parallel execute with PoolTasks).
2. NeuroTrace, NeuroBridge, main CLI, benches, bridges, benchmarks.
3. Bridges, benchmarks, docs; commit/push incrementally.

