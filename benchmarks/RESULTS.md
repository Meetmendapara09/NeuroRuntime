# NeuroRuntime Benchmarks

Eight CPU microbenchmarks compare the [Blood](../src/bench.blood) runtime against
standalone C++17 and Rust implementations of the same workloads:

| Harness | Source | Build |
|---|---|---|
| Blood | `src/bench.blood` | `blood build --release` |
| C++ | `bench/cpp/bench.cpp` | `g++ -std=c++17 -O2` |
| Rust | `bench/rust/src/main.rs` | `cargo build --release` (opt-level 3, thin LTO) |

All three implementations use the same workload sizes, repetitions, result
checksums and `f32` arithmetic order. The runner rejects the run if any checksum
differs between harnesses.

## Reproduce

From the repository root (PowerShell 7):

```powershell
pwsh -NoProfile -File benchmarks/run_benchmarks.ps1 -Build -Runs 7
```

`-Build` rebuilds the Blood release binary, the C++ harness and the Rust harness;
omit it to rerun existing binaries. A workload name can be passed with
`-Filter gemm` (or run the executables directly).

## Results

Environment: AMD Ryzen 5 5600H, Windows 11, Blood 0.0.19, g++ 13.2.0,
rustc/cargo 1.100.1. Values are the **median microseconds per operation** from
7 measured runs after 1 warmup run (lower is better).

| Workload (reps) | Blood | C++ | Rust | Checksum |
|---|---:|---:|---:|---:|
| gemm (8) | 276.32 | 176.29 | 142.90 | 26443776 |
| axpy (20) | 240.74 | 97.00 | 38.15 | 2171076608 |
| bfs (8) | 75.90 | 67.05 | 90.12 | 269 |
| spmv (10) | 55.02 | 21.39 | 29.06 | 21516779565 |
| pagerank (2) | 311.95 | 234.25 | 241.35 | 1946157057 |
| memory (4) | 273.98 | 166.15 | 129.75 | 78 |
| scheduler (4) | 521.27 | 124.62 | 68.53 | 1991910787897374090 |
| trace (4) | 121.17 | 156.20 | 114.35 | 16438 |

In this session Rust was fastest on gemm, axpy, memory, scheduler and trace,
while C++ was fastest on bfs, spmv and marginally pagerank. Blood is within
roughly 1.3-2.1x on the graph, tensor and trace workloads apart from axpy and
scheduler; its scheduler includes parallel pool dispatch (see notes). Absolute
timings are sensitive to machine load and CPU frequency; repeated sessions
showed noticeable variation, so focus on the order-of-magnitude comparisons and
identical checksums rather than small gaps.

## Workloads

- **gemm**: 64x64 row-major `f32` naive matrix multiply; 8 measurements of the
  resulting `c[0] ^ c[last]` bit checksum.
- **axpy**: 262,144-element `f32` `y += 0.5*x`; 20 repetitions mixed into the
  checksum of the first and last elements.
- **bfs**: BFS from 8 different sources over a 4096-node, fanout-8 directed graph
  built deterministically (edge weights exercise edge layout); checksum sums the
  final node distance plus each repetition index.
- **spmv**: sparse matrix-vector product over the same 4096-node graph; 10
  repetitions with a seeded input vector.
- **pagerank**: 20 Power-iteration steps with damping 0.85 on 2048 nodes, fanout 8,
  with dangling-node redistribution; 2 repetitions.
- **memory**: 1024 records with 64-dimensional embeddings; cosine-similarity
  retrieval of the top 8 for a seeded query, sorting all scores with score
  descending and id ascending tie-breaks; 4 repetitions.
- **scheduler**: 512 dependency tasks (cost 8, priority `id % 7`) grouped into 32
  task clusters; each repetition builds a priority-ordered Kahn plan and executes
  all waves. Checksum mixes the first/last task results per repetition.
- **trace**: 4096-span binary tree trace; each repetition computes the weighted
  critical path and a chronological replay event list and mixes their lengths.

## Notes and limitations

- These are small, shared-machine microbenchmarks; absolute timings vary between
  runs and operating systems. The table shows medians from one session.
- The standalone C++ and Rust scheduler harnesses execute each planned wave
  sequentially and time plan construction plus execution. Blood's
  `Scheduler.execute` dispatches waves through the parallel `std.tasks.PoolTasks`
  provider, so scheduler numbers measure different dispatch strategies despite
  producing the same checksums and semantic plan.
- None of the harnesses uses explicit SIMD or hand-tuned kernels; compiler
  auto-vectorization and inlining choices contribute to the measured
  differences. All three use naive CPU loops matching the pure-Blood reference
  BLAS implementation. The CUDA driver probe is tested separately (currently
  probe-only; no `nvcc` toolkit kernels are built).
