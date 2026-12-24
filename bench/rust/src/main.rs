// Standalone Rust equivalents of the NeuroRuntime benchmark workloads.
// Workload sizes, repetitions and checksum formulas match src/bench.blood.
use std::time::Instant;

type U32 = u32;
type F32 = f32;

const NO_PARENT: usize = usize::MAX;

struct BenchResult {
    name: &'static str,
    iterations: u64,
    ns: u64,
    checksum: u64,
}

fn make_result(name: &'static str, iterations: u64, ns: u64, checksum: u64) -> BenchResult {
    BenchResult {
        name,
        iterations,
        ns,
        checksum,
    }
}

fn bits_u64(value: f32) -> u64 {
    value.to_bits() as u64
}

fn fill_pattern(n: usize, seed: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    for (i, slot) in v.iter_mut().enumerate() {
        *slot = (((i as u64 + seed) % 17u64) as f32) * 0.0625f32 - 0.5f32;
    }
    v
}

fn run_gemm() -> BenchResult {
    let n = 64usize;
    let count = n * n;
    let a = fill_pattern(count, 3);
    let b = fill_pattern(count, 11);
    let mut c = vec![0.0f32; count];
    let reps = 8u64;
    let t0 = Instant::now();
    for _ in 0..reps {
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..n {
                    acc += a[i * n + p] * b[p * n + j];
                }
                c[i * n + j] = acc;
            }
        }
    }
    let ns = t0.elapsed().as_nanos() as u64;
    make_result("gemm", reps, ns, bits_u64(c[0]) ^ bits_u64(c[count - 1]))
}

fn run_axpy() -> BenchResult {
    let n = 262_144usize;
    let x = fill_pattern(n, 5);
    let mut y = fill_pattern(n, 9);
    let reps = 20u64;
    let t0 = Instant::now();
    for _ in 0..reps {
        for i in 0..n {
            y[i] += 0.5f32 * x[i];
        }
    }
    let ns = t0.elapsed().as_nanos() as u64;
    make_result("axpy", reps, ns, bits_u64(y[0]) ^ bits_u64(y[n - 1]))
}

struct Edge {
    to: U32,
    weight: F32,
}

struct Graph {
    adjacency: Vec<Vec<Edge>>,
}

fn build_graph(n: u64) -> Graph {
    let fanout = 8u64;
    let mut adjacency: Vec<Vec<Edge>> = (0..n).map(|_| Vec::new()).collect();
    for e in 0..n * fanout {
        let from = e / fanout;
        let j = e % fanout;
        let to = (from + 1 + j * 131) % n;
        let weight = (j % 7) as f32 * 0.125f32 + 0.125f32;
        adjacency[from as usize].push(Edge {
            to: to as u32,
            weight,
        });
    }
    Graph { adjacency }
}

fn bfs_distances(g: &Graph, source: u64) -> Vec<u64> {
    let n = g.adjacency.len();
    let mut dist = vec![u64::MAX; n];
    let mut queue = vec![0u64; n];
    dist[source as usize] = 0;
    queue[0] = source;
    let mut head = 0usize;
    let mut tail = 1usize;
    while head < tail {
        let u = queue[head] as usize;
        head += 1;
        let next_hop = dist[u] + 1;
        for e in &g.adjacency[u] {
            let v = e.to as usize;
            if dist[v] == u64::MAX {
                dist[v] = next_hop;
                queue[tail] = v as u64;
                tail += 1;
            }
        }
    }
    dist
}

fn run_bfs() -> BenchResult {
    let n = 4096u64;
    let g = build_graph(n);
    let reps = 8u64;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for r in 0..reps {
        let d = bfs_distances(&g, (r * 37) % n);
        acc = acc.wrapping_add(d[(n - 1) as usize].wrapping_add(r));
    }
    let ns = t0.elapsed().as_nanos() as u64;
    make_result("bfs", reps, ns, acc)
}

fn run_spmv() -> BenchResult {
    let n = 4096usize;
    let g = build_graph(n as u64);
    let x = fill_pattern(n, 21);
    let mut y = vec![0.0f32; n];
    let reps = 10u64;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for r in 0..reps {
        for u in 0..n {
            let mut sum = 0.0f32;
            for e in &g.adjacency[u] {
                sum += e.weight * x[e.to as usize];
            }
            y[u] = sum;
        }
        let h = bits_u64(y[0]) ^ bits_u64(y[n - 1]);
        acc = acc.wrapping_add(h.wrapping_add(r));
    }
    let ns = t0.elapsed().as_nanos() as u64;
    make_result("spmv", reps, ns, acc)
}

fn pagerank(g: &Graph, damping: f32, iterations: u64) -> Vec<f32> {
    let n = g.adjacency.len();
    let inv_n = 1.0f32 / n as f32;
    let mut rank = vec![inv_n; n];
    let mut next = vec![0.0f32; n];
    for _ in 0..iterations {
        for slot in next.iter_mut() {
            *slot = 0.0f32;
        }
        let mut dangling = 0.0f32;
        for u in 0..n {
            let deg = g.adjacency[u].len();
            if deg == 0 {
                dangling += rank[u];
            } else {
                let share = rank[u] / deg as f32;
                for e in &g.adjacency[u] {
                    next[e.to as usize] += share;
                }
            }
        }
        let base = (1.0f32 - damping) * inv_n + damping * dangling * inv_n;
        for v in 0..n {
            rank[v] = base + damping * next[v];
        }
    }
    rank
}

fn run_pagerank() -> BenchResult {
    let n = 2048u64;
    let g = build_graph(n);
    let reps = 2u64;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for r in 0..reps {
        let rank = pagerank(&g, 0.85f32, 20);
        acc = acc.wrapping_add(bits_u64(rank[0]).wrapping_add(r));
    }
    let ns = t0.elapsed().as_nanos() as u64;
    make_result("pagerank", reps, ns, acc)
}

struct MemoryRecord {
    id: u64,
    embedding: Vec<f32>,
}

struct MemoryHit {
    id: u64,
    score: f32,
}

fn norm(v: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for &value in v {
        let d = value as f64;
        sum += d * d;
    }
    sum.sqrt() as f32
}

fn retrieve(records: &[MemoryRecord], query: &[f32], k: u64) -> Vec<MemoryHit> {
    let mut hits: Vec<MemoryHit> = Vec::with_capacity(records.len());
    if k == 0 || records.is_empty() {
        return hits;
    }
    let qnorm = norm(query);
    for record in records {
        let mut score = 0.0f32;
        if qnorm != 0.0f32 {
            let rnorm = norm(&record.embedding);
            if rnorm != 0.0f32 {
                let mut d = 0.0f32;
                for j in 0..query.len() {
                    d += query[j] * record.embedding[j];
                }
                score = d / (qnorm * rnorm);
            }
        }
        hits.push(MemoryHit {
            id: record.id,
            score,
        });
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    hits.truncate(k as usize);
    hits
}

fn run_memory() -> BenchResult {
    let dim = 64usize;
    let count = 1024u64;
    let mut records: Vec<MemoryRecord> = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let mut emb = vec![0.0f32; dim];
        for j in 0..dim {
            emb[j] = (((idx * 3 + j as u64) % 19) as f32) * 0.0625f32 - 0.5f32;
        }
        records.push(MemoryRecord {
            id: idx,
            embedding: emb,
        });
    }
    let query = fill_pattern(dim, 7);
    let reps = 4u64;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for r in 0..reps {
        let hits = retrieve(&records, &query, 8);
        if !hits.is_empty() {
            acc = acc.wrapping_add(hits[0].id.wrapping_add(hits.len() as u64).wrapping_add(r));
        }
    }
    let ns = t0.elapsed().as_nanos() as u64;
    make_result("memory", reps, ns, acc)
}

struct TaskSpec {
    priority: i32,
    cost: u64,
    deps: Vec<U32>,
}

struct Plan {
    waves: Vec<Vec<U32>>,
    order: Vec<U32>,
}

fn mix_work(id: u32, iterations: u64) -> u64 {
    let mut x = (id as u64).wrapping_add(0x9E37_79B9_7F4A_7C15u64);
    for _ in 0..iterations {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005u64)
            .wrapping_add(1_442_695_040_888_963_407u64);
    }
    x
}

fn make_plan(specs: &[TaskSpec]) -> Plan {
    let n = specs.len();
    let mut indegree = vec![0u64; n];
    let mut dependents: Vec<Vec<U32>> = (0..n).map(|_| Vec::new()).collect();
    for (i, spec) in specs.iter().enumerate() {
        for &d in &spec.deps {
            indegree[i] += 1;
            dependents[d as usize].push(i as u32);
        }
    }
    let mut ready: Vec<U32> = (0..n)
        .filter(|&k| indegree[k] == 0)
        .map(|k| k as u32)
        .collect();
    let mut plan = Plan {
        waves: Vec::new(),
        order: Vec::with_capacity(n),
    };
    while !ready.is_empty() {
        ready.sort_by(|&a, &b| {
            let pa = specs[a as usize].priority;
            let pb = specs[b as usize].priority;
            pb.cmp(&pa).then_with(|| a.cmp(&b))
        });
        plan.order.extend_from_slice(&ready);
        let mut next: Vec<U32> = Vec::new();
        for &id in &ready {
            for &dependent in &dependents[id as usize] {
                indegree[dependent as usize] -= 1;
                if indegree[dependent as usize] == 0 {
                    next.push(dependent);
                }
            }
        }
        plan.waves.push(ready);
        ready = next;
    }
    plan
}

fn execute_plan(specs: &[TaskSpec], plan: &Plan) -> Vec<u64> {
    let mut results = vec![0u64; specs.len()];
    for wave in &plan.waves {
        for &id in wave {
            results[id as usize] = mix_work(id, specs[id as usize].cost);
        }
    }
    results
}

fn run_scheduler() -> BenchResult {
    let count = 512u64;
    let mut specs: Vec<TaskSpec> = Vec::with_capacity(count as usize);
    for i in 0..count {
        let mut deps: Vec<U32> = Vec::new();
        let group = i / 32;
        let within = i % 32;
        if group > 0 {
            deps.push((i - 32) as u32);
            if within < 16 {
                deps.push((i - 32 + ((within + 1) % 32)) as u32);
            }
        }
        if within >= 8 {
            deps.push((i - 8) as u32);
        }
        specs.push(TaskSpec {
            priority: (i % 7) as i32,
            cost: 8,
            deps,
        });
    }
    let reps = 4u64;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for r in 0..reps {
        let plan = make_plan(&specs);
        let results = execute_plan(&specs, &plan);
        let v = results[0] ^ results[results.len() - 1];
        acc = acc.wrapping_add(v).wrapping_add(r);
    }
    let ns = t0.elapsed().as_nanos() as u64;
    make_result("scheduler", reps, ns, acc)
}

struct Span {
    parent: usize,
    start: u64,
    duration: u64,
}

fn critical_path(spans: &[Span]) -> Vec<usize> {
    let n = spans.len();
    let mut best: Vec<u64> = spans.iter().map(|s| s.duration).collect();
    let mut next = vec![NO_PARENT; n];
    for child in (0..n).rev() {
        let p = spans[child].parent;
        if p != NO_PARENT {
            let cand = spans[p].duration + best[child];
            if cand > best[p] || (cand == best[p] && child < next[p]) {
                best[p] = cand;
                next[p] = child;
            }
        }
    }
    let mut root = NO_PARENT;
    for r in 0..n {
        if spans[r].parent == NO_PARENT {
            if root == NO_PARENT || best[r] > best[root] || (best[r] == best[root] && r < root) {
                root = r;
            }
        }
    }
    let mut path = Vec::new();
    let mut cur = root;
    while cur != NO_PARENT {
        path.push(cur);
        cur = next[cur];
    }
    path
}

struct ReplayEvent {
    id: usize,
    start: u64,
    #[allow(dead_code)]
    duration: u64,
    #[allow(dead_code)]
    depth: u32,
    #[allow(dead_code)]
    ok: bool,
}

fn replay(spans: &[Span], ok_flags: &[bool]) -> Vec<ReplayEvent> {
    let n = spans.len();
    let mut depth = vec![0u32; n];
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let pid = spans[i].parent;
        let d = if pid != NO_PARENT && pid < i {
            depth[pid] + 1
        } else {
            0
        };
        depth[i] = d;
        events.push(ReplayEvent {
            id: i,
            start: spans[i].start,
            duration: spans[i].duration,
            depth: d,
            ok: ok_flags[i],
        });
    }
    events.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.id.cmp(&b.id)));
    events
}

fn run_trace() -> BenchResult {
    let count = 4096u64;
    let mut spans: Vec<Span> = Vec::with_capacity(count as usize);
    let mut ok_flags: Vec<bool> = Vec::with_capacity(count as usize);
    for i in 0..count {
        let parent = if i == 0 {
            NO_PARENT
        } else {
            ((i - 1) / 2) as usize
        };
        spans.push(Span {
            parent,
            start: i * 10,
            duration: (i % 37) + 1,
        });
        ok_flags.push(i % 11 != 0);
    }
    let reps = 4u64;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for r in 0..reps {
        let cp = critical_path(&spans);
        let ev = replay(&spans, &ok_flags);
        let head = if cp.is_empty() { 0 } else { cp[0] as u64 };
        acc = acc
            .wrapping_add(cp.len() as u64)
            .wrapping_add(ev.len() as u64)
            .wrapping_add(head)
            .wrapping_add(r);
    }
    let ns = t0.elapsed().as_nanos() as u64;
    make_result("trace", reps, ns, acc)
}

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let results = [
        run_gemm(),
        run_axpy(),
        run_bfs(),
        run_spmv(),
        run_pagerank(),
        run_memory(),
        run_scheduler(),
        run_trace(),
    ];
    println!("NeuroRuntime Rust benchmarks (ns, lower is better)");
    for r in &results {
        if filter.is_empty() || r.name == filter {
            let per = if r.iterations > 0 {
                r.ns / r.iterations
            } else {
                0
            };
            println!(
                "{}: reps={} total_ns={} ns_per_rep={} checksum={}",
                r.name, r.iterations, r.ns, per, r.checksum
            );
        }
    }
}
