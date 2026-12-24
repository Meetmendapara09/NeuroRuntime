// Standalone C++17 equivalents of the NeuroRuntime benchmark workloads.
// Workload sizes, repetitions and checksum formulas match src/bench.blood.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using u32 = uint32_t;
using u64 = uint64_t;
using f32 = float;

constexpr size_t NO_PARENT = std::numeric_limits<size_t>::max();

u64 now_ns() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

u64 bits_u64(f32 value) {
    u32 raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    return static_cast<u64>(raw);
}

struct BenchResult {
    std::string name;
    u64 iterations;
    u64 ns;
    u64 checksum;
};

BenchResult make_result(const char* name, u64 iterations, u64 ns, u64 checksum) {
    return BenchResult{name, iterations, ns, checksum};
}

std::vector<f32> fill_pattern(size_t n, u64 seed) {
    std::vector<f32> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<f32>((static_cast<u64>(i) + seed) % 17ULL) * 0.0625f - 0.5f;
    }
    return v;
}

BenchResult run_gemm() {
    const size_t n = 64;
    const size_t count = n * n;
    std::vector<f32> a = fill_pattern(count, 3);
    std::vector<f32> b = fill_pattern(count, 11);
    std::vector<f32> c(count, 0.0f);
    const u64 reps = 8;
    const u64 t0 = now_ns();
    for (u64 r = 0; r < reps; ++r) {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                f32 acc = 0.0f;
                for (size_t p = 0; p < n; ++p) {
                    acc += a[i * n + p] * b[p * n + j];
                }
                c[i * n + j] = acc;
            }
        }
    }
    const u64 ns = now_ns() - t0;
    return make_result("gemm", reps, ns, bits_u64(c[0]) ^ bits_u64(c[count - 1]));
}

BenchResult run_axpy() {
    const size_t n = 262144;
    std::vector<f32> x = fill_pattern(n, 5);
    std::vector<f32> y = fill_pattern(n, 9);
    const u64 reps = 20;
    const u64 t0 = now_ns();
    for (u64 r = 0; r < reps; ++r) {
        for (size_t i = 0; i < n; ++i) {
            y[i] += 0.5f * x[i];
        }
    }
    const u64 ns = now_ns() - t0;
    return make_result("axpy", reps, ns, bits_u64(y[0]) ^ bits_u64(y[n - 1]));
}

struct Edge {
    u32 to;
    f32 weight;
};

struct Graph {
    u64 nodes;
    std::vector<std::vector<Edge>> adjacency;
};

Graph build_graph(u64 n) {
    Graph g;
    g.nodes = n;
    g.adjacency.resize(n);
    const u64 fanout = 8;
    for (u64 e = 0; e < n * fanout; ++e) {
        const u64 from = e / fanout;
        const u64 j = e % fanout;
        const u64 to = (from + 1ULL + j * 131ULL) % n;
        const f32 weight = static_cast<f32>(j % 7ULL) * 0.125f + 0.125f;
        g.adjacency[from].push_back(Edge{static_cast<u32>(to), weight});
    }
    return g;
}

std::vector<u64> bfs_distances(const Graph& g, u64 source) {
    const u64 n = g.nodes;
    const u64 unreachable = std::numeric_limits<u64>::max();
    std::vector<u64> dist(n, unreachable);
    std::vector<u64> queue(n, 0);
    dist[source] = 0;
    queue[0] = source;
    u64 head = 0;
    u64 tail = 1;
    while (head < tail) {
        const u64 u = queue[head++];
        const u64 next_hop = dist[u] + 1;
        for (const Edge& e : g.adjacency[u]) {
            const u64 v = e.to;
            if (dist[v] == unreachable) {
                dist[v] = next_hop;
                queue[tail++] = v;
            }
        }
    }
    return dist;
}

BenchResult run_bfs() {
    const u64 n = 4096;
    const Graph g = build_graph(n);
    const u64 reps = 8;
    const u64 t0 = now_ns();
    u64 acc = 0;
    for (u64 r = 0; r < reps; ++r) {
        const std::vector<u64> d = bfs_distances(g, (r * 37ULL) % n);
        acc += d[n - 1] + r;
    }
    const u64 ns = now_ns() - t0;
    return make_result("bfs", reps, ns, acc);
}

BenchResult run_spmv() {
    const u64 n = 4096;
    const Graph g = build_graph(n);
    const std::vector<f32> x = fill_pattern(n, 21);
    std::vector<f32> y(n, 0.0f);
    const u64 reps = 10;
    const u64 t0 = now_ns();
    u64 acc = 0;
    for (u64 r = 0; r < reps; ++r) {
        for (u64 u = 0; u < n; ++u) {
            f32 sum = 0.0f;
            for (const Edge& e : g.adjacency[u]) {
                sum += e.weight * x[e.to];
            }
            y[u] = sum;
        }
        const u64 h = bits_u64(y[0]) ^ bits_u64(y[n - 1]);
        acc += h + r;
    }
    const u64 ns = now_ns() - t0;
    return make_result("spmv", reps, ns, acc);
}

std::vector<f32> pagerank(const Graph& g, f32 damping, u64 iterations) {
    const u64 n = g.nodes;
    const f32 inv_n = 1.0f / static_cast<f32>(n);
    std::vector<f32> rank(n, inv_n);
    std::vector<f32> next(n, 0.0f);
    for (u64 it = 0; it < iterations; ++it) {
        std::fill(next.begin(), next.end(), 0.0f);
        f32 dangling = 0.0f;
        for (u64 u = 0; u < n; ++u) {
            const size_t deg = g.adjacency[u].size();
            if (deg == 0) {
                dangling += rank[u];
            } else {
                const f32 share = rank[u] / static_cast<f32>(deg);
                for (const Edge& e : g.adjacency[u]) {
                    next[e.to] += share;
                }
            }
        }
        const f32 base = (1.0f - damping) * inv_n + damping * dangling * inv_n;
        for (u64 v = 0; v < n; ++v) {
            rank[v] = base + damping * next[v];
        }
    }
    return rank;
}

BenchResult run_pagerank() {
    const u64 n = 2048;
    const Graph g = build_graph(n);
    const u64 reps = 2;
    const u64 t0 = now_ns();
    u64 acc = 0;
    for (u64 r = 0; r < reps; ++r) {
        const std::vector<f32> rank = pagerank(g, 0.85f, 20);
        acc += bits_u64(rank[0]) + r;
    }
    const u64 ns = now_ns() - t0;
    return make_result("pagerank", reps, ns, acc);
}

struct MemoryRecord {
    u64 id;
    std::vector<f32> embedding;
};

struct MemoryHit {
    u64 id;
    u64 index;
    f32 score;
};

f32 norm(const std::vector<f32>& v) {
    double sum = 0.0;
    for (f32 value : v) {
        const double d = static_cast<double>(value);
        sum += d * d;
    }
    return static_cast<f32>(std::sqrt(sum));
}

std::vector<MemoryHit> retrieve(const std::vector<MemoryRecord>& records, const std::vector<f32>& query, u64 k) {
    std::vector<MemoryHit> hits;
    if (k == 0 || records.empty()) return hits;
    const f32 qnorm = norm(query);
    hits.reserve(records.size());
    for (u64 i = 0; i < records.size(); ++i) {
        const std::vector<f32>& emb = records[i].embedding;
        f32 score = 0.0f;
        if (qnorm != 0.0f) {
            const f32 rnorm = norm(emb);
            if (rnorm != 0.0f) {
                f32 d = 0.0f;
                for (size_t j = 0; j < query.size(); ++j) {
                    d += query[j] * emb[j];
                }
                score = d / (qnorm * rnorm);
            }
        }
        hits.push_back(MemoryHit{records[i].id, i, score});
    }
    std::sort(hits.begin(), hits.end(), [](const MemoryHit& a, const MemoryHit& b) {
        if (a.score > b.score) return true;
        if (a.score < b.score) return false;
        return a.id < b.id;
    });
    if (hits.size() > k) hits.resize(static_cast<size_t>(k));
    return hits;
}

BenchResult run_memory() {
    const size_t dim = 64;
    const u64 count = 1024;
    std::vector<MemoryRecord> records;
    records.reserve(static_cast<size_t>(count));
    for (u64 idx = 0; idx < count; ++idx) {
        std::vector<f32> emb(dim, 0.0f);
        for (size_t j = 0; j < dim; ++j) {
            emb[j] = static_cast<f32>((idx * 3ULL + j) % 19ULL) * 0.0625f - 0.5f;
        }
        records.push_back(MemoryRecord{idx, std::move(emb)});
    }
    const std::vector<f32> query = fill_pattern(dim, 7);
    const u64 reps = 4;
    const u64 t0 = now_ns();
    u64 acc = 0;
    for (u64 r = 0; r < reps; ++r) {
        const std::vector<MemoryHit> hits = retrieve(records, query, 8);
        if (!hits.empty()) {
            acc += hits[0].id + static_cast<u64>(hits.size()) + r;
        }
    }
    const u64 ns = now_ns() - t0;
    return make_result("memory", reps, ns, acc);
}

struct TaskSpec {
    int32_t priority;
    u64 cost;
    std::vector<u32> deps;
};

struct Plan {
    std::vector<std::vector<u32>> waves;
    std::vector<u32> order;
};

u64 mix_work(u32 id, u64 iterations) {
    u64 x = static_cast<u64>(id) + 0x9E3779B97F4A7C15ULL;
    for (u64 i = 0; i < iterations; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    return x;
}

Plan make_plan(const std::vector<TaskSpec>& specs) {
    const size_t n = specs.size();
    std::vector<u64> indegree(n, 0);
    std::vector<std::vector<u32>> dependents(n);
    for (size_t i = 0; i < n; ++i) {
        for (u32 d : specs[i].deps) {
            indegree[i] += 1;
            dependents[d].push_back(static_cast<u32>(i));
        }
    }
    std::vector<u32> ready;
    for (size_t k = 0; k < n; ++k) {
        if (indegree[k] == 0) ready.push_back(static_cast<u32>(k));
    }
    Plan plan;
    while (!ready.empty()) {
        std::sort(ready.begin(), ready.end(), [&specs](u32 a, u32 b) {
            const int32_t pa = specs[a].priority;
            const int32_t pb = specs[b].priority;
            if (pa > pb) return true;
            if (pa < pb) return false;
            return a < b;
        });
        plan.waves.push_back(ready);
        for (u32 id : ready) plan.order.push_back(id);
        std::vector<u32> next;
        for (u32 id : ready) {
            for (u32 dependent : dependents[id]) {
                if (--indegree[dependent] == 0) next.push_back(dependent);
            }
        }
        ready.swap(next);
    }
    return plan;
}

std::vector<u64> execute_plan(const std::vector<TaskSpec>& specs, const Plan& plan) {
    std::vector<u64> results(specs.size(), 0);
    for (const auto& wave : plan.waves) {
        for (u32 id : wave) {
            results[id] = mix_work(id, specs[id].cost);
        }
    }
    return results;
}

BenchResult run_scheduler() {
    const u64 count = 512;
    std::vector<TaskSpec> specs;
    specs.reserve(static_cast<size_t>(count));
    for (u64 i = 0; i < count; ++i) {
        std::vector<u32> deps;
        const u64 group = i / 32;
        const u64 within = i % 32;
        if (group > 0) {
            deps.push_back(static_cast<u32>(i - 32));
            if (within < 16) {
                deps.push_back(static_cast<u32>(i - 32 + ((within + 1) % 32)));
            }
        }
        if (within >= 8) deps.push_back(static_cast<u32>(i - 8));
        specs.push_back(TaskSpec{static_cast<int32_t>(i % 7), 8, std::move(deps)});
    }
    const u64 reps = 4;
    const u64 t0 = now_ns();
    u64 acc = 0;
    for (u64 r = 0; r < reps; ++r) {
        const Plan plan = make_plan(specs);
        const std::vector<u64> results = execute_plan(specs, plan);
        acc += (results[0] ^ results[results.size() - 1]) + r;
    }
    const u64 ns = now_ns() - t0;
    return make_result("scheduler", reps, ns, acc);
}

struct Span {
    size_t parent;
    u64 duration;
    u64 start;
    bool ok;
};

std::vector<size_t> critical_path(const std::vector<Span>& spans) {
    const size_t n = spans.size();
    std::vector<u64> best(n);
    std::vector<size_t> next(n, NO_PARENT);
    for (size_t i = 0; i < n; ++i) best[i] = spans[i].duration;
    for (size_t child = n; child > 0; --child) {
        const size_t idx = child - 1;
        const size_t p = spans[idx].parent;
        if (p != NO_PARENT) {
            const u64 cand = spans[p].duration + best[idx];
            if (cand > best[p] || (cand == best[p] && idx < next[p])) {
                best[p] = cand;
                next[p] = idx;
            }
        }
    }
    size_t root = NO_PARENT;
    for (size_t r = 0; r < n; ++r) {
        if (spans[r].parent == NO_PARENT) {
            if (root == NO_PARENT || best[r] > best[root] || (best[r] == best[root] && r < root)) {
                root = r;
            }
        }
    }
    std::vector<size_t> path;
    for (size_t cur = root; cur != NO_PARENT; cur = next[cur]) path.push_back(cur);
    return path;
}

struct ReplayEvent {
    size_t id;
    u64 start;
    u64 duration;
    u32 depth;
};

std::vector<ReplayEvent> replay(const std::vector<Span>& spans) {
    const size_t n = spans.size();
    std::vector<u32> depth(n, 0);
    std::vector<ReplayEvent> events;
    events.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t pid = spans[i].parent;
        u32 d = 0;
        if (pid != NO_PARENT && pid < i) d = depth[pid] + 1;
        depth[i] = d;
        events.push_back(ReplayEvent{i, spans[i].start, spans[i].duration, d});
    }
    std::sort(events.begin(), events.end(), [](const ReplayEvent& a, const ReplayEvent& b) {
        if (a.start != b.start) return a.start < b.start;
        return a.id < b.id;
    });
    return events;
}

BenchResult run_trace() {
    const u64 count = 4096;
    std::vector<Span> spans;
    spans.reserve(static_cast<size_t>(count));
    for (u64 i = 0; i < count; ++i) {
        const size_t parent = i == 0 ? NO_PARENT : static_cast<size_t>((i - 1) / 2);
        spans.push_back(Span{parent, (i % 37) + 1, i * 10, (i % 11) != 0});
    }
    const u64 reps = 4;
    const u64 t0 = now_ns();
    u64 acc = 0;
    for (u64 r = 0; r < reps; ++r) {
        const std::vector<size_t> cp = critical_path(spans);
        const std::vector<ReplayEvent> ev = replay(spans);
        const u64 head = cp.empty() ? 0 : static_cast<u64>(cp[0]);
        acc += static_cast<u64>(cp.size()) + static_cast<u64>(ev.size()) + head + r;
    }
    const u64 ns = now_ns() - t0;
    return make_result("trace", reps, ns, acc);
}

void print_result(const BenchResult& r) {
    const u64 per = r.iterations > 0 ? r.ns / r.iterations : 0;
    std::cout << r.name << ": reps=" << r.iterations << " total_ns=" << r.ns
              << " ns_per_rep=" << per << " checksum=" << r.checksum << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : "";
    const std::vector<BenchResult> results = {
        run_gemm(), run_axpy(), run_bfs(), run_spmv(),
        run_pagerank(), run_memory(), run_scheduler(), run_trace(),
    };
    std::cout << "NeuroRuntime C++ benchmarks (ns, lower is better)\n";
    for (const BenchResult& r : results) {
        if (filter.empty() || r.name == filter) print_result(r);
    }
    return 0;
}
