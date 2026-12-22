// GraphNet forward throughput: positions per second by batch size, on one thread and on many
// (each thread its own scratch and batch, as search and self-play run it).
//
//   graphnet_bench [--weights FILE] [--attention N] [--batches 1,8,64,256,1024]
//                  [--threads 1,12] [--backend portable|blas|both] [--mixing sparse|dense|both]
//                  [--chunk N] [--seconds S]
//
// Without --weights it times random weights of graphnet.PROPOSED_SIZES and GraphConfig's
// defaults (d 64, h 64, dg 128, depth 6, head 144), with --attention N attention layers. Inputs
// are random (the forward pass costs the same for any values). Columns per thread count:
// positions per second (wall clock, all threads) and thread-CPU microseconds per position.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

#include "catan/graphnet.h"
#include "graph_testing.h"

using namespace catan;
using Clock = std::chrono::steady_clock;

namespace {

std::vector<int> ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream in(s);
    std::string item;
    while (std::getline(in, item, ',')) out.push_back(std::stoi(item));
    return out;
}

double thread_cpu_seconds() {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

struct Rate {
    double wall;     // positions per second, all threads together
    double cpu_us;   // CPU microseconds per position (thread CPU time: what a loaded machine
                     // cannot inflate by preempting the benchmark)
};

// Positions per second with `threads` threads each running batches of `batch` for `seconds`.
Rate measure(const GraphNet& net, int batch, int threads, double seconds) {
    const int n = net.input_size(), m = net.mask_size();
    std::atomic<bool> go{false}, stop{false};
    std::atomic<int> ready{0};
    std::vector<long> done(threads, 0);
    std::vector<double> cpu(threads, 0.0);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            std::vector<float> x(static_cast<size_t>(batch) * n);
            for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>((i * 2654435761u + t) % 1000) / 1000.0f;
            std::vector<float> logits(static_cast<size_t>(batch) * m), value(batch);
            GraphNet::Scratch scratch;
            net.forward(x.data(), batch, logits.data(), value.data(), scratch);  // warm up
            ++ready;
            while (!go.load()) std::this_thread::yield();
            long count = 0;
            const double c0 = thread_cpu_seconds();
            while (!stop.load(std::memory_order_relaxed)) {
                net.forward(x.data(), batch, logits.data(), value.data(), scratch);
                count += batch;
            }
            done[t] = count;
            cpu[t] = thread_cpu_seconds() - c0;
        });
    }
    while (ready.load() < threads) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto t0 = Clock::now();
    go = true;
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop = true;
    for (auto& th : pool) th.join();
    const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
    long total = 0;
    double cpu_total = 0;
    for (int t = 0; t < threads; ++t) {
        total += done[t];
        cpu_total += cpu[t];
    }
    return {total / dt, 1e6 * cpu_total / total};
}

}  // namespace

int main(int argc, char** argv) {
    std::string weights, backend = "both", mixing = "sparse";
    int attention = 0, chunk = 0;
    double seconds = 1.0;
    std::vector<int> batches = {1, 8, 64, 256, 1024};
    std::vector<int> threads = {1, static_cast<int>(std::thread::hardware_concurrency())};
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string f = argv[i], v = argv[i + 1];
        if (f == "--weights") weights = v;
        else if (f == "--attention") attention = std::stoi(v);
        else if (f == "--batches") batches = ints(v);
        else if (f == "--threads") threads = ints(v);
        else if (f == "--backend") backend = v;
        else if (f == "--mixing") mixing = v;
        else if (f == "--chunk") chunk = std::stoi(v);
        else if (f == "--seconds") seconds = std::stod(v);
        else {
            std::fprintf(stderr, "unknown flag %s\n", f.c_str());
            return 2;
        }
    }
    std::vector<uint8_t> bytes;
    if (weights.empty()) {
        auto spec = graph_testing::Spec::proposed();
        spec.attention_layers = attention;
        bytes = graph_testing::random_file(spec, 1).bytes;
    } else {
        std::ifstream in(weights, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    GraphNet net = GraphNet::parse(bytes.data(), bytes.size());
    if (chunk) net.set_chunk(chunk);
    GraphNet::blas_single_threaded();
    const auto& c = net.config();
    std::printf("GraphNet d=%d h=%d dg=%d depth=%d head=%d attention=%d inputs=%d mask=%d; "
                "%.2f M multiply-adds per position; chunk %d\n",
                c.width, c.hidden, c.global_width, c.depth, c.head, c.attention_layers,
                net.input_size(), net.mask_size(), net.macs_per_position() / 1e6, net.chunk());
    std::vector<GraphNet::Backend> backends;
    if (backend != "blas") backends.push_back(GraphNet::Backend::portable);
    if (backend != "portable" && GraphNet::blas_available()) backends.push_back(GraphNet::Backend::blas);
    std::vector<GraphNet::Mixing> mixings;
    if (mixing != "dense") mixings.push_back(GraphNet::Mixing::sparse);
    if (mixing != "sparse") mixings.push_back(GraphNet::Mixing::dense);
    std::printf("%-9s %-7s %6s", "backend", "mixing", "batch");
    for (int t : threads) std::printf(" %10s%-3d %8s", "pos/s x", t, "cpu-us");
    std::printf("\n");
    for (auto b : backends) {
        net.set_backend(b);
        for (auto mx : mixings) {
            net.set_mixing(mx);
            for (int batch : batches) {
                std::printf("%-9s %-7s %6d", b == GraphNet::Backend::blas ? "blas" : "portable",
                            mx == GraphNet::Mixing::dense ? "dense" : "sparse", batch);
                for (int t : threads) {
                    const Rate r = measure(net, batch, t, seconds);
                    std::printf(" %13.0f %8.1f", r.wall, r.cpu_us);
                    std::fflush(stdout);
                }
                std::printf("\n");
            }
        }
    }
    return 0;
}
