/**
 * OpenMP Benchmark Harness
 * 
 * Automated performance testing for the Monte Carlo Path Tracer.
 * Tests strong scaling, weak scaling, scheduling policies, and chunk sizes.
 * 
 * Output: benchmark_results.csv + console summary with Amdahl's Law validation
 * 
 * Usage:
 *   ./benchmark                              # Default: 400x300, 16 spp, 3 runs
 *   ./benchmark --width 800 --height 600     # Custom resolution
 *   ./benchmark --spp 32 --runs 5            # Higher quality, more runs
 *   ./benchmark --max-threads 16             # For 16-core machines
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <chrono>

#include "renderer/path_tracer.h"
#include "scene/scene.h"
#include "core/timer.h"

#ifdef HAS_OPENMP
#include <omp.h>
#endif

// Forward declaration
Scene create_cornell_box(int width, int height);

// ── Configuration ─────────────────────────────────────────────────────

struct BenchmarkConfig {
    int width = 400;
    int height = 300;
    int spp = 16;
    int max_depth = 5;
    uint32_t seed = 42;
    int num_runs = 3;        // Statistical confidence
    int max_threads = 0;     // 0 = auto-detect
    std::string output_csv = "benchmark_results.csv";
};

// ── Result Structures ─────────────────────────────────────────────────

struct BenchmarkResult {
    std::string test_name;
    int threads;
    std::string schedule;
    int chunk_size;
    int width;
    int height;

    // Per-run timings
    std::vector<double> times;

    // Computed statistics
    double mean_time = 0.0;
    double stddev_time = 0.0;
    double min_time = 0.0;
    double max_time = 0.0;

    // Derived metrics (set after computing)
    double speedup = 0.0;
    double efficiency = 0.0;
    double throughput = 0.0;  // pixels/sec
};

// ── Helper: Compute Statistics ────────────────────────────────────────

void compute_statistics(BenchmarkResult& r) {
    int n = static_cast<int>(r.times.size());
    if (n == 0) return;

    double sum = 0.0;
    for (double t : r.times) sum += t;
    r.mean_time = sum / n;

    double sq_sum = 0.0;
    for (double t : r.times) {
        sq_sum += (t - r.mean_time) * (t - r.mean_time);
    }
    r.stddev_time = (n > 1) ? std::sqrt(sq_sum / (n - 1)) : 0.0;

    r.min_time = *std::min_element(r.times.begin(), r.times.end());
    r.max_time = *std::max_element(r.times.begin(), r.times.end());
}

// ── Helper: Run a Single Render ───────────────────────────────────────

double run_render(const std::string& device, int threads,
                  const std::string& schedule, int chunk,
                  int width, int height, int spp, int max_depth, uint32_t seed) {
    Scene scene = create_cornell_box(width, height);

    RenderSettings settings;
    settings.width = width;
    settings.height = height;
    settings.samples_per_pixel = spp;
    settings.max_depth = max_depth;
    settings.seed = seed;
    settings.device = device;
    settings.verbose = false;
    settings.output_file = "benchmark_tmp.ppm";
    settings.num_threads = threads;
    settings.schedule_policy = schedule;
    settings.schedule_chunk_size = chunk;

    auto tracer = create_path_tracer(device);

    Timer timer;
    timer.start();
    auto image = tracer->render(scene, settings);
    timer.stop();

    return timer.elapsed_seconds();
}

// ── Test 1: Strong Scaling ────────────────────────────────────────────

std::vector<BenchmarkResult> test_strong_scaling(const BenchmarkConfig& cfg,
                                                  double baseline_time) {
    std::vector<BenchmarkResult> results;

#ifdef HAS_OPENMP
    int max_t = (cfg.max_threads > 0) ? cfg.max_threads : omp_get_max_threads();
#else
    int max_t = 1;
#endif

    // Generate thread counts: 1, 2, 4, ... up to max
    std::vector<int> thread_counts;
    for (int t = 1; t <= max_t; t *= 2) {
        thread_counts.push_back(t);
    }
    if (thread_counts.back() != max_t && max_t > 1) {
        thread_counts.push_back(max_t);
    }

    std::cout << "\n[Test 1] Strong Scaling (fixed " << cfg.width << "x" << cfg.height
              << ", " << cfg.spp << " spp)\n";
    std::cout << std::string(60, '-') << "\n";

    for (int threads : thread_counts) {
        BenchmarkResult r;
        r.test_name = "strong_scaling";
        r.threads = threads;
        r.schedule = "guided";
        r.chunk_size = 64;
        r.width = cfg.width;
        r.height = cfg.height;

        for (int run = 0; run < cfg.num_runs; ++run) {
            double time = run_render("omp", threads, "guided", 64,
                                     cfg.width, cfg.height, cfg.spp, cfg.max_depth, cfg.seed);
            r.times.push_back(time);
        }

        compute_statistics(r);
        r.speedup = baseline_time / r.mean_time;
        r.efficiency = r.speedup / threads;
        r.throughput = (cfg.width * cfg.height) / r.mean_time;

        results.push_back(r);

        std::cout << "  " << std::setw(2) << threads << " thread(s): "
                  << std::fixed << std::setprecision(3) << r.mean_time << "s"
                  << " +/- " << std::setprecision(4) << r.stddev_time << "s"
                  << "  | speedup: " << std::setprecision(2) << r.speedup << "x"
                  << "  | efficiency: " << std::setprecision(1) << (100 * r.efficiency) << "%\n";
    }

    return results;
}

// ── Test 2: Weak Scaling ──────────────────────────────────────────────

std::vector<BenchmarkResult> test_weak_scaling(const BenchmarkConfig& cfg) {
    std::vector<BenchmarkResult> results;

#ifdef HAS_OPENMP
    int max_t = (cfg.max_threads > 0) ? cfg.max_threads : omp_get_max_threads();
#else
    int max_t = 1;
#endif

    int base_width = 200;
    int base_height = 150;
    int base_pixels = base_width * base_height;

    std::vector<int> thread_counts;
    for (int t = 1; t <= max_t; t *= 2) {
        thread_counts.push_back(t);
    }

    std::cout << "\n[Test 2] Weak Scaling (constant work/thread = "
              << base_pixels << " pixels/thread)\n";
    std::cout << std::string(60, '-') << "\n";

    for (int threads : thread_counts) {
        int total_pixels = base_pixels * threads;
        // Maintain 4:3 aspect ratio
        int w = static_cast<int>(std::sqrt(total_pixels * 4.0 / 3.0));
        int h = w * 3 / 4;
        if (h < 1) h = 1;

        BenchmarkResult r;
        r.test_name = "weak_scaling";
        r.threads = threads;
        r.schedule = "guided";
        r.chunk_size = 64;
        r.width = w;
        r.height = h;

        for (int run = 0; run < cfg.num_runs; ++run) {
            double time = run_render("omp", threads, "guided", 64,
                                     w, h, cfg.spp, cfg.max_depth, cfg.seed);
            r.times.push_back(time);
        }

        compute_statistics(r);
        r.throughput = (w * h) / r.mean_time;

        results.push_back(r);

        std::cout << "  " << std::setw(2) << threads << " thread(s) ("
                  << w << "x" << h << "): "
                  << std::fixed << std::setprecision(3) << r.mean_time << "s"
                  << " +/- " << std::setprecision(4) << r.stddev_time << "s\n";
    }

    return results;
}

// ── Test 3: Scheduling Policy Comparison ──────────────────────────────

std::vector<BenchmarkResult> test_scheduling(const BenchmarkConfig& cfg,
                                             double baseline_time) {
    std::vector<BenchmarkResult> results;

#ifdef HAS_OPENMP
    int test_threads = (cfg.max_threads > 0) ? cfg.max_threads : omp_get_max_threads();
#else
    int test_threads = 1;
#endif

    std::vector<std::string> policies = {"static", "dynamic", "guided"};

    std::cout << "\n[Test 3] Scheduling Policies (" << test_threads << " threads)\n";
    std::cout << std::string(60, '-') << "\n";

    for (const auto& policy : policies) {
        BenchmarkResult r;
        r.test_name = "scheduling";
        r.threads = test_threads;
        r.schedule = policy;
        r.chunk_size = 64;
        r.width = cfg.width;
        r.height = cfg.height;

        for (int run = 0; run < cfg.num_runs; ++run) {
            double time = run_render("omp", test_threads, policy, 64,
                                     cfg.width, cfg.height, cfg.spp, cfg.max_depth, cfg.seed);
            r.times.push_back(time);
        }

        compute_statistics(r);
        r.speedup = baseline_time / r.mean_time;
        r.efficiency = r.speedup / test_threads;

        results.push_back(r);

        std::cout << "  " << std::setw(8) << std::left << policy << ": "
                  << std::fixed << std::setprecision(3) << r.mean_time << "s"
                  << " +/- " << std::setprecision(4) << r.stddev_time << "s"
                  << "  | speedup: " << std::setprecision(2) << r.speedup << "x\n";
    }

    return results;
}

// ── Test 4: Chunk Size Tuning ─────────────────────────────────────────

std::vector<BenchmarkResult> test_chunk_sizes(const BenchmarkConfig& cfg,
                                              double baseline_time) {
    std::vector<BenchmarkResult> results;

#ifdef HAS_OPENMP
    int test_threads = (cfg.max_threads > 0) ? cfg.max_threads : omp_get_max_threads();
#else
    int test_threads = 1;
#endif

    std::vector<int> chunk_sizes = {1, 16, 32, 64, 128, 256, 512};

    std::cout << "\n[Test 4] Chunk Size Tuning (guided, " << test_threads << " threads)\n";
    std::cout << std::string(60, '-') << "\n";

    for (int chunk : chunk_sizes) {
        BenchmarkResult r;
        r.test_name = "chunk_size";
        r.threads = test_threads;
        r.schedule = "guided";
        r.chunk_size = chunk;
        r.width = cfg.width;
        r.height = cfg.height;

        for (int run = 0; run < cfg.num_runs; ++run) {
            double time = run_render("omp", test_threads, "guided", chunk,
                                     cfg.width, cfg.height, cfg.spp, cfg.max_depth, cfg.seed);
            r.times.push_back(time);
        }

        compute_statistics(r);
        r.speedup = baseline_time / r.mean_time;

        results.push_back(r);

        std::cout << "  chunk=" << std::setw(4) << chunk << ": "
                  << std::fixed << std::setprecision(3) << r.mean_time << "s"
                  << " +/- " << std::setprecision(4) << r.stddev_time << "s"
                  << "  | speedup: " << std::setprecision(2) << r.speedup << "x\n";
    }

    return results;
}

// ── CSV Export ─────────────────────────────────────────────────────────

void export_csv(const std::string& filename,
                const std::vector<BenchmarkResult>& strong,
                const std::vector<BenchmarkResult>& weak,
                const std::vector<BenchmarkResult>& sched,
                const std::vector<BenchmarkResult>& chunks) {
    std::ofstream csv(filename);
    if (!csv.is_open()) {
        std::cerr << "Error: Could not open " << filename << " for writing\n";
        return;
    }

    csv << "test,threads,schedule,chunk,width,height,mean_time,stddev,min_time,max_time,speedup,efficiency,throughput\n";

    auto write_results = [&](const std::vector<BenchmarkResult>& results) {
        for (const auto& r : results) {
            csv << r.test_name << ","
                << r.threads << ","
                << r.schedule << ","
                << r.chunk_size << ","
                << r.width << ","
                << r.height << ","
                << std::fixed << std::setprecision(6)
                << r.mean_time << ","
                << r.stddev_time << ","
                << r.min_time << ","
                << r.max_time << ","
                << std::setprecision(3)
                << r.speedup << ","
                << r.efficiency << ","
                << std::setprecision(0) << r.throughput << "\n";
        }
    };

    write_results(strong);
    write_results(weak);
    write_results(sched);
    write_results(chunks);

    csv.close();
    std::cout << "\nResults exported to: " << filename << "\n";
}

// ── Summary with Amdahl's Law Validation ──────────────────────────────

void print_summary(const std::vector<BenchmarkResult>& strong_results,
                   double baseline_time) {
    std::cout << "\n============================================================\n";
    std::cout << "                    BENCHMARK SUMMARY\n";
    std::cout << "============================================================\n\n";

    // Strong Scaling Table
    std::cout << "Strong Scaling Results:\n";
    std::cout << " Threads |  Time (s) | Speedup | Efficiency | Throughput\n";
    std::cout << " --------|-----------|---------|------------|------------\n";

    for (const auto& r : strong_results) {
        printf(" %7d | %9.3f | %5.2fx  | %8.1f%%   | %.0f px/s\n",
               r.threads, r.mean_time, r.speedup, 100 * r.efficiency, r.throughput);
    }

    // Amdahl's Law Validation
    if (strong_results.size() >= 2) {
        std::cout << "\nAmdahl's Law Validation:\n";

        // Estimate parallel fraction from 2-thread speedup (if available)
        double s2 = strong_results[1].speedup;
        int n2 = strong_results[1].threads;
        // Amdahl: S = 1/((1-p) + p/n) → p = n*(S-1) / (S*(n-1))
        double p = (n2 > 1 && s2 > 0) ? (n2 * (s2 - 1.0)) / (s2 * (n2 - 1.0)) : 0.911;

        std::cout << "  Estimated parallel fraction (p): " 
                  << std::fixed << std::setprecision(1) << (100 * p) << "%\n";
        std::cout << "  (Profiling predicted: 91.1%)\n\n";

        std::cout << "  Threads | Predicted | Actual | Match\n";
        std::cout << "  --------|-----------|--------|------\n";
        for (const auto& r : strong_results) {
            double predicted = 1.0 / ((1.0 - p) + p / r.threads);
            double match = (predicted > 0) ? (100.0 * r.speedup / predicted) : 0.0;
            printf("  %7d | %7.2fx  | %5.2fx | %5.1f%%\n",
                   r.threads, predicted, r.speedup, match);
        }
    }

    std::cout << "\n============================================================\n";
    std::cout << "Serial baseline: " << std::fixed << std::setprecision(3) << baseline_time << "s\n";
    if (!strong_results.empty()) {
        const auto& best = strong_results.back();
        std::cout << "Best parallel:   " << best.mean_time << "s (" 
                  << std::setprecision(2) << best.speedup << "x speedup, "
                  << std::setprecision(1) << (100 * best.efficiency) << "% efficiency)\n";
    }
    std::cout << "============================================================\n";
}

// ── Main ──────────────────────────────────────────────────────────────

BenchmarkConfig parse_benchmark_args(int argc, char* argv[]) {
    BenchmarkConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--width" && i + 1 < argc)       cfg.width = std::stoi(argv[++i]);
        else if (arg == "--height" && i + 1 < argc)  cfg.height = std::stoi(argv[++i]);
        else if (arg == "--spp" && i + 1 < argc)     cfg.spp = std::stoi(argv[++i]);
        else if (arg == "--depth" && i + 1 < argc)   cfg.max_depth = std::stoi(argv[++i]);
        else if (arg == "--runs" && i + 1 < argc)    cfg.num_runs = std::stoi(argv[++i]);
        else if (arg == "--max-threads" && i + 1 < argc) cfg.max_threads = std::stoi(argv[++i]);
        else if (arg == "--output" && i + 1 < argc)  cfg.output_csv = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: benchmark [options]\n\n";
            std::cout << "  --width <int>        Image width (default: 400)\n";
            std::cout << "  --height <int>       Image height (default: 300)\n";
            std::cout << "  --spp <int>          Samples per pixel (default: 16)\n";
            std::cout << "  --depth <int>        Max ray depth (default: 5)\n";
            std::cout << "  --runs <int>         Runs per config (default: 3)\n";
            std::cout << "  --max-threads <int>  Max thread count (default: auto)\n";
            std::cout << "  --output <path>      CSV output file (default: benchmark_results.csv)\n";
            exit(0);
        }
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            exit(1);
        }
    }
    return cfg;
}

int main(int argc, char* argv[]) {
    BenchmarkConfig cfg = parse_benchmark_args(argc, argv);

    std::cout << "============================================================\n";
    std::cout << "   OpenMP Benchmark Suite - Monte Carlo Path Tracer\n";
    std::cout << "   Phase 2: CPU Multi-threading Performance Analysis\n";
    std::cout << "============================================================\n\n";

    std::cout << "Configuration:\n";
    std::cout << "  Resolution:  " << cfg.width << "x" << cfg.height << "\n";
    std::cout << "  SPP:         " << cfg.spp << "\n";
    std::cout << "  Max depth:   " << cfg.max_depth << "\n";
    std::cout << "  Runs/config: " << cfg.num_runs << "\n";
    std::cout << "  Seed:        " << cfg.seed << "\n";

#ifdef HAS_OPENMP
    int max_t = (cfg.max_threads > 0) ? cfg.max_threads : omp_get_max_threads();
    std::cout << "  Max threads: " << max_t << "\n";
#else
    std::cout << "  Max threads: 1 (OpenMP not available)\n";
#endif

    // ── Serial Baseline ──────────────────────────────────────────
    std::cout << "\n[Baseline] Serial CPU render...\n";
    std::vector<double> baseline_times;
    for (int run = 0; run < cfg.num_runs; ++run) {
        double t = run_render("cpu", 1, "static", 1,
                              cfg.width, cfg.height, cfg.spp, cfg.max_depth, cfg.seed);
        baseline_times.push_back(t);
    }
    double baseline_sum = 0.0;
    for (double t : baseline_times) baseline_sum += t;
    double baseline_time = baseline_sum / baseline_times.size();
    std::cout << "  Baseline: " << std::fixed << std::setprecision(3) << baseline_time << "s"
              << " (mean of " << cfg.num_runs << " runs)\n";

    // ── Run All Tests ────────────────────────────────────────────
    auto strong_results = test_strong_scaling(cfg, baseline_time);
    auto weak_results = test_weak_scaling(cfg);
    auto sched_results = test_scheduling(cfg, baseline_time);
    auto chunk_results = test_chunk_sizes(cfg, baseline_time);

    // ── Export CSV ────────────────────────────────────────────────
    export_csv(cfg.output_csv, strong_results, weak_results, sched_results, chunk_results);

    // ── Summary ──────────────────────────────────────────────────
    print_summary(strong_results, baseline_time);

    return 0;
}
