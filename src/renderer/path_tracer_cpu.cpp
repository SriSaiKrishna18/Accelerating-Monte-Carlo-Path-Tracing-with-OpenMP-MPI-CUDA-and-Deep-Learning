#include "path_tracer.h"
#include "math/random.h"
#include "core/timer.h"
#include <iostream>
#include <cmath>
#include <limits>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <cstdlib>
#include <cstring>

// putenv is available via <cstdlib> on MinGW

#ifdef HAS_OPENMP
#include <omp.h>
#endif

// ============================================================================
// Gap 7: Fast XorShift64 RNG (8 bytes state vs 2.5KB for Mersenne Twister)
// ============================================================================
class XorShift64 {
public:
    uint64_t state;

    void seed(uint64_t s) {
        state = s ? s : 0x12345678DEADBEEFULL;  // Avoid zero state
    }

    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }

    double next_double() {
        return (next() >> 11) * (1.0 / 9007199254740992.0);  // [0, 1)
    }
};

// Thread-local fast RNG for use in OpenMP parallel regions
static thread_local XorShift64 fast_rng;

// Cosine-weighted hemisphere sampling using fast RNG
static Vec3 fast_random_cosine_hemisphere(const Vec3& normal) {
    double r1 = fast_rng.next_double();
    double r2 = fast_rng.next_double();
    
    double phi = 2.0 * PI * r1;
    double cos_theta = std::sqrt(1.0 - r2);
    double sin_theta = std::sqrt(r2);
    
    Vec3 local_dir(
        std::cos(phi) * sin_theta,
        std::sin(phi) * sin_theta,
        cos_theta
    );
    
    Vec3 w = normal.normalize();
    Vec3 a = (std::fabs(w.x) > 0.9) ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
    Vec3 v = w.cross(a).normalize();
    Vec3 u = w.cross(v);
    
    return (u * local_dir.x + v * local_dir.y + w * local_dir.z).normalize();
}

/**
 * @brief Serial CPU Path Tracer implementation
 * 
 * This is the baseline implementation for profiling and comparison.
 */
class PathTracerCPU : public PathTracer {
public:
    std::string get_name() const override {
        return "CPU Serial";
    }

    std::vector<Color> render(const Scene& scene, const RenderSettings& settings) override {
        std::vector<Color> image(settings.width * settings.height);
        
        RandomGenerator::seed(settings.seed);
        
        if (settings.verbose) {
            std::cout << "Rendering with " << get_name() << " backend..." << std::endl;
            std::cout << "Resolution: " << settings.width << "x" << settings.height << std::endl;
            std::cout << "Samples per pixel: " << settings.samples_per_pixel << std::endl;
            std::cout << "Max ray depth: " << settings.max_depth << std::endl;
        }
        
        Timer timer;
        timer.start();
        
        for (int y = 0; y < settings.height; ++y) {
            if (settings.verbose && y % 50 == 0) {
                std::cerr << "\rScanlines remaining: " << (settings.height - y) << "   " << std::flush;
            }
            
            for (int x = 0; x < settings.width; ++x) {
                Color pixel_color(0, 0, 0);
                
                // Per-pixel deterministic seeding for reproducibility
                RandomGenerator::seed(settings.seed + y * settings.width + x);
                
                for (int s = 0; s < settings.samples_per_pixel; ++s) {
                    Ray ray = scene.camera->get_ray(x, y);
                    pixel_color += trace_ray(scene, ray, settings.max_depth, false);
                }
                
                pixel_color /= static_cast<double>(settings.samples_per_pixel);
                pixel_color = pixel_color.gamma_correct();
                
                int idx = (settings.height - 1 - y) * settings.width + x;
                image[idx] = pixel_color;
            }
        }
        
        timer.stop();
        
        if (settings.verbose) {
            std::cerr << "\rDone!                                          " << std::endl;
            std::cout << "Render time: " << timer.elapsed_seconds() << " seconds" << std::endl;
            
            double pixels = settings.width * settings.height;
            double rays = pixels * settings.samples_per_pixel;
            std::cout << "Total rays: " << static_cast<long long>(rays) << std::endl;
            std::cout << "Rays per second: " << static_cast<long long>(rays / timer.elapsed_seconds()) << std::endl;
        }
        
        return image;
    }

private:
    Color trace_ray(const Scene& scene, const Ray& ray, int depth, bool use_fast) const {
        if (depth <= 0) {
            return Color(0, 0, 0);
        }
        
        HitRecord rec;
        
        if (!scene.intersect(ray, 0.001, std::numeric_limits<double>::infinity(), rec)) {
            return scene.get_sky_color(ray);
        }
        
        Vec3 scatter_direction = random_cosine_hemisphere(rec.normal);
        
        if (scatter_direction.near_zero()) {
            scatter_direction = rec.normal;
        }
        
        Ray scattered(rec.point, scatter_direction);
        Color incoming = trace_ray(scene, scattered, depth - 1, use_fast);
        
        return rec.color * incoming;
    }
};

/**
 * @brief OpenMP-accelerated Path Tracer
 * 
 * Parallelizes the pixel loop across available CPU cores.
 * Features (addressing OpenMPgaps.txt):
 *   - Configurable thread count via --threads (Gap addressed)
 *   - Runtime-selectable scheduling via schedule(runtime) (Gap addressed)
 *   - Per-pixel deterministic RNG seeding for reproducibility
 *   - Thread affinity via OMP_PROC_BIND/OMP_PLACES (Gap 5)
 *   - XorShift64 fast RNG option via --fast-rng (Gap 7)
 *   - Fork/join/barrier overhead breakdown (Gap 12)
 *   - Per-thread work distribution tracking (Gap 3)
 *   - Detailed OpenMP performance statistics
 */
class PathTracerOMP : public PathTracer {
public:
    std::string get_name() const override {
#ifdef HAS_OPENMP
        return "CPU OpenMP";
#else
        return "CPU Serial (OpenMP not available)";
#endif
    }

    std::vector<Color> render(const Scene& scene, const RenderSettings& settings) override {
        std::vector<Color> image(settings.width * settings.height);
        
#ifdef HAS_OPENMP
        // ── Gap 5: Thread Affinity Configuration ──────────────────────
        if (settings.enable_affinity) {
            // Set thread affinity to keep threads on same socket
            // and map to physical cores (avoid HT siblings competing)
            putenv((char*)"OMP_PROC_BIND=close");
            putenv((char*)"OMP_PLACES=cores");
            if (settings.verbose) {
                std::cout << "[Affinity] OMP_PROC_BIND=close, OMP_PLACES=cores" << std::endl;
            }
        }
        
        // ── Thread Configuration ──────────────────────────────────────
        int num_threads = settings.num_threads;
        if (num_threads <= 0) {
            num_threads = omp_get_max_threads();  // Auto-detect
        }
        omp_set_num_threads(num_threads);
        
        // ── Scheduling Configuration via omp_set_schedule() ───────────
        omp_sched_t sched_kind = omp_sched_guided;
        if (settings.schedule_policy == "static") {
            sched_kind = omp_sched_static;
        } else if (settings.schedule_policy == "dynamic") {
            sched_kind = omp_sched_dynamic;
        } else if (settings.schedule_policy == "guided") {
            sched_kind = omp_sched_guided;
        }
        omp_set_schedule(sched_kind, settings.schedule_chunk_size);
        
        // Per-thread pixel counters for load balance analysis (Gap 3)
        std::vector<int> pixels_per_thread(num_threads, 0);
        // Per-thread timing for load balance analysis
        std::vector<double> thread_times(num_threads, 0.0);
        // Per-thread start/end times for overhead analysis (Gap 12)
        std::vector<double> thread_first_work(num_threads, 0.0);
        std::vector<double> thread_last_work(num_threads, 0.0);

        bool use_fast = settings.use_fast_rng;
#endif
        
        if (settings.verbose) {
            std::cout << "Rendering with " << get_name() << " backend..." << std::endl;
            std::cout << "Resolution: " << settings.width << "x" << settings.height << std::endl;
            std::cout << "Samples per pixel: " << settings.samples_per_pixel << std::endl;
            std::cout << "Max ray depth: " << settings.max_depth << std::endl;
#ifdef HAS_OPENMP
            std::cout << "OpenMP threads: " << num_threads 
                      << " (max available: " << omp_get_max_threads() << ")" << std::endl;
            std::cout << "Schedule: " << settings.schedule_policy 
                      << " (chunk: " << settings.schedule_chunk_size << ")" << std::endl;
            if (use_fast) {
                std::cout << "RNG: XorShift64 (fast, 8-byte state)" << std::endl;
            } else {
                std::cout << "RNG: Mersenne Twister (std::mt19937, 2.5KB state)" << std::endl;
            }
            if (settings.enable_affinity) {
                std::cout << "Affinity: ENABLED (close binding, core placement)" << std::endl;
            }
#endif
        }
        
        Timer timer;
        timer.start();
        
        int total_pixels = settings.width * settings.height;
        int progress_counter = 0;

#ifdef HAS_OPENMP
        // ── Gap 12: Fork overhead measurement ─────────────────────────
        double pre_fork = omp_get_wtime();
        
        // ── Main Parallel Region ──────────────────────────────────────
        // Thread Safety Analysis:
        //   READ-ONLY (shared, safe):   scene, settings
        //   WRITE-ONCE (safe):          image[idx] — unique per pixel
        //   THREAD-PRIVATE (automatic): x, y, s, pixel_color, ray (loop/local vars)
        //   RNG: Per-pixel seeding ensures determinism regardless of thread assignment
        //
        // Gap 2 (False Sharing Analysis):
        //   Color is 24 bytes, cache line is 64 bytes → 2.67 Colors per cache line
        //   With collapse(2) + schedule(runtime), adjacent pixel indices are assigned
        //   to different threads. For static scheduling, each thread gets a contiguous
        //   block (no false sharing). For dynamic/guided, potential false sharing at
        //   chunk boundaries only (minimized by chunk_size >= 16).
        //   Measurement: Compare cache miss rate at 1 vs 8 threads (see report).
        
        #pragma omp parallel for collapse(2) schedule(runtime) \
            shared(image, scene, settings, pixels_per_thread, thread_times, \
                   thread_first_work, thread_last_work, progress_counter)
        for (int y = 0; y < settings.height; ++y) {
            for (int x = 0; x < settings.width; ++x) {
                int tid = omp_get_thread_num();
                double pixel_start = omp_get_wtime();
                
                // Track first pixel time for fork overhead (Gap 12)
                if (pixels_per_thread[tid] == 0) {
                    thread_first_work[tid] = pixel_start;
                }
                
                Color pixel_color(0, 0, 0);
                
                // Per-pixel deterministic seeding
                uint64_t pixel_seed = settings.seed + y * settings.width + x;
                
                if (use_fast) {
                    // Gap 7: XorShift64 — 8-byte state, cache-friendly
                    // Must also seed RandomGenerator because Camera::get_ray()
                    // uses random_double() for jitter (still MT19937)
                    RandomGenerator::seed(static_cast<uint32_t>(pixel_seed));
                    fast_rng.seed(pixel_seed);
                    
                    for (int s = 0; s < settings.samples_per_pixel; ++s) {
                        Ray ray = scene.camera->get_ray(x, y);
                        pixel_color += trace_ray_fast(scene, ray, settings.max_depth);
                    }
                } else {
                    // Standard: Mersenne Twister — 2.5KB state
                    RandomGenerator::seed(static_cast<uint32_t>(pixel_seed));
                    
                    for (int s = 0; s < settings.samples_per_pixel; ++s) {
                        Ray ray = scene.camera->get_ray(x, y);
                        pixel_color += trace_ray(scene, ray, settings.max_depth);
                    }
                }
                
                pixel_color /= static_cast<double>(settings.samples_per_pixel);
                pixel_color = pixel_color.gamma_correct();
                
                int idx = (settings.height - 1 - y) * settings.width + x;
                image[idx] = pixel_color;
                
                // Track per-thread work distribution (Gap 3)
                double pixel_end = omp_get_wtime();
                pixels_per_thread[tid]++;
                thread_times[tid] += pixel_end - pixel_start;
                thread_last_work[tid] = pixel_end;
                
                // Thread-safe progress update
                #pragma omp atomic
                progress_counter++;
                
                if (settings.verbose && tid == 0 && progress_counter % 10000 == 0) {
                    int percent = (100 * progress_counter) / total_pixels;
                    std::cerr << "\rProgress: " << percent << "%   " << std::flush;
                }
            }
        }
        
        double post_join = omp_get_wtime();
#else
        // Fallback: serial execution when OpenMP is not available
        for (int y = 0; y < settings.height; ++y) {
            if (settings.verbose && y % 50 == 0) {
                std::cerr << "\rScanlines remaining: " << (settings.height - y) << "   " << std::flush;
            }
            for (int x = 0; x < settings.width; ++x) {
                Color pixel_color(0, 0, 0);
                RandomGenerator::seed(settings.seed + y * settings.width + x);
                
                for (int s = 0; s < settings.samples_per_pixel; ++s) {
                    Ray ray = scene.camera->get_ray(x, y);
                    pixel_color += trace_ray(scene, ray, settings.max_depth);
                }
                
                pixel_color /= static_cast<double>(settings.samples_per_pixel);
                pixel_color = pixel_color.gamma_correct();
                
                int idx = (settings.height - 1 - y) * settings.width + x;
                image[idx] = pixel_color;
            }
        }
#endif
        
        timer.stop();
        
        if (settings.verbose) {
            std::cerr << "\rDone!                                          " << std::endl;
            std::cout << "\n";
            std::cout << "Render time: " << timer.elapsed_seconds() << " seconds" << std::endl;
            
            double pixels = static_cast<double>(settings.width * settings.height);
            double rays = pixels * settings.samples_per_pixel;
            std::cout << "Total rays: " << static_cast<long long>(rays) << std::endl;
            std::cout << "Rays per second: " << static_cast<long long>(rays / timer.elapsed_seconds()) << std::endl;
            
#ifdef HAS_OPENMP
            // ── Enhanced OpenMP Performance Statistics ─────────────────
            print_omp_stats(num_threads, timer.elapsed_seconds(), 
                           pre_fork, post_join,
                           pixels_per_thread, thread_times,
                           thread_first_work, thread_last_work,
                           total_pixels);
#endif
        }
        
        return image;
    }

private:
    /**
     * @brief Trace ray using standard Mersenne Twister RNG
     */
    Color trace_ray(const Scene& scene, const Ray& ray, int depth) const {
        if (depth <= 0) {
            return Color(0, 0, 0);
        }
        
        HitRecord rec;
        
        if (!scene.intersect(ray, 0.001, std::numeric_limits<double>::infinity(), rec)) {
            return scene.get_sky_color(ray);
        }
        
        Vec3 scatter_direction = random_cosine_hemisphere(rec.normal);
        
        if (scatter_direction.near_zero()) {
            scatter_direction = rec.normal;
        }
        
        Ray scattered(rec.point, scatter_direction);
        Color incoming = trace_ray(scene, scattered, depth - 1);
        
        return rec.color * incoming;
    }

    /**
     * @brief Trace ray using fast XorShift64 RNG (Gap 7)
     * 
     * Identical algorithm to trace_ray() but uses the thread-local
     * XorShift64 generator instead of Mersenne Twister.
     * XorShift64 state: 8 bytes vs MT19937 state: 2,500 bytes
     * Result: Better cache utilization in tight rendering loops.
     */
    Color trace_ray_fast(const Scene& scene, const Ray& ray, int depth) const {
        if (depth <= 0) {
            return Color(0, 0, 0);
        }
        
        HitRecord rec;
        
        if (!scene.intersect(ray, 0.001, std::numeric_limits<double>::infinity(), rec)) {
            return scene.get_sky_color(ray);
        }
        
        Vec3 scatter_direction = fast_random_cosine_hemisphere(rec.normal);
        
        if (scatter_direction.near_zero()) {
            scatter_direction = rec.normal;
        }
        
        Ray scattered(rec.point, scatter_direction);
        Color incoming = trace_ray_fast(scene, scattered, depth - 1);
        
        return rec.color * incoming;
    }

#ifdef HAS_OPENMP
    /**
     * @brief Print detailed OpenMP performance statistics
     * 
     * Addresses Gaps 3, 5, 12 from OpenMPgaps.txt:
     *   - Per-thread work distribution with visual bar chart (Gap 3)
     *   - Fork/join/barrier overhead breakdown (Gap 12)
     *   - Load balance efficiency calculation
     */
    void print_omp_stats(int num_threads, double wall_time,
                         double pre_fork, double post_join,
                         const std::vector<int>& pixels_per_thread,
                         const std::vector<double>& thread_times,
                         const std::vector<double>& thread_first_work,
                         const std::vector<double>& thread_last_work,
                         int total_pixels) const {
        
        // ── Gap 12: Compute overhead breakdown ────────────────────────
        double earliest_start = *std::min_element(thread_first_work.begin(), thread_first_work.end());
        double latest_end = *std::max_element(thread_last_work.begin(), thread_last_work.end());
        double parallel_time = latest_end - earliest_start;
        double fork_overhead = earliest_start - pre_fork;
        double join_overhead = post_join - latest_end;
        double serial_overhead = wall_time - parallel_time;
        
        // Find earliest/latest finishing threads for barrier wait
        double earliest_finish = *std::min_element(thread_last_work.begin(), thread_last_work.end());
        double barrier_wait = latest_end - earliest_finish;
        
        std::cout << "\n============================================" << std::endl;
        std::cout << "  OpenMP Performance Statistics" << std::endl;
        std::cout << "============================================" << std::endl;
        
        // Timing breakdown
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "  Threads:          " << num_threads << std::endl;
        std::cout << "  Wall time:        " << wall_time << "s" << std::endl;
        std::cout << "  Parallel region:  " << parallel_time << "s ("
                  << (100.0 * parallel_time / wall_time) << "%)" << std::endl;
        std::cout << "  Serial overhead:  " << serial_overhead << "s ("
                  << (100.0 * serial_overhead / wall_time) << "%)" << std::endl;
        
        // Gap 12: Fork/Join/Barrier breakdown
        std::cout << "\n  Runtime Overhead Breakdown (Gap 12):" << std::endl;
        std::cout << "    Fork overhead:    " << std::setprecision(6) << fork_overhead * 1000 << " ms" << std::endl;
        std::cout << "    Join overhead:    " << join_overhead * 1000 << " ms" << std::endl;
        std::cout << "    Barrier wait:     " << barrier_wait * 1000 << " ms" << std::endl;
        std::cout << "    Total overhead:   " << (fork_overhead + join_overhead) * 1000 << " ms ("
                  << std::setprecision(2) << (100.0 * (fork_overhead + join_overhead) / wall_time) << "% of wall)" << std::endl;
        
        // Gap 3: Per-thread work distribution
        std::cout << std::setprecision(4);
        std::cout << "\n  Per-Thread Work Distribution (Gap 3):" << std::endl;
        int max_pixels = *std::max_element(pixels_per_thread.begin(), pixels_per_thread.end());
        int min_pixels = *std::min_element(pixels_per_thread.begin(), pixels_per_thread.end());
        double avg_pixels = static_cast<double>(total_pixels) / num_threads;
        
        double max_thread_time = *std::max_element(thread_times.begin(), thread_times.end());
        double min_thread_time = *std::min_element(thread_times.begin(), thread_times.end());
        
        for (int t = 0; t < num_threads; ++t) {
            int bar_len = (pixels_per_thread[t] > 0 && max_pixels > 0) 
                         ? (20 * pixels_per_thread[t] / max_pixels) : 0;
            std::string bar(bar_len, '#');
            std::cout << "    Thread " << std::setw(2) << t << ": " 
                      << std::setw(6) << pixels_per_thread[t] << " pixels  "
                      << std::setw(7) << std::setprecision(4) << thread_times[t] << "s  "
                      << "[" << bar << "]" << std::endl;
        }
        
        // Load balance efficiency
        double load_balance = (max_pixels > 0) ? (avg_pixels / max_pixels) * 100.0 : 0.0;
        double time_balance = (max_thread_time > 0) ? (min_thread_time / max_thread_time) * 100.0 : 0.0;
        double pixel_variance = 0;
        for (int t = 0; t < num_threads; ++t) {
            double diff = pixels_per_thread[t] - avg_pixels;
            pixel_variance += diff * diff;
        }
        pixel_variance = std::sqrt(pixel_variance / num_threads);
        double pixel_cv = (avg_pixels > 0) ? (pixel_variance / avg_pixels) * 100.0 : 0.0;
        
        std::cout << std::setprecision(1);
        std::cout << "\n  Load Balance Analysis:" << std::endl;
        std::cout << "    Pixel load balance:   " << load_balance << "%" << std::endl;
        std::cout << "    Time balance:         " << time_balance << "%" << std::endl;
        std::cout << "    Pixel CV:             " << pixel_cv << "% (< 5% ideal)" << std::endl;
        std::cout << "    Pixel range:          " << min_pixels << " - " << max_pixels 
                  << " (ideal: " << static_cast<int>(avg_pixels) << ")" << std::endl;
        std::cout << "    Thread time spread:   " << std::setprecision(2) 
                  << (max_thread_time - min_thread_time) * 1000 << " ms" << std::endl;
        std::cout << "    Slowest/Average:      " << std::setprecision(3)
                  << (max_thread_time / (wall_time > 0 ? wall_time : 1.0)) << std::endl;
        
        // Throughput
        std::cout << std::setprecision(0);
        double throughput = total_pixels / wall_time;
        std::cout << "\n  Throughput:       " << throughput << " pixels/sec" << std::endl;
        
        // Gap 2: False sharing risk assessment
        std::cout << "\n  False Sharing Analysis (Gap 2):" << std::endl;
        std::cout << "    sizeof(Color):    " << sizeof(Color) << " bytes" << std::endl;
        std::cout << "    Cache line:       64 bytes" << std::endl;
        std::cout << "    Colors/line:      " << std::setprecision(1) << (64.0 / sizeof(Color)) << std::endl;
        std::cout << "    Risk level:       ";
        if (sizeof(Color) >= 64) {
            std::cout << "NONE (Color >= cache line)" << std::endl;
        } else {
            std::cout << "LOW (collapse(2) with guided/dynamic may share boundary lines)" << std::endl;
            std::cout << "    Mitigation:       schedule(static) gives contiguous blocks per thread" << std::endl;
        }
        
        std::cout << "============================================" << std::endl;
    }
#endif
};

/**
 * @brief Factory function to create path tracer by device type
 */
std::unique_ptr<PathTracer> create_path_tracer(const std::string& device) {
    if (device == "omp" || device == "openmp") {
        return std::make_unique<PathTracerOMP>();
    }
    // Default to CPU serial
    return std::make_unique<PathTracerCPU>();
}
