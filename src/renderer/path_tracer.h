#ifndef PATH_TRACER_H
#define PATH_TRACER_H

#include "scene/scene.h"
#include <vector>
#include <string>

/**
 * @brief Render settings for the path tracer
 */
struct RenderSettings {
    int width = 800;
    int height = 600;
    int samples_per_pixel = 16;
    int max_depth = 5;
    std::string device = "cpu";      // "cpu", "omp", "cuda"
    std::string output_file = "render.ppm";
    bool verbose = true;
    uint32_t seed = 42;              // For reproducibility

    // OpenMP-specific settings
    int num_threads = 0;             // 0 = auto-detect via omp_get_max_threads()
    std::string schedule_policy = "guided";  // "static" | "dynamic" | "guided"
    int schedule_chunk_size = 64;    // Chunk size for scheduling
    bool use_fast_rng = false;       // Use xorshift64 instead of Mersenne Twister
    bool enable_affinity = false;    // Enable OMP_PROC_BIND=close, OMP_PLACES=cores
};

/**
 * @brief Abstract base class for path tracer implementations
 * 
 * Different backends (CPU serial, OpenMP, CUDA, MPI) inherit from this.
 */
class PathTracer {
public:
    virtual ~PathTracer() = default;

    /**
     * @brief Render the scene to an image buffer
     * 
     * @param scene The scene to render
     * @param settings Render settings (resolution, samples, etc.)
     * @return Flat array of pixel colors (RGB, row-major order)
     */
    virtual std::vector<Color> render(const Scene& scene, const RenderSettings& settings) = 0;

    /**
     * @brief Get the name of this backend
     */
    virtual std::string get_name() const = 0;
};

/**
 * @brief Factory function to create appropriate path tracer
 * 
 * @param device Device type: "cpu", "omp", "cuda"
 * @return Unique pointer to path tracer instance
 */
std::unique_ptr<PathTracer> create_path_tracer(const std::string& device);

#endif // PATH_TRACER_H
