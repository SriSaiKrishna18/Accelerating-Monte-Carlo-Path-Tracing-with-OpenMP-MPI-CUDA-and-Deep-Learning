/**
 * Hybrid AI-HPC Ray Tracer
 * 
 * Main entry point for the Monte Carlo Path Tracer.
 * Accelerated via OpenMP / MPI / CUDA Parallelization with Deep Learning Denoising.
 * 
 * Usage:
 *   ./renderer --width 800 --height 600 --spp 32 --device cpu --output render.ppm
 * 
 * Device options:
 *   cpu  - Serial CPU implementation (baseline)
 *   omp  - OpenMP parallel CPU
 *   cuda - CUDA GPU acceleration (if available)
 * 
 * OpenMP options (when --device omp):
 *   --threads <int>     Thread count (0 = auto, default: 0)
 *   --schedule <type>   Scheduling: static|dynamic|guided (default: guided)
 *   --chunk <int>       Chunk size for scheduling (default: 64)
 */

#include <iostream>
#include <string>
#include <cstring>
#include <memory>

#include "renderer/path_tracer.h"
#include "scene/scene.h"
#include "io/ppm_writer.h"
#include "core/timer.h"

// Forward declaration from cornell_box.cpp
Scene create_cornell_box(int width, int height);
Scene create_simple_scene(int width, int height);

/**
 * @brief Print usage information
 */
void print_usage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [options]\n\n";
    std::cout << "Rendering Options:\n";
    std::cout << "  --width <int>       Image width in pixels (default: 800)\n";
    std::cout << "  --height <int>      Image height in pixels (default: 600)\n";
    std::cout << "  --spp <int>         Samples per pixel (default: 16)\n";
    std::cout << "  --depth <int>       Max ray bounce depth (default: 5)\n";
    std::cout << "  --device <string>   Rendering device: cpu, omp, cuda (default: cpu)\n";
    std::cout << "  --output <string>   Output filename (default: render.ppm)\n";
    std::cout << "  --scene <string>    Scene to render: cornell, simple (default: cornell)\n";
    std::cout << "  --seed <int>        Random seed for reproducibility (default: 42)\n";
    std::cout << "  --quiet             Disable verbose output\n";
    std::cout << "  --help              Show this help message\n";
    std::cout << "\nOpenMP Options (when --device omp):\n";
    std::cout << "  --threads <int>     Thread count (0 = auto-detect, default: 0)\n";
    std::cout << "  --schedule <type>   Scheduling: static|dynamic|guided (default: guided)\n";
    std::cout << "  --chunk <int>       Chunk size for scheduling (default: 64)\n";
    std::cout << "\nExamples:\n";
    std::cout << "  # Serial baseline render\n";
    std::cout << "  " << program_name << " --device cpu --width 400 --height 300 --spp 16\n\n";
    std::cout << "  # OpenMP with auto-detected threads, guided scheduling\n";
    std::cout << "  " << program_name << " --device omp --width 800 --height 600 --spp 32\n\n";
    std::cout << "  # OpenMP with specific thread count and scheduling policy\n";
    std::cout << "  " << program_name << " --device omp --threads 8 --schedule static\n\n";
    std::cout << "  # Compare scheduling policies\n";
    std::cout << "  " << program_name << " --device omp --schedule dynamic --chunk 128\n";
}

/**
 * @brief Parse command line arguments
 */
RenderSettings parse_args(int argc, char* argv[]) {
    RenderSettings settings;
    std::string scene_name = "cornell";
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            exit(0);
        }
        else if (arg == "--width" && i + 1 < argc) {
            settings.width = std::stoi(argv[++i]);
        }
        else if (arg == "--height" && i + 1 < argc) {
            settings.height = std::stoi(argv[++i]);
        }
        else if (arg == "--spp" && i + 1 < argc) {
            settings.samples_per_pixel = std::stoi(argv[++i]);
        }
        else if (arg == "--depth" && i + 1 < argc) {
            settings.max_depth = std::stoi(argv[++i]);
        }
        else if (arg == "--device" && i + 1 < argc) {
            settings.device = argv[++i];
        }
        else if (arg == "--output" && i + 1 < argc) {
            settings.output_file = argv[++i];
        }
        else if (arg == "--scene" && i + 1 < argc) {
            scene_name = argv[++i];
        }
        else if (arg == "--seed" && i + 1 < argc) {
            settings.seed = std::stoul(argv[++i]);
        }
        else if (arg == "--quiet" || arg == "-q") {
            settings.verbose = false;
        }
        // OpenMP-specific arguments
        else if (arg == "--threads" && i + 1 < argc) {
            settings.num_threads = std::stoi(argv[++i]);
            if (settings.num_threads < 0) {
                std::cerr << "Error: --threads must be >= 0 (0 = auto-detect)" << std::endl;
                exit(1);
            }
        }
        else if (arg == "--schedule" && i + 1 < argc) {
            settings.schedule_policy = argv[++i];
            if (settings.schedule_policy != "static" && 
                settings.schedule_policy != "dynamic" &&
                settings.schedule_policy != "guided") {
                std::cerr << "Error: --schedule must be one of: static, dynamic, guided" << std::endl;
                exit(1);
            }
        }
        else if (arg == "--chunk" && i + 1 < argc) {
            settings.schedule_chunk_size = std::stoi(argv[++i]);
            if (settings.schedule_chunk_size <= 0) {
                std::cerr << "Error: --chunk must be > 0" << std::endl;
                exit(1);
            }
        }
        else if (arg == "--fast-rng") {
            settings.use_fast_rng = true;
        }
        else if (arg == "--affinity") {
            settings.enable_affinity = true;
        }
        else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            print_usage(argv[0]);
            exit(1);
        }
    }
    
    return settings;
}

int main(int argc, char* argv[]) {
    // Parse command line arguments
    RenderSettings settings = parse_args(argc, argv);
    
    // Print banner
    if (settings.verbose) {
        std::cout << "============================================\n";
        std::cout << "   Hybrid AI-HPC Ray Tracer v2.0\n";
        std::cout << "   Monte Carlo Path Tracing Engine\n";
        std::cout << "   Phase 2: OpenMP Parallelization\n";
        std::cout << "============================================\n\n";
    }
    
    // Create scene
    Scene scene = create_cornell_box(settings.width, settings.height);
    
    if (settings.verbose) {
        std::cout << "Scene: Cornell Box\n";
        std::cout << "Objects: " << scene.object_count() << " spheres\n\n";
    }
    
    // Create path tracer for requested device
    auto tracer = create_path_tracer(settings.device);
    
    // Render the scene
    Timer total_timer;
    total_timer.start();
    
    std::vector<Color> image = tracer->render(scene, settings);
    
    total_timer.stop();
    
    // Save output image
    bool success = PPMWriter::write_binary(settings.output_file, image, 
                                           settings.width, settings.height);
    
    if (!success) {
        std::cerr << "Error: Failed to save image\n";
        return 1;
    }
    
    // Print summary
    if (settings.verbose) {
        std::cout << "\n============================================\n";
        std::cout << "Render Complete!\n";
        std::cout << "Total time: " << total_timer.elapsed_seconds() << " seconds\n";
        std::cout << "Output: " << settings.output_file << "\n";
        std::cout << "============================================\n";
    }
    
    return 0;
}
