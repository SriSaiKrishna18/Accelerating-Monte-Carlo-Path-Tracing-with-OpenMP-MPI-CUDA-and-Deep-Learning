# Hybrid AI-HPC Ray Tracer

Accelerating Monte Carlo Path Tracing via MPI-CUDA Parallelization and Deep Learning Denoising.

## Quick Start

### Prerequisites

**Linux/WSL:**
```bash
sudo apt update
sudo apt install -y build-essential cmake
```

For OpenMP acceleration (optional):
```bash
sudo apt install -y libomp-dev
```

### Build

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

### Run

```bash
# Serial CPU (baseline)
./renderer --width 800 --height 600 --spp 16 --device cpu --output render.ppm

# OpenMP parallel (faster)
./renderer --width 800 --height 600 --spp 32 --device omp --output render_omp.ppm
```

### View Output

```bash
# Convert PPM to PNG (requires ImageMagick)
convert render.ppm render.png
```

Or open the `.ppm` file directly in GIMP, IrfanView, or any image viewer that supports PPM.

## Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--width <int>` | Image width in pixels | 800 |
| `--height <int>` | Image height in pixels | 600 |
| `--spp <int>` | Samples per pixel (quality) | 16 |
| `--depth <int>` | Max ray bounce depth | 5 |
| `--device <str>` | Rendering device: `cpu`, `omp`, `cuda` | cpu |
| `--output <str>` | Output filename | render.ppm |
| `--seed <int>` | Random seed for reproducibility | 42 |
| `--quiet` | Disable verbose output | - |

## Project Structure

```
HPC/
├── CMakeLists.txt          # Build configuration
├── prd.md                  # Product Requirements Document
├── prof.md                 # Profiling Analysis
├── README.md               # This file
├── src/
│   ├── main.cpp            # Entry point, CLI parsing
│   ├── core/
│   │   └── timer.h         # High-resolution timer
│   ├── math/
│   │   ├── vec3.h          # 3D vectors and colors
│   │   ├── ray.h           # Ray structure
│   │   └── random.h        # Monte Carlo sampling
│   ├── scene/
│   │   ├── sphere.h        # Sphere primitive
│   │   ├── plane.h         # Plane/quad primitive
│   │   ├── camera.h        # Camera and ray generation
│   │   ├── scene.h         # Scene container
│   │   └── cornell_box.cpp # Cornell Box scene setup
│   ├── renderer/
│   │   ├── path_tracer.h   # Path tracer interface
│   │   └── path_tracer_cpu.cpp  # CPU implementations
│   └── io/
│       ├── ppm_writer.h    # PPM image output
│       └── ppm_writer.cpp
└── scripts/                # (Phase 4: AI denoising)
```

## Development Phases

- [x] **Phase 1:** Serial CPU Path Tracer (MVP)
- [ ] **Phase 2:** OpenMP + CUDA Acceleration
- [ ] **Phase 3:** MPI Distributed Rendering
- [ ] **Phase 4:** AI Denoising (U-Net)
- [ ] **Phase 5:** Performance Analysis & Reporting

## Sample Output

The renderer creates a Cornell Box scene with:
- Red left wall, green right wall
- White/gray floor, ceiling, and back wall
- Three colored spheres (yellow, blue, pink)

## License

Academic project for HPC coursework.
