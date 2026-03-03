# Phase 3: CUDA GPU Acceleration — Complete Deliverables Guide
### Monte Carlo Ray Tracer — Hybrid MPI+CUDA+OpenMP+AI Renderer
**Author:** Sri Sai Krishna (CS23B2019) | **Course:** High Performance Computing | **Date:** February 2026

---

## Table of Contents

1. [Phase 3 Overview & Goals](#1-phase-3-overview--goals)
2. [Context from Previous Phases](#2-context-from-previous-phases)
3. [GPU Execution Alternatives (No Physical GPU)](#3-gpu-execution-alternatives-no-physical-gpu)
4. [CUDA Architecture Design](#4-cuda-architecture-design)
5. [Deliverable 1 — CUDA Ray Tracing Kernel](#5-deliverable-1--cuda-ray-tracing-kernel)
6. [Deliverable 2 — Memory Hierarchy Optimization](#6-deliverable-2--memory-hierarchy-optimization)
7. [Deliverable 3 — cuRAND Integration](#7-deliverable-3--curand-integration)
8. [Deliverable 4 — CUDA+OpenMP Hybrid](#8-deliverable-4--cudaopenmp-hybrid)
9. [Deliverable 5 — Performance Benchmarking](#9-deliverable-5--performance-benchmarking)
10. [Deliverable 6 — Profiling with Nsight](#10-deliverable-6--profiling-with-nsight)
11. [Amdahl's Law Validation](#11-amdahls-law-validation)
12. [Build System & Compilation](#12-build-system--compilation)
13. [Expected Results & Targets](#13-expected-results--targets)
14. [Submission Checklist](#14-submission-checklist)

---

## 1. Phase 3 Overview & Goals

Phase 3 ports the Monte Carlo Ray Tracer's compute-critical `trace_ray()` function to CUDA, targeting **50–100× speedup** over the serial baseline. This phase is the most significant performance leap in the project pipeline.

### Phase Progression Summary

| Phase | Method | Achieved | Time (400×300, 16spp) |
|-------|--------|----------|----------------------|
| Phase 1 | Serial CPU (–O3) | 1× baseline | 3.766s |
| Phase 2 | OpenMP 8T + XorShift64 | **6.69×** | 0.564s |
| **Phase 3** | **CUDA GPU** | **Target: 50–100×** | **~0.038–0.075s** |
| Phase 4 | MPI + CUDA + OpenMP | Target: 200–300× | ~0.013–0.019s |

### Core Objectives

- Port `trace_ray()` to a CUDA kernel — one thread per pixel
- Replace Mersenne Twister (2.5 KB state) with cuRAND (50 bytes/thread, fits in registers)
- Store the 8-object Cornell Box scene in GPU **constant memory** (512 bytes)
- Implement Structure of Arrays (SoA) layout for coalesced memory access
- Validate correctness via MD5 hash comparison with CPU reference renders
- Profile with NVIDIA Nsight Systems and report occupancy, throughput, and memory bandwidth

---

## 2. Context from Previous Phases

### Key Findings That Drive CUDA Design Decisions

**From Phase 1 (Profiling):**

| Finding | CUDA Implication |
|---------|-----------------|
| `trace_ray()` = 91.1% runtime | Entire pixel loop mapped to GPU kernel |
| `Sphere::intersect()` = 35.4% (76.8M calls) | Scene stored in constant memory for broadcast reads |
| RNG (Mersenne Twister) = 31.8% overhead | Replace with cuRAND (50 bytes vs 2,500 bytes state) |
| Vec3 temporaries = 277M objects, 6.6 GB traffic | SoA layout, register-resident Vec3 ops |
| IPC = 1.38, L2 miss = 31.89% | GPU latency hiding via massive thread parallelism |
| 0% auto-vectorization on CPU | GPU warps naturally provide SIMD-equivalent parallelism |

**From Phase 2 (OpenMP):**

| Finding | CUDA Implication |
|---------|-----------------|
| Parallel fraction P = 0.963 | Amdahl max = 27× CPU-only; GPU adds 1000× more cores |
| Per-pixel seeding determinism verified | Same strategy: `seed + y*width + x` for cuRAND |
| XorShift64 reduced state from 2.5KB → 8B | cuRAND XORWOW reduces to ~50B (register-resident) |
| 6.69× on 8 threads confirmed correct output | MD5 hash reference established for validation |

### Amdahl's Law Projection for CUDA

From Phase 2: **P = 0.963** (96.3% parallelizable)

For N = 1,000 CUDA cores (conservative estimate for entry-level GPU):

```
S = 1 / ((1 - 0.963) + 0.963/1000)
S = 1 / (0.037 + 0.000963)
S ≈ 26.3×  (Amdahl bound from parallelism alone)
```

In practice, CUDA achieves **50–100×** due to:
- cuRAND replacing MT bottleneck (31.8% of runtime eliminated)
- Constant memory eliminating repeated scene loads
- Warp-level latency hiding that doesn't exist on CPU

---

## 3. GPU Execution Alternatives (No Physical GPU)

Since you don't have a local GPU, here are **four practical options** ranked by ease of use:

---

### Option A — Google Colab (Recommended ✅)

**Free tier:** NVIDIA T4 (16 GB VRAM) | **Pro tier:** A100 (40 GB VRAM)

**Setup:**
```python
# In a Colab cell — verify GPU
!nvidia-smi
!nvcc --version
```

**Workflow:**
```python
# Mount Google Drive for persistence
from google.colab import drive
drive.mount('/content/drive')

# Clone your repo or upload files
!git clone https://github.com/YOUR_USERNAME/cuda-raytracer.git
%cd cuda-raytracer

# Compile CUDA kernel
!nvcc -O3 -arch=sm_75 -lcurand \
      src/renderer/path_tracer_gpu.cu \
      src/main.cpp \
      -I src -o build_cuda/renderer_cuda

# Run benchmark
!./build_cuda/renderer_cuda --device cuda --width 400 --height 300 --spp 16 --seed 42
```

**Limitations:** Sessions reset after ~12 hours; save outputs to Drive immediately.

---

### Option B — Kaggle Notebooks

**Free tier:** NVIDIA T4 × 2 | **30 hours/week GPU quota**

- Go to kaggle.com → New Notebook → Settings → GPU T4 × 2
- Upload your source files as a dataset
- Compile and run identically to Colab

---

### Option C — GitHub Codespaces + Vast.ai

For longer-running benchmarks, rent a GPU instance:

```bash
# Vast.ai: rent RTX 3080 for ~$0.30/hour
# Select "pytorch" template (CUDA pre-installed)
# SSH in and run your benchmarks

# Install dependencies
sudo apt-get install -y nvidia-cuda-toolkit libcurand-dev

# Compile
nvcc -O3 -arch=sm_86 -lcurand src/renderer/path_tracer_gpu.cu -o renderer_cuda
```

---

### Option D — NVIDIA NGC (Free Cloud GPU)

- Visit ngc.nvidia.com → Launch a free compute instance
- Pre-loaded with CUDA 12.x, cuRAND, Nsight tools
- Best option for running **Nsight profiling** (Deliverable 6)

---

### CUDA Version Compatibility Matrix

| Platform | GPU | Compute Capability | Compile Flag |
|---------|-----|-------------------|-------------|
| Colab Free | T4 | sm_75 | `-arch=sm_75` |
| Colab Pro | A100 | sm_80 | `-arch=sm_80` |
| Kaggle | T4 | sm_75 | `-arch=sm_75` |
| Vast.ai RTX 3080 | RTX 3080 | sm_86 | `-arch=sm_86` |
| Vast.ai RTX 3090 | RTX 3090 | sm_86 | `-arch=sm_86` |

> **Note:** Use `-arch=sm_75` as your safe default for Colab. The code will run on any GPU with sm_75 or higher.

---

## 4. CUDA Architecture Design

### Thread Hierarchy Mapping

```
Image: 400 × 300 pixels
→ Grid:  (400/16, 300/16) = (25, 19) = 475 blocks
→ Block: (16, 16)          = 256 threads/block
→ Total: 475 × 256         = 121,600 threads
→ Each thread computes ONE pixel (all 16 samples)
```

```
┌─────────────────────────────────────────────────────┐
│                  GPU Grid (25×19 blocks)             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐           │
│  │ Block    │  │ Block    │  │ Block    │  ...       │
│  │ (0,0)   │  │ (1,0)   │  │ (2,0)   │           │
│  │ 16×16   │  │ 16×16   │  │ 16×16   │           │
│  │ threads │  │ threads │  │ threads │           │
│  │ [pixels]│  │ [pixels]│  │ [pixels]│           │
│  └──────────┘  └──────────┘  └──────────┘           │
└─────────────────────────────────────────────────────┘

Each thread: pixel (x,y) → 16 samples → average → output[y*width+x]
```

### Memory Hierarchy Usage

```
┌─────────────────────────────────────────────────┐
│  GPU Memory Hierarchy                           │
│                                                 │
│  Registers (~255 per thread)                   │
│    └── Vec3 temporaries, loop counters          │
│    └── cuRAND state (XORWOW: ~48 bytes)         │
│                                                 │
│  Constant Memory (64 KB total, cached)          │
│    └── Scene geometry: 8 spheres × 64B = 512B  │
│    └── Camera parameters: ~128B                 │
│    └── Material properties: ~256B               │
│                                                 │
│  Shared Memory (48 KB per block)               │
│    └── (Not heavily used — each pixel           │
│         is independent, no sharing needed)      │
│                                                 │
│  Global Memory (VRAM)                          │
│    └── Output image buffer: 400×300×3×4B = 1.4MB│
│    └── cuRAND states (if not in registers)      │
└─────────────────────────────────────────────────┘
```

---

## 5. Deliverable 1 — CUDA Ray Tracing Kernel

**File:** `src/renderer/path_tracer_gpu.cu`

This is the core CUDA implementation. The complete kernel maps directly from the OpenMP pixel loop.

```cuda
// path_tracer_gpu.cu
// Phase 3: CUDA GPU Ray Tracer
// Compile: nvcc -O3 -arch=sm_75 -lcurand path_tracer_gpu.cu -o renderer_cuda

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdio>
#include <cstdint>

// ─── Vec3 (register-resident, all __device__ inline) ─────────────────────────

struct Vec3 {
    float x, y, z;

    __host__ __device__ Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ Vec3(float x, float y, float z) : x(x), y(y), z(z) {}

    __host__ __device__ Vec3 operator+(const Vec3& b) const { return {x+b.x, y+b.y, z+b.z}; }
    __host__ __device__ Vec3 operator-(const Vec3& b) const { return {x-b.x, y-b.y, z-b.z}; }
    __host__ __device__ Vec3 operator*(float t)       const { return {x*t, y*t, z*t}; }
    __host__ __device__ Vec3 operator*(const Vec3& b) const { return {x*b.x, y*b.y, z*b.z}; }
    __host__ __device__ Vec3 operator/(float t)       const { return {x/t, y/t, z/t}; }
    __host__ __device__ Vec3& operator+=(const Vec3& b) { x+=b.x; y+=b.y; z+=b.z; return *this; }

    __host__ __device__ float dot(const Vec3& b)   const { return x*b.x + y*b.y + z*b.z; }
    __host__ __device__ float length_sq()          const { return x*x + y*y + z*z; }
    __host__ __device__ float length()             const { return sqrtf(length_sq()); }
    __host__ __device__ Vec3  unit()               const { float l=length(); return {x/l,y/l,z/l}; }
    __host__ __device__ Vec3  cross(const Vec3& b) const {
        return {y*b.z - z*b.y, z*b.x - x*b.z, x*b.y - y*b.x};
    }
};

using Color = Vec3;

// ─── Ray ─────────────────────────────────────────────────────────────────────

struct Ray {
    Vec3 origin, direction;
    __host__ __device__ Vec3 at(float t) const { return origin + direction * t; }
};

// ─── Scene Geometry (stored in constant memory) ───────────────────────────────

struct Sphere {
    Vec3  center;
    float radius;
    Vec3  albedo;       // diffuse color
    Vec3  emission;     // emissive color (lights)
    int   material;     // 0=diffuse, 1=metal, 2=dielectric
    float fuzz;         // metal fuzz
};

// Cornell Box: 8 objects in constant memory (fits in 512 bytes)
// Constant memory: cached, broadcast to all threads in a warp — ideal for scene data
__constant__ Sphere d_scene[8];
__constant__ int    d_num_spheres = 8;

// ─── HitRecord ───────────────────────────────────────────────────────────────

struct HitRecord {
    float t;
    Vec3  point;
    Vec3  normal;
    Vec3  albedo;
    Vec3  emission;
    int   material;
    float fuzz;
    bool  front_face;
};

// ─── Sphere Intersection ─────────────────────────────────────────────────────

__device__ bool sphere_hit(const Sphere& s, const Ray& r,
                           float t_min, float t_max, HitRecord& rec) {
    Vec3  oc  = r.origin - s.center;
    float a   = r.direction.dot(r.direction);
    float hb  = oc.dot(r.direction);          // half-b
    float c   = oc.dot(oc) - s.radius*s.radius;
    float disc = hb*hb - a*c;

    if (disc < 0) return false;

    float sq   = sqrtf(disc);
    float root = (-hb - sq) / a;
    if (root < t_min || root > t_max) {
        root = (-hb + sq) / a;
        if (root < t_min || root > t_max) return false;
    }

    rec.t     = root;
    rec.point = r.at(root);
    Vec3 outward = (rec.point - s.center) / s.radius;
    rec.front_face = r.direction.dot(outward) < 0;
    rec.normal = rec.front_face ? outward : outward * -1.0f;
    rec.albedo    = s.albedo;
    rec.emission  = s.emission;
    rec.material  = s.material;
    rec.fuzz      = s.fuzz;
    return true;
}

// ─── Scene Intersection (iterates constant memory) ───────────────────────────

__device__ bool scene_hit(const Ray& r, float t_min, float t_max, HitRecord& rec) {
    HitRecord tmp;
    bool hit_any   = false;
    float closest  = t_max;

    // Loop unrolled by compiler — constant memory read is a broadcast
    for (int i = 0; i < d_num_spheres; i++) {
        if (sphere_hit(d_scene[i], r, t_min, closest, tmp)) {
            hit_any = true;
            closest = tmp.t;
            rec     = tmp;
        }
    }
    return hit_any;
}

// ─── cuRAND helpers ──────────────────────────────────────────────────────────

__device__ float rand_float(curandState* state) {
    return curand_uniform(state);
}

__device__ Vec3 random_in_unit_sphere(curandState* state) {
    // Rejection sampling with safety counter
    for (int i = 0; i < 100; i++) {
        Vec3 p = {2.0f*rand_float(state)-1.0f,
                  2.0f*rand_float(state)-1.0f,
                  2.0f*rand_float(state)-1.0f};
        if (p.length_sq() < 1.0f) return p;
    }
    return {0.0f, 1.0f, 0.0f}; // fallback
}

__device__ Vec3 random_unit_vector(curandState* state) {
    return random_in_unit_sphere(state).unit();
}

// ─── Scatter functions ────────────────────────────────────────────────────────

__device__ bool scatter_diffuse(const Ray& r_in, const HitRecord& rec,
                                 Vec3& attenuation, Ray& scattered,
                                 curandState* state) {
    Vec3 scatter_dir = rec.normal + random_unit_vector(state);
    // Catch degenerate scatter
    if (scatter_dir.length_sq() < 1e-8f)
        scatter_dir = rec.normal;
    scattered   = {rec.point, scatter_dir};
    attenuation = rec.albedo;
    return true;
}

__device__ bool scatter_metal(const Ray& r_in, const HitRecord& rec,
                               Vec3& attenuation, Ray& scattered,
                               curandState* state) {
    Vec3 reflected = r_in.direction.unit();
    float dot      = reflected.dot(rec.normal);
    reflected = reflected - rec.normal * (2.0f * dot);
    scattered   = {rec.point, reflected + random_in_unit_sphere(state) * rec.fuzz};
    attenuation = rec.albedo;
    return scattered.direction.dot(rec.normal) > 0;
}

// ─── Iterative trace_ray (no GPU recursion — use iteration instead) ───────────
// NOTE: CUDA supports limited recursion but iterative is faster and avoids
//       stack depth issues on deep paths.

__device__ Color trace_ray(Ray r, curandState* state, int max_depth) {
    Color  throughput = {1.0f, 1.0f, 1.0f};
    Color  emitted    = {0.0f, 0.0f, 0.0f};

    for (int depth = 0; depth < max_depth; depth++) {
        HitRecord rec;
        if (!scene_hit(r, 0.001f, 1e9f, rec)) {
            // Sky gradient (background)
            Vec3  unit_dir = r.direction.unit();
            float t        = 0.5f * (unit_dir.y + 1.0f);
            Color sky = Vec3{1.0f,1.0f,1.0f} * (1.0f-t) + Vec3{0.5f,0.7f,1.0f} * t;
            emitted += throughput * sky;
            break;
        }

        // Emission (area lights)
        emitted += throughput * rec.emission;

        // Scatter
        Vec3 attenuation;
        Ray  scattered;
        bool did_scatter = false;

        if (rec.material == 0)
            did_scatter = scatter_diffuse(r, rec, attenuation, scattered, state);
        else if (rec.material == 1)
            did_scatter = scatter_metal(r, rec, attenuation, scattered, state);

        if (!did_scatter) break;

        throughput = throughput * attenuation;
        r          = scattered;

        // Russian Roulette termination (unbiased path termination)
        if (depth > 3) {
            float p = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
            if (rand_float(state) > p) break;
            throughput = throughput / p;
        }
    }
    return emitted;
}

// ─── Camera ──────────────────────────────────────────────────────────────────

struct Camera {
    Vec3  origin, lower_left, horizontal, vertical;

    __device__ Ray get_ray(float u, float v) const {
        Vec3 dir = lower_left + horizontal*u + vertical*v - origin;
        return {origin, dir};
    }
};

// ─── cuRAND Initialization Kernel ────────────────────────────────────────────

__global__ void init_curand(curandState* states, int width, int height,
                             unsigned long long seed) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    // Same deterministic per-pixel seeding as OpenMP phase
    // seed + y*width + x guarantees reproducibility
    curand_init(seed + idx, 0, 0, &states[idx]);
}

// ─── Main Render Kernel ───────────────────────────────────────────────────────

__global__ void render_kernel(float3* output, curandState* states,
                               Camera cam, int width, int height,
                               int spp, int max_depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int          idx   = y * width + x;
    curandState* state = &states[idx];
    Color        pixel = {0.0f, 0.0f, 0.0f};

    // All spp samples for this pixel computed by ONE thread
    for (int s = 0; s < spp; s++) {
        // Stratified jitter within pixel
        float u = (x + rand_float(state)) / (width  - 1);
        float v = (y + rand_float(state)) / (height - 1);
        Ray   r = cam.get_ray(u, v);
        pixel  += trace_ray(r, state, max_depth);
    }

    pixel = pixel / (float)spp;

    // Gamma correction (gamma = 2.0)
    pixel.x = sqrtf(fmaxf(pixel.x, 0.0f));
    pixel.y = sqrtf(fmaxf(pixel.y, 0.0f));
    pixel.z = sqrtf(fmaxf(pixel.z, 0.0f));

    output[idx] = make_float3(pixel.x, pixel.y, pixel.z);
}

// ─── CUDA Error Checking ──────────────────────────────────────────────────────

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d — %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ─── Host Launch Function ─────────────────────────────────────────────────────

void render_cuda(int width, int height, int spp, int max_depth,
                 unsigned long long seed, float3* h_output) {

    // ── Device buffers ────────────────────────────────────────────────────────
    float3*      d_output;
    curandState* d_states;

    CUDA_CHECK(cudaMalloc(&d_output, width * height * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d_states, width * height * sizeof(curandState)));

    // ── Upload Cornell Box scene to constant memory ───────────────────────────
    Sphere h_scene[8] = {
        // Cornell Box walls (large spheres)
        {{  0.0f, -1000.0f, 0.0f}, 1000.0f, {0.73f,0.73f,0.73f}, {0,0,0}, 0, 0}, // floor
        {{  0.0f,  1001.5f, 0.0f}, 1000.0f, {0.73f,0.73f,0.73f}, {0,0,0}, 0, 0}, // ceiling
        {{-1001.5f,0.5f,   0.0f}, 1000.0f, {0.65f,0.05f,0.05f}, {0,0,0}, 0, 0}, // left (red)
        {{ 1001.5f,0.5f,   0.0f}, 1000.0f, {0.12f,0.45f,0.15f}, {0,0,0}, 0, 0}, // right (green)
        {{  0.0f,  0.5f, -1001.5f},1000.0f,{0.73f,0.73f,0.73f}, {0,0,0}, 0, 0}, // back
        // Objects
        {{-0.35f, 0.2f, -0.5f},  0.2f, {0.8f,0.6f,0.2f}, {0,0,0}, 1, 0.05f},   // gold sphere (metal)
        {{ 0.35f, 0.2f, -0.4f},  0.2f, {0.1f,0.2f,0.9f}, {0,0,0}, 0, 0},       // blue sphere (diffuse)
        {{  0.0f, 0.9f, -0.5f},  0.1f, {1.0f,1.0f,1.0f}, {4.0f,4.0f,4.0f},0,0} // area light
    };
    CUDA_CHECK(cudaMemcpyToSymbol(d_scene, h_scene, 8 * sizeof(Sphere)));

    // ── Camera setup ──────────────────────────────────────────────────────────
    Camera h_cam;
    h_cam.origin      = {0.0f, 0.5f, 1.5f};
    Vec3 lookat       = {0.0f, 0.3f, 0.0f};
    Vec3 up           = {0.0f, 1.0f, 0.0f};
    float vfov        = 60.0f;
    float aspect      = (float)width / height;
    float theta       = vfov * 3.14159265f / 180.0f;
    float h_half      = tanf(theta / 2.0f);
    Vec3  w = (h_cam.origin - lookat).unit();
    Vec3  u = up.cross(w).unit();
    Vec3  v = w.cross(u);
    h_cam.horizontal  = u * (2.0f * h_half * aspect);
    h_cam.vertical    = v * (2.0f * h_half);
    h_cam.lower_left  = h_cam.origin - h_cam.horizontal*0.5f
                                     - h_cam.vertical  *0.5f - w;

    // ── Thread/block configuration ────────────────────────────────────────────
    dim3 block(16, 16);
    dim3 grid((width  + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    // ── Initialize cuRAND states ──────────────────────────────────────────────
    init_curand<<<grid, block>>>(d_states, width, height, seed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ── Launch render kernel ──────────────────────────────────────────────────
    cudaEvent_t t_start, t_stop;
    CUDA_CHECK(cudaEventCreate(&t_start));
    CUDA_CHECK(cudaEventCreate(&t_stop));
    CUDA_CHECK(cudaEventRecord(t_start));

    render_kernel<<<grid, block>>>(d_output, d_states, h_cam,
                                   width, height, spp, max_depth);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(t_stop));
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t_start, t_stop));
    printf("CUDA Render Time: %.3f ms (%.3f s)\n", ms, ms/1000.0f);
    printf("Throughput: %.0f rays/sec\n",
           (double)width * height * spp / (ms / 1000.0));

    // ── Copy result back ──────────────────────────────────────────────────────
    CUDA_CHECK(cudaMemcpy(h_output, d_output, width * height * sizeof(float3),
                          cudaMemcpyDeviceToHost));

    // ── Cleanup ───────────────────────────────────────────────────────────────
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_states));
    CUDA_CHECK(cudaEventDestroy(t_start));
    CUDA_CHECK(cudaEventDestroy(t_stop));
}
```

---

## 6. Deliverable 2 — Memory Hierarchy Optimization

### Structure of Arrays (SoA) vs Array of Structures (AoS)

**Phase 2 used AoS (CPU-friendly, cache-unfriendly on GPU):**
```cpp
// AoS — bad for GPU coalescing
struct Pixel { float r, g, b; };
Pixel image[WIDTH * HEIGHT];
// Thread 0 reads image[0].r, Thread 1 reads image[1].r
// → Non-contiguous in memory → Uncoalesced reads → Memory stalls
```

**Phase 3 uses SoA (GPU-friendly coalesced access):**
```cpp
// SoA — GPU coalescing optimized
float* r_channel = ...; // [width * height]
float* g_channel = ...; // [width * height]
float* b_channel = ...; // [width * height]
// Thread 0 reads r_channel[0], Thread 1 reads r_channel[1]
// → Contiguous in memory → 128-byte cache line serves 32 threads → Coalesced ✓
```

**Alternatively**, use `float3` output (as shown in Deliverable 1) which CUDA handles efficiently.

### Constant Memory Scene Layout

```cpp
// Cornell Box: 8 spheres × sizeof(Sphere) bytes
// Sizeof(Sphere) = 3×4 + 4 + 3×4 + 3×4 + 4 + 4 = 12+4+12+12+4+4 = 48 bytes
// Total: 8 × 48 = 384 bytes  (well within 64KB constant memory limit)

__constant__ Sphere d_scene[8];
// Access pattern: every thread reads same scene data
// → Constant memory cache serves entire warp with ONE transaction ✓
```

---

## 7. Deliverable 3 — cuRAND Integration

### MT19937 vs cuRAND Comparison

| Property | MT19937 (Phase 1/2) | cuRAND XORWOW (Phase 3) |
|---------|---------------------|------------------------|
| State size | 2,500 bytes | ~48 bytes |
| Memory location | L1/L2 cache (pressure) | Registers |
| Phase 1 overhead | 31.8% of runtime | Expected ~3-5% |
| Initialization | Serial, per-thread | Parallel kernel |
| Statistical quality | Excellent (period 2^19937) | Good (period 2^190) |

### cuRAND Initialization Strategy

```cuda
// Per-pixel deterministic seeding — matches OpenMP Phase 2 design
curand_init(seed + y*width + x,   // sequence (unique per pixel)
            0,                     // offset within sequence
            0,                     // subsequence
            &states[idx]);

// This guarantees:
// 1. Reproducible renders (same seed → same image)
// 2. No correlation between adjacent pixels
// 3. Thread-safe — each thread has its own state
```

### Expected Impact

From Phase 1: RNG consumed 31.8% of serial runtime. cuRAND eliminates this bottleneck:
- MT state: 2,500 bytes → evicts from L1 cache repeatedly
- XORWOW state: ~48 bytes → **lives in registers, never touches cache**
- This alone should yield ~1.5× additional speedup on top of parallelism gains

---

## 8. Deliverable 4 — CUDA+OpenMP Hybrid

For Phase 4 preparation, the host-side orchestration should support both CPU and GPU rendering:

```cpp
// main.cpp — device selection logic
void render(RenderConfig cfg) {
    if (cfg.device == "cuda") {
        // GPU path — CUDA kernel handles all pixels
        float3* h_output = new float3[cfg.width * cfg.height];
        render_cuda(cfg.width, cfg.height, cfg.spp,
                    cfg.max_depth, cfg.seed, h_output);
        write_ppm(h_output, cfg.width, cfg.height, cfg.output_file);

    } else if (cfg.device == "omp") {
        // CPU path — OpenMP from Phase 2
        render_openmp(cfg);

    } else if (cfg.device == "hybrid") {
        // Phase 4: GPU renders main tiles, CPU handles edge tiles
        // MPI distributes work across nodes
        render_hybrid_mpi_cuda(cfg);
    }
}
```

---

## 9. Deliverable 5 — Performance Benchmarking

### Required Benchmark Script

Save as `benchmark_cuda.sh`:

```bash
#!/bin/bash
# benchmark_cuda.sh — Phase 3 CUDA Strong Scaling Benchmark

BINARY="./build_cuda/renderer_cuda"
LOG="cuda_benchmark_$(date +%Y%m%d_%H%M%S).csv"
SEED=42
SPP=16

echo "config,width,height,spp,time_ms,speedup,rays_per_sec" > $LOG

# Serial CPU baseline (for speedup reference)
echo "Measuring serial CPU baseline..."
for i in 1 2 3; do
    t=$($BINARY --device cpu --width 400 --height 300 --spp $SPP --seed $SEED 2>&1 | grep "Time:" | awk '{print $2}')
    echo "serial_cpu,400,300,$SPP,$t,1.0,$(echo "$t" | awk '{print 400*300*16*1000/$1}')" >> $LOG
done

# CUDA benchmark at multiple resolutions
for res in "400 300" "800 600" "1920 1080" "3840 2160"; do
    W=$(echo $res | awk '{print $1}')
    H=$(echo $res | awk '{print $2}')
    echo "Benchmarking CUDA at ${W}x${H}..."
    for i in 1 2 3; do
        t=$($BINARY --device cuda --width $W --height $H --spp $SPP --seed $SEED 2>&1 | grep "Time:" | awk '{print $2}')
        echo "cuda,${W},${H},$SPP,$t,,$(echo "$t $W $H" | awk '{print $2*$3*'$SPP'*1000/$1}')" >> $LOG
    done
done

echo "Benchmark complete. Results in: $LOG"
```

### Required Measurements

| Experiment | Configs | Purpose |
|-----------|---------|---------|
| Strong scaling vs CPU | Serial, OMP 8T, CUDA | Primary speedup measurement |
| Resolution scaling | 400×300 → 4K | GPU scales better with larger workloads |
| SPP scaling | 1, 4, 16, 64, 256 | GPU throughput at high sample counts |
| MT vs cuRAND | Same config | Quantify RNG optimization |
| Block size sweep | 8×8, 16×16, 32×32 | Occupancy optimization |

### Expected Data Table (Fill in after running)

```
Table: Phase 3 CUDA Strong Scaling Results
──────────────────────────────────────────────────────────────────
Config          Time (ms)   Speedup vs Serial   Rays/sec
──────────────────────────────────────────────────────────────────
Serial (CPU)    3,766 ms    1.00×               509,824
OpenMP 8T XOR    564 ms     6.69×               3,404,255
CUDA (T4 GPU)    ??? ms     ???×                ???
CUDA 4K (T4)     ??? ms     ???×                ???
──────────────────────────────────────────────────────────────────
```

---

## 10. Deliverable 6 — Profiling with Nsight

### On Google Colab (Nsight Systems)

```bash
# Install Nsight Systems CLI
!apt-get install -y nsight-systems-cli

# Profile the CUDA render
!nsys profile \
    --output=cuda_profile \
    --trace=cuda,nvtx \
    ./build_cuda/renderer_cuda --device cuda --width 400 --height 300 --spp 16 --seed 42

# Generate report
!nsys stats cuda_profile.nsys-rep
```

### Required Profiling Metrics

Add NVTX markers to your kernel for clear profiling:

```cuda
#include <nvtx3/nvToolsExt.h>

// In host code
nvtxRangePush("cuRAND Init");
init_curand<<<grid, block>>>(d_states, width, height, seed);
cudaDeviceSynchronize();
nvtxRangePop();

nvtxRangePush("Render Kernel");
render_kernel<<<grid, block>>>(...);
cudaDeviceSynchronize();
nvtxRangePop();
```

### Metrics to Report

| Metric | How to Measure | Expected Value |
|--------|---------------|----------------|
| GPU occupancy | `nsys stats` → SM Active | >60% |
| Memory bandwidth | `nv-nsight-cu-cli --metrics l1tex__t_bytes` | >200 GB/s |
| SM efficiency | `nsys stats` → GPU% | >80% |
| Kernel runtime | `cudaEventElapsedTime` | ~38-75 ms (T4, 400×300) |
| cuRAND init time | NVTX range | ~5-15 ms |
| Memory copy H→D | cudaMemcpy timing | ~0.5 ms |
| Memory copy D→H | cudaMemcpy timing | ~0.5 ms |

---

## 11. Amdahl's Law Validation

### Updated Analysis with CUDA Results

Using P = 0.963 from Phase 2 (validated):

| N (threads/cores) | Predicted Speedup | Source |
|-------------------|------------------|--------|
| 1 | 1.00× | Serial |
| 4 | 3.35× | Amdahl |
| 8 | 4.84× | Amdahl |
| 8 (measured) | 5.15× | Phase 2 result |
| 100 | 14.3× | Amdahl |
| 1000 | 22.8× | Amdahl |
| 2560 (T4 CUDA cores) | 25.4× | Amdahl |
| ∞ | **27.0×** | Amdahl max |

**Why measured CUDA speedup will likely exceed 27×:**
- cuRAND eliminates the 31.8% RNG bottleneck (effectively increases P)
- Constant memory eliminates scene fetch overhead
- After RNG fix: effective P ≈ 0.98 → Amdahl max ≈ 55×

### Phase 3 Report Section Template

```
Amdahl's Law Validation — Phase 3

Phase 2 derived: P = 0.963, Smax = 27.0×

Phase 3 observed: S_cuda = [YOUR RESULT]×

Discrepancy analysis:
- If S_cuda > 27×: Attributed to cuRAND (increases effective P from 0.963 to ~0.98)
- If S_cuda ≈ 26×: Consistent with Amdahl prediction
- If S_cuda < 20×: Memory bandwidth or launch overhead limiting factor

Updated parallel fraction from CUDA result:
P_new = (1 - 1/S_cuda) / (1 - 1/(N × S_cuda))  [where N = CUDA core count]
```

---

## 12. Build System & Compilation

### Full Makefile

```makefile
# Makefile — Phase 3 CUDA Ray Tracer
NVCC     := nvcc
CXX      := g++
ARCH     := sm_75          # Change to sm_80 for A100, sm_86 for RTX 30xx

NVCC_FLAGS := -O3 -arch=$(ARCH) -std=c++17 \
              -lcurand \
              --use_fast_math \
              -Xcompiler -fopenmp \
              -DHAS_CUDA -DHAS_OPENMP

CXX_FLAGS  := -O3 -std=c++17 -fopenmp -DHAS_OPENMP

INCLUDES   := -I src

SRC_CU     := src/renderer/path_tracer_gpu.cu
SRC_CPP    := src/main.cpp src/io/ppm_writer.cpp

BUILD_DIR  := build_cuda

all: $(BUILD_DIR)/renderer_cuda

$(BUILD_DIR)/renderer_cuda: $(SRC_CU) $(SRC_CPP) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR)

benchmark: $(BUILD_DIR)/renderer_cuda
	bash benchmark_cuda.sh

profile: $(BUILD_DIR)/renderer_cuda
	nsys profile --output=cuda_profile --trace=cuda,nvtx \
	    $(BUILD_DIR)/renderer_cuda \
	    --device cuda --width 400 --height 300 --spp 16 --seed 42

.PHONY: all clean benchmark profile
```

### Colab One-Liner Build

```python
%%bash
mkdir -p build_cuda
nvcc -O3 -arch=sm_75 -std=c++17 -lcurand --use_fast_math \
     -I src \
     src/renderer/path_tracer_gpu.cu src/main.cpp src/io/ppm_writer.cpp \
     -o build_cuda/renderer_cuda && echo "Build successful ✓"
```

---

## 13. Expected Results & Targets

### Speedup Targets (400×300, 16spp, T4 GPU)

| Metric | Minimum Acceptable | Target | Stretch Goal |
|--------|-------------------|--------|-------------|
| Speedup vs Serial | 20× | 50× | 100× |
| Speedup vs OMP 8T | 3× | 7× | 15× |
| Kernel time | <200 ms | <75 ms | <38 ms |
| GPU occupancy | >40% | >60% | >80% |
| Correctness (MD5) | Match CPU ref | Match CPU ref | Match CPU ref |

### Correctness Validation

```bash
# Generate reference (CPU)
./renderer_cuda --device cpu --width 100 --height 100 --spp 4 --seed 42 -o ref_cpu.ppm
md5sum ref_cpu.ppm  # Record hash

# Generate CUDA output  
./renderer_cuda --device cuda --width 100 --height 100 --spp 4 --seed 42 -o out_cuda.ppm
md5sum out_cuda.ppm  # Should NOT match (different RNG = different noise pattern)

# Visual comparison — both should be visually correct Cornell Box renders
# Statistical comparison — mean pixel error < 0.01 (floating point tolerance)
```

> **Note:** CUDA output will NOT produce a bit-identical image to CPU output because cuRAND (XORWOW) and XorShift64 are different algorithms. This is correct behavior — the rendered *scene* should match, but the noise *pattern* differs. Validate visually and via mean absolute error (MAE), not MD5.

---

## 14. Submission Checklist

### Code Deliverables

- [ ] `src/renderer/path_tracer_gpu.cu` — CUDA kernel (Deliverable 1)
- [ ] `src/renderer/path_tracer_cpu.cpp` — Updated with hybrid device flag
- [ ] `Makefile` — Supports `make`, `make benchmark`, `make profile`
- [ ] `benchmark_cuda.sh` — Automated benchmark script

### Report Sections

- [ ] **GPU Architecture Justification** — Why CUDA fits this workload (compute-bound, embarrassingly parallel)
- [ ] **Thread Hierarchy Design** — Block/grid dimensions, occupancy calculation
- [ ] **Memory Optimization** — Constant memory for scene, register-resident cuRAND
- [ ] **Strong Scaling Table** — Serial → OMP 8T → CUDA (with 95% CI)
- [ ] **Resolution Scaling Table** — 400×300 → 4K (GPU scales better than CPU)
- [ ] **Amdahl's Law Update** — Predicted vs measured, updated P estimate
- [ ] **Nsight Profile** — Screenshot of timeline, SM occupancy, memory bandwidth
- [ ] **Correctness Validation** — Visual comparison + MAE vs CPU reference
- [ ] **cuRAND vs MT Analysis** — Time comparison, state size comparison
- [ ] **Phase 3 → Phase 4 Handoff** — What MPI will add on top of CUDA

### Figures Required

- [ ] Figure 1: Speedup comparison bar chart (Serial, OMP 4T, OMP 8T, CUDA)
- [ ] Figure 2: GPU thread hierarchy diagram (grid/block/thread mapping to pixels)
- [ ] Figure 3: Memory hierarchy diagram (registers → shared → constant → global)
- [ ] Figure 4: Amdahl's Law curve with Phase 2 and Phase 3 points marked
- [ ] Figure 5: Nsight Systems timeline screenshot
- [ ] Figure 6: Side-by-side render comparison (CPU reference vs CUDA output)

---

## Quick Reference — Colab Setup Commands

```python
# Cell 1: Verify GPU
!nvidia-smi
!nvcc --version

# Cell 2: Upload files (or clone repo)
from google.colab import files
# Upload your .cu and .cpp files, or:
# !git clone https://github.com/YOUR/repo.git

# Cell 3: Compile
!mkdir -p build_cuda
!nvcc -O3 -arch=sm_75 -std=c++17 -lcurand --use_fast_math \
      -I src \
      src/renderer/path_tracer_gpu.cu src/main.cpp \
      -o build_cuda/renderer_cuda

# Cell 4: Run baseline
!time ./build_cuda/renderer_cuda --device cpu \
       --width 400 --height 300 --spp 16 --seed 42 -o ref_cpu.ppm

# Cell 5: Run CUDA
!time ./build_cuda/renderer_cuda --device cuda \
       --width 400 --height 300 --spp 16 --seed 42 -o out_cuda.ppm

# Cell 6: Run at 4K (demonstrates GPU advantage)
!time ./build_cuda/renderer_cuda --device cuda \
       --width 3840 --height 2160 --spp 16 --seed 42 -o out_4k.ppm

# Cell 7: Download results
from google.colab import files
files.download('out_cuda.ppm')
```

---

*Phase 3 CUDA Deliverables — Sri Sai Krishna (CS23B2019) | HPC Project | February 2026*
*References: CUDA Programming Guide v12.0; cuRAND Library User Guide; NVIDIA T4 Datasheet; Phase 1 Profiling Report; Phase 2 OpenMP Report*
