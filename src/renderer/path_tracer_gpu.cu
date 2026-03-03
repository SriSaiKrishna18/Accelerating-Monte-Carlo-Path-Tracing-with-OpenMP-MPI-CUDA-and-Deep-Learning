// path_tracer_gpu.cu
// Phase 3: CUDA GPU Ray Tracer — Self-Contained Standalone
// Monte Carlo Path Tracing with cuRAND, Constant Memory, Iterative trace_ray
//
// Compile: nvcc -O3 -arch=sm_75 -std=c++17 -lcurand --use_fast_math path_tracer_gpu.cu -o renderer_cuda
//
// Usage:
//   ./renderer_cuda --device cuda --width 400 --height 300 --spp 16 --seed 42
//   ./renderer_cuda --device cpu  --width 400 --height 300 --spp 16 --seed 42
//
// Author: Sri Sai Krishna (CS23B2019) | Course: High Performance Computing | February 2026

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

// ═══════════════════════════════════════════════════════════════════════════════
// Vec3 — Register-resident, all __host__ __device__ inline
// ═══════════════════════════════════════════════════════════════════════════════

struct Vec3 {
    float x, y, z;

    __host__ __device__ Vec3 operator+(const Vec3& b) const { return {x+b.x, y+b.y, z+b.z}; }
    __host__ __device__ Vec3 operator-(const Vec3& b) const { return {x-b.x, y-b.y, z-b.z}; }
    __host__ __device__ Vec3 operator*(float t)       const { return {x*t, y*t, z*t}; }
    __host__ __device__ Vec3 operator*(const Vec3& b) const { return {x*b.x, y*b.y, z*b.z}; }
    __host__ __device__ Vec3 operator/(float t)       const { float inv=1.0f/t; return {x*inv, y*inv, z*inv}; }
    __host__ __device__ Vec3 operator-()              const { return {-x, -y, -z}; }
    __host__ __device__ Vec3& operator+=(const Vec3& b) { x+=b.x; y+=b.y; z+=b.z; return *this; }
    __host__ __device__ Vec3& operator*=(float t) { x*=t; y*=t; z*=t; return *this; }

    __host__ __device__ float dot(const Vec3& b)   const { return x*b.x + y*b.y + z*b.z; }
    __host__ __device__ float length_sq()          const { return x*x + y*y + z*z; }
    __host__ __device__ float length()             const { return sqrtf(length_sq()); }
    __host__ __device__ Vec3  unit()               const { float l=length(); Vec3 z0={0,0,0}; return (l>1e-8f) ? Vec3{x/l,y/l,z/l} : z0; }
    __host__ __device__ Vec3  cross(const Vec3& b) const {
        return {y*b.z - z*b.y, z*b.x - x*b.z, x*b.y - y*b.x};
    }
    __host__ __device__ Vec3 reflect(const Vec3& n) const {
        return *this - n * (2.0f * this->dot(n));
    }
    __host__ __device__ bool near_zero() const {
        return (fabsf(x) < 1e-8f) && (fabsf(y) < 1e-8f) && (fabsf(z) < 1e-8f);
    }
};

using Color = Vec3;

// ═══════════════════════════════════════════════════════════════════════════════
// Ray
// ═══════════════════════════════════════════════════════════════════════════════

struct Ray {
    Vec3 origin, direction;
    __host__ __device__ Vec3 at(float t) const { return origin + direction * t; }
};

__host__ __device__ inline Ray make_ray(Vec3 o, Vec3 d) {
    Ray r; r.origin = o; r.direction = d; return r;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Scene Geometry — stored in constant memory on GPU
// ═══════════════════════════════════════════════════════════════════════════════

struct Sphere {
    Vec3  center;
    float radius;
    Vec3  albedo;       // diffuse color
    Vec3  emission;     // emissive color (lights)
    int   material;     // 0=diffuse, 1=metal, 2=dielectric
    float fuzz;         // metal fuzz parameter
};

// Cornell Box: 8 objects in constant memory
// Constant memory: cached, broadcast to all threads in a warp — ideal for scene data
// Total: 8 × sizeof(Sphere) ≈ 384 bytes (well within 64KB limit)
#define MAX_SPHERES 8
__constant__ Sphere d_scene[MAX_SPHERES];
__constant__ int    d_num_spheres;

// (Host-side scene is constructed locally in render_cpu and setup_scene)

// ═══════════════════════════════════════════════════════════════════════════════
// HitRecord
// ═══════════════════════════════════════════════════════════════════════════════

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

// ═══════════════════════════════════════════════════════════════════════════════
// Sphere Intersection — identical for CPU and GPU
// ═══════════════════════════════════════════════════════════════════════════════

__host__ __device__ bool sphere_hit(const Sphere& s, const Ray& r,
                                      float t_min, float t_max, HitRecord& rec) {
    Vec3  oc   = r.origin - s.center;
    float a    = r.direction.dot(r.direction);
    float hb   = oc.dot(r.direction);          // half-b optimization
    float c    = oc.dot(oc) - s.radius * s.radius;
    float disc = hb * hb - a * c;

    if (disc < 0) return false;

    float sq   = sqrtf(disc);
    float root = (-hb - sq) / a;
    if (root < t_min || root > t_max) {
        root = (-hb + sq) / a;
        if (root < t_min || root > t_max) return false;
    }

    rec.t          = root;
    rec.point      = r.at(root);
    Vec3 outward   = (rec.point - s.center) / s.radius;
    rec.front_face = r.direction.dot(outward) < 0;
    rec.normal     = rec.front_face ? outward : outward * -1.0f;
    rec.albedo     = s.albedo;
    rec.emission   = s.emission;
    rec.material   = s.material;
    rec.fuzz       = s.fuzz;
    return true;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Scene Intersection — GPU version reads from constant memory
// ═══════════════════════════════════════════════════════════════════════════════

__device__ bool scene_hit_gpu(const Ray& r, float t_min, float t_max, HitRecord& rec) {
    HitRecord tmp;
    bool  hit_any  = false;
    float closest  = t_max;

    for (int i = 0; i < d_num_spheres; i++) {
        if (sphere_hit(d_scene[i], r, t_min, closest, tmp)) {
            hit_any = true;
            closest = tmp.t;
            rec     = tmp;
        }
    }
    return hit_any;
}

// CPU version reads from host global
bool scene_hit_cpu(const Sphere* scene, int num_spheres,
                   const Ray& r, float t_min, float t_max, HitRecord& rec) {
    HitRecord tmp;
    bool  hit_any  = false;
    float closest  = t_max;

    for (int i = 0; i < num_spheres; i++) {
        if (sphere_hit(scene[i], r, t_min, closest, tmp)) {
            hit_any = true;
            closest = tmp.t;
            rec     = tmp;
        }
    }
    return hit_any;
}

// ═══════════════════════════════════════════════════════════════════════════════
// cuRAND Helpers (GPU only) — Deliverable 3
// ═══════════════════════════════════════════════════════════════════════════════

__device__ float rand_float_gpu(curandState* state) {
    return curand_uniform(state);
}

__device__ Vec3 random_in_unit_sphere_gpu(curandState* state) {
    for (int i = 0; i < 100; i++) {
        Vec3 p = {2.0f * rand_float_gpu(state) - 1.0f,
                  2.0f * rand_float_gpu(state) - 1.0f,
                  2.0f * rand_float_gpu(state) - 1.0f};
        if (p.length_sq() < 1.0f) return p;
    }
    Vec3 fb = {0.0f, 1.0f, 0.0f};
    return fb; // fallback
}

__device__ Vec3 random_unit_vector_gpu(curandState* state) {
    return random_in_unit_sphere_gpu(state).unit();
}

// ═══════════════════════════════════════════════════════════════════════════════
// CPU RNG — XorShift64 (matching Phase 2 design)
// ═══════════════════════════════════════════════════════════════════════════════

struct XorShift64 {
    uint64_t state;
    void seed(uint64_t s) { state = s ? s : 1; }
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    float next_float() {
        return (float)((next() >> 11) * (1.0 / 9007199254740992.0));
    }
};

Vec3 random_in_unit_sphere_cpu(XorShift64& rng) {
    for (int i = 0; i < 100; i++) {
        Vec3 p = {2.0f * rng.next_float() - 1.0f,
                  2.0f * rng.next_float() - 1.0f,
                  2.0f * rng.next_float() - 1.0f};
        if (p.length_sq() < 1.0f) return p;
    }
    Vec3 fb = {0.0f, 1.0f, 0.0f};
    return fb;
}

Vec3 random_unit_vector_cpu(XorShift64& rng) {
    return random_in_unit_sphere_cpu(rng).unit();
}

// ═══════════════════════════════════════════════════════════════════════════════
// Scatter Functions — GPU
// ═══════════════════════════════════════════════════════════════════════════════

__device__ bool scatter_diffuse_gpu(const Ray& r_in, const HitRecord& rec,
                                     Vec3& attenuation, Ray& scattered,
                                     curandState* state) {
    Vec3 scatter_dir = rec.normal + random_unit_vector_gpu(state);
    if (scatter_dir.near_zero()) scatter_dir = rec.normal;
    scattered   = make_ray(rec.point, scatter_dir);
    attenuation = rec.albedo;
    return true;
}

__device__ bool scatter_metal_gpu(const Ray& r_in, const HitRecord& rec,
                                   Vec3& attenuation, Ray& scattered,
                                   curandState* state) {
    Vec3 reflected = r_in.direction.unit().reflect(rec.normal);
    scattered   = make_ray(rec.point, reflected + random_in_unit_sphere_gpu(state) * rec.fuzz);
    attenuation = rec.albedo;
    return scattered.direction.dot(rec.normal) > 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Scatter Functions — CPU
// ═══════════════════════════════════════════════════════════════════════════════

bool scatter_diffuse_cpu(const Ray& r_in, const HitRecord& rec,
                          Vec3& attenuation, Ray& scattered,
                          XorShift64& rng) {
    Vec3 scatter_dir = rec.normal + random_unit_vector_cpu(rng);
    if (scatter_dir.near_zero()) scatter_dir = rec.normal;
    scattered   = make_ray(rec.point, scatter_dir);
    attenuation = rec.albedo;
    return true;
}

bool scatter_metal_cpu(const Ray& r_in, const HitRecord& rec,
                        Vec3& attenuation, Ray& scattered,
                        XorShift64& rng) {
    Vec3 reflected = r_in.direction.unit().reflect(rec.normal);
    scattered   = make_ray(rec.point, reflected + random_in_unit_sphere_cpu(rng) * rec.fuzz);
    attenuation = rec.albedo;
    return scattered.direction.dot(rec.normal) > 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Iterative trace_ray — GPU (no recursion, CUDA stack-safe)
// Deliverable 1: Core CUDA Ray Tracing Kernel
// ═══════════════════════════════════════════════════════════════════════════════

__device__ Color trace_ray_gpu(Ray r, curandState* state, int max_depth) {
    Color throughput = {1.0f, 1.0f, 1.0f};
    Color emitted    = {0.0f, 0.0f, 0.0f};

    for (int depth = 0; depth < max_depth; depth++) {
        HitRecord rec;
        if (!scene_hit_gpu(r, 0.001f, 1e9f, rec)) {
            // Sky gradient (background)
            Vec3  unit_dir = r.direction.unit();
            float t        = 0.5f * (unit_dir.y + 1.0f);
            Color sky      = Vec3{1.0f, 1.0f, 1.0f} * (1.0f - t) + Vec3{0.5f, 0.7f, 1.0f} * t;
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
            did_scatter = scatter_diffuse_gpu(r, rec, attenuation, scattered, state);
        else if (rec.material == 1)
            did_scatter = scatter_metal_gpu(r, rec, attenuation, scattered, state);

        if (!did_scatter) break;

        throughput = throughput * attenuation;
        r          = scattered;

        // Russian Roulette termination (unbiased path termination)
        if (depth > 3) {
            float p = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
            if (rand_float_gpu(state) > p) break;
            throughput = throughput / p;
        }
    }
    return emitted;
}

// CPU version — iterative trace_ray for fair comparison
Color trace_ray_cpu(const Sphere* scene, int num_spheres,
                    Ray r, XorShift64& rng, int max_depth) {
    Color throughput = {1.0f, 1.0f, 1.0f};
    Color emitted    = {0.0f, 0.0f, 0.0f};

    for (int depth = 0; depth < max_depth; depth++) {
        HitRecord rec;
        if (!scene_hit_cpu(scene, num_spheres, r, 0.001f, 1e9f, rec)) {
            Vec3  unit_dir = r.direction.unit();
            float t        = 0.5f * (unit_dir.y + 1.0f);
            Color sky      = Vec3{1.0f, 1.0f, 1.0f} * (1.0f - t) + Vec3{0.5f, 0.7f, 1.0f} * t;
            emitted += throughput * sky;
            break;
        }

        emitted += throughput * rec.emission;

        Vec3 attenuation;
        Ray  scattered;
        bool did_scatter = false;

        if (rec.material == 0)
            did_scatter = scatter_diffuse_cpu(r, rec, attenuation, scattered, rng);
        else if (rec.material == 1)
            did_scatter = scatter_metal_cpu(r, rec, attenuation, scattered, rng);

        if (!did_scatter) break;

        throughput = throughput * attenuation;
        r          = scattered;

        if (depth > 3) {
            float p = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
            if (rng.next_float() > p) break;
            throughput = throughput / p;
        }
    }
    return emitted;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Camera
// ═══════════════════════════════════════════════════════════════════════════════

struct Camera {
    Vec3 origin, lower_left, horizontal, vertical;

    __host__ __device__ Ray get_ray(float u, float v) const {
        Vec3 dir = lower_left + horizontal * u + vertical * v - origin;
        return make_ray(origin, dir);
    }
};

Camera make_camera(Vec3 lookfrom, Vec3 lookat, Vec3 vup,
                   float vfov, float aspect) {
    Camera cam;
    cam.origin      = lookfrom;
    float theta     = vfov * 3.14159265f / 180.0f;
    float h_half    = tanf(theta / 2.0f);
    Vec3  w         = (lookfrom - lookat).unit();
    Vec3  u         = vup.cross(w).unit();
    Vec3  v         = w.cross(u);
    cam.horizontal  = u * (2.0f * h_half * aspect);
    cam.vertical    = v * (2.0f * h_half);
    cam.lower_left  = cam.origin - cam.horizontal * 0.5f
                                 - cam.vertical   * 0.5f - w;
    return cam;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Cornell Box Scene Setup
// Scene matches the project's cornell_box.cpp but with CUDA-style materials
// 8 spheres → fits in constant memory (384 bytes)
// ═══════════════════════════════════════════════════════════════════════════════

void setup_scene(Sphere* scene, int& num_spheres) {
    num_spheres = 8;

    // Cornell Box walls (large spheres approximating planes)
    //                     center                    radius   albedo                 emission          mat  fuzz
    scene[0] = {{  0.0f, -1000.0f, 0.0f},  1000.0f, {0.73f,0.73f,0.73f}, {0,0,0}, 0, 0};   // floor
    scene[1] = {{  0.0f,  1001.5f, 0.0f},  1000.0f, {0.73f,0.73f,0.73f}, {0,0,0}, 0, 0};   // ceiling
    scene[2] = {{-1001.5f, 0.5f,   0.0f},  1000.0f, {0.65f,0.05f,0.05f}, {0,0,0}, 0, 0};   // left (red)
    scene[3] = {{ 1001.5f, 0.5f,   0.0f},  1000.0f, {0.12f,0.45f,0.15f}, {0,0,0}, 0, 0};   // right (green)
    scene[4] = {{  0.0f,   0.5f,  -1001.5f},1000.0f,{0.73f,0.73f,0.73f}, {0,0,0}, 0, 0};   // back wall

    // Objects
    scene[5] = {{-0.35f, 0.2f, -0.5f}, 0.2f, {0.8f,0.6f,0.2f}, {0,0,0},           1, 0.05f}; // gold (metal)
    scene[6] = {{ 0.35f, 0.2f, -0.4f}, 0.2f, {0.1f,0.2f,0.9f}, {0,0,0},           0, 0};     // blue (diffuse)
    scene[7] = {{  0.0f, 0.9f, -0.5f}, 0.1f, {1.0f,1.0f,1.0f}, {4.0f,4.0f,4.0f},  0, 0};     // area light
}

// ═══════════════════════════════════════════════════════════════════════════════
// CUDA Error Checking Macro
// ═══════════════════════════════════════════════════════════════════════════════

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d — %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ═══════════════════════════════════════════════════════════════════════════════
// cuRAND Initialization Kernel — Deliverable 3
// Per-pixel deterministic seeding: seed + y*width + x (same as Phase 2 OpenMP)
// ═══════════════════════════════════════════════════════════════════════════════

__global__ void init_curand(curandState* states, int width, int height,
                             unsigned long long seed) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    curand_init(seed + idx, 0, 0, &states[idx]);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main Render Kernel — one thread per pixel, all SPP computed per thread
// Deliverable 1: CUDA Ray Tracing Kernel
// ═══════════════════════════════════════════════════════════════════════════════

__global__ void render_kernel(float* out_r, float* out_g, float* out_b,
                               curandState* states,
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
        float u = (x + rand_float_gpu(state)) / (float)(width  - 1);
        float v = (y + rand_float_gpu(state)) / (float)(height - 1);
        Ray   r = cam.get_ray(u, v);
        pixel  += trace_ray_gpu(r, state, max_depth);
    }

    pixel = pixel / (float)spp;

    // Gamma correction (gamma = 2.0)
    pixel.x = sqrtf(fmaxf(pixel.x, 0.0f));
    pixel.y = sqrtf(fmaxf(pixel.y, 0.0f));
    pixel.z = sqrtf(fmaxf(pixel.z, 0.0f));

    // SoA output — Deliverable 2: coalesced memory writes
    out_r[idx] = pixel.x;
    out_g[idx] = pixel.y;
    out_b[idx] = pixel.z;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Host Launch — CUDA Render
// ═══════════════════════════════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════════════════════════════
// Statistics helper
// ═══════════════════════════════════════════════════════════════════════════════

struct BenchStats {
    float mean, std_dev, cv, ci95_lo, ci95_hi;
    float min_val, max_val;
};

BenchStats compute_stats(const std::vector<float>& times) {
    BenchStats s = {};
    int n = (int)times.size();
    if (n == 0) return s;
    float sum = 0;
    s.min_val = times[0]; s.max_val = times[0];
    for (float t : times) {
        sum += t;
        if (t < s.min_val) s.min_val = t;
        if (t > s.max_val) s.max_val = t;
    }
    s.mean = sum / n;
    float sq_sum = 0;
    for (float t : times) sq_sum += (t - s.mean) * (t - s.mean);
    s.std_dev = (n > 1) ? sqrtf(sq_sum / (n - 1)) : 0;
    s.cv = (s.mean > 0) ? (s.std_dev / s.mean * 100.0f) : 0;
    // t-value for 95% CI with n-1 df (approximation for small n)
    float t_val = (n <= 5) ? 2.776f : (n <= 10) ? 2.262f : 2.045f;
    float margin = t_val * s.std_dev / sqrtf((float)n);
    s.ci95_lo = s.mean - margin;
    s.ci95_hi = s.mean + margin;
    return s;
}

float render_cuda(int width, int height, int spp, int max_depth,
                  unsigned long long seed, float* h_r, float* h_g, float* h_b,
                  int block_dim = 16, int num_runs = 1, bool verbose = false) {

    int num_pixels = width * height;

    // ── Device buffers (SoA layout — Deliverable 2) ──
    float*       d_r;
    float*       d_g;
    float*       d_b;
    curandState* d_states;

    CUDA_CHECK(cudaMalloc(&d_r,      num_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g,      num_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b,      num_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_states, num_pixels * sizeof(curandState)));

    // ── Upload Cornell Box scene to constant memory ──
    Sphere h_scene[MAX_SPHERES];
    int    h_num;
    setup_scene(h_scene, h_num);

    // Measure H→D transfer time
    cudaEvent_t h2d_start, h2d_stop;
    CUDA_CHECK(cudaEventCreate(&h2d_start));
    CUDA_CHECK(cudaEventCreate(&h2d_stop));
    CUDA_CHECK(cudaEventRecord(h2d_start));
    CUDA_CHECK(cudaMemcpyToSymbol(d_scene, h_scene, h_num * sizeof(Sphere)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_num_spheres, &h_num, sizeof(int)));
    CUDA_CHECK(cudaEventRecord(h2d_stop));
    CUDA_CHECK(cudaDeviceSynchronize());
    float h2d_ms;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_stop));

    // ── Camera setup ──
    float aspect = (float)width / height;
    Camera cam = make_camera(
        {0.0f, 0.5f, 1.5f},   // lookfrom
        {0.0f, 0.3f, 0.0f},   // lookat
        {0.0f, 1.0f, 0.0f},   // up
        60.0f, aspect
    );

    // ── Thread/block configuration ──
    dim3 block(block_dim, block_dim);
    dim3 grid((width  + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    // ── Query theoretical occupancy ──
    if (verbose || num_runs > 1) {
        int max_active_blocks = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_active_blocks, render_kernel, block_dim * block_dim, 0);
        int device_id;
        cudaGetDevice(&device_id);
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, device_id);
        int max_blocks_per_sm = prop.maxBlocksPerMultiProcessor;
        float occupancy = (float)max_active_blocks / max_blocks_per_sm * 100.0f;
        printf("Occupancy: %d/%d blocks/SM = %.1f%%\n",
               max_active_blocks, max_blocks_per_sm, occupancy);
        printf("Grid: (%d, %d) = %d blocks, Block: (%d, %d) = %d threads\n",
               grid.x, grid.y, grid.x * grid.y,
               block.x, block.y, block.x * block.y);
    }

    // ── Initialize cuRAND states ──
    init_curand<<<grid, block>>>(d_states, width, height, seed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ── Warmup run (discard — JIT compilation + cache warming) ──
    render_kernel<<<grid, block>>>(d_r, d_g, d_b, d_states, cam,
                                    width, height, spp, max_depth);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Re-initialize cuRAND for clean runs
    init_curand<<<grid, block>>>(d_states, width, height, seed);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ── Timed runs ──
    std::vector<float> run_times;
    cudaEvent_t t_start, t_stop;
    CUDA_CHECK(cudaEventCreate(&t_start));
    CUDA_CHECK(cudaEventCreate(&t_stop));

    for (int run = 0; run < num_runs; run++) {
        // Re-seed for deterministic comparison
        init_curand<<<grid, block>>>(d_states, width, height, seed);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(t_start));
        render_kernel<<<grid, block>>>(d_r, d_g, d_b, d_states, cam,
                                        width, height, spp, max_depth);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(t_stop));
        CUDA_CHECK(cudaDeviceSynchronize());

        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t_start, t_stop));
        run_times.push_back(ms);
    }

    BenchStats stats = compute_stats(run_times);

    // ── Measure D→H transfer time ──
    cudaEvent_t d2h_start, d2h_stop;
    CUDA_CHECK(cudaEventCreate(&d2h_start));
    CUDA_CHECK(cudaEventCreate(&d2h_stop));
    CUDA_CHECK(cudaEventRecord(d2h_start));
    CUDA_CHECK(cudaMemcpy(h_r, d_r, num_pixels * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_g, d_g, num_pixels * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b, d_b, num_pixels * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(d2h_stop));
    CUDA_CHECK(cudaDeviceSynchronize());
    float d2h_ms;
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_stop));

    if (num_runs > 1) {
        printf("Kernel runs: %d | Mean: %.3f ms | Std: %.3f ms | CV: %.1f%%\n",
               num_runs, stats.mean, stats.std_dev, stats.cv);
        printf("95%% CI: [%.3f, %.3f] ms | Min: %.3f | Max: %.3f\n",
               stats.ci95_lo, stats.ci95_hi, stats.min_val, stats.max_val);
        printf("H->D transfer: %.3f ms | D->H transfer: %.3f ms\n", h2d_ms, d2h_ms);
    }

    // ── Cleanup ──
    CUDA_CHECK(cudaFree(d_r));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_states));
    CUDA_CHECK(cudaEventDestroy(t_start));
    CUDA_CHECK(cudaEventDestroy(t_stop));
    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_stop));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_stop));

    return stats.mean;
}

// ═══════════════════════════════════════════════════════════════════════════════
// CPU Serial Render (baseline for speedup comparison)
// ═══════════════════════════════════════════════════════════════════════════════

float render_cpu_single(int width, int height, int spp, int max_depth,
                        unsigned long long seed, float* h_r, float* h_g, float* h_b) {

    Sphere scene[MAX_SPHERES];
    int    num_spheres;
    setup_scene(scene, num_spheres);

    float aspect = (float)width / height;
    Camera cam = make_camera(
        {0.0f, 0.5f, 1.5f},
        {0.0f, 0.3f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        60.0f, aspect
    );

    auto t0 = std::chrono::high_resolution_clock::now();

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            XorShift64 rng;
            rng.seed(seed + idx);  // same deterministic per-pixel seed as GPU

            Color pixel = {0.0f, 0.0f, 0.0f};
            for (int s = 0; s < spp; s++) {
                float u = (x + rng.next_float()) / (float)(width  - 1);
                float v = (y + rng.next_float()) / (float)(height - 1);
                Ray   r = cam.get_ray(u, v);
                pixel  += trace_ray_cpu(scene, num_spheres, r, rng, max_depth);
            }
            pixel = pixel / (float)spp;

            // Gamma correction
            h_r[idx] = sqrtf(fmaxf(pixel.x, 0.0f));
            h_g[idx] = sqrtf(fmaxf(pixel.y, 0.0f));
            h_b[idx] = sqrtf(fmaxf(pixel.z, 0.0f));
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return ms;
}

float render_cpu(int width, int height, int spp, int max_depth,
                 unsigned long long seed, float* h_r, float* h_g, float* h_b,
                 int num_runs = 1, bool verbose = false) {
    // Warmup run (cache warming)
    render_cpu_single(width, height, spp, max_depth, seed, h_r, h_g, h_b);

    std::vector<float> run_times;
    for (int run = 0; run < num_runs; run++) {
        float ms = render_cpu_single(width, height, spp, max_depth, seed,
                                      h_r, h_g, h_b);
        run_times.push_back(ms);
    }

    BenchStats stats = compute_stats(run_times);
    if (num_runs > 1) {
        printf("CPU runs: %d | Mean: %.3f ms | Std: %.3f ms | CV: %.1f%%\n",
               num_runs, stats.mean, stats.std_dev, stats.cv);
        printf("95%% CI: [%.3f, %.3f] ms | Min: %.3f | Max: %.3f\n",
               stats.ci95_lo, stats.ci95_hi, stats.min_val, stats.max_val);
    }
    return stats.mean;
}

// ═══════════════════════════════════════════════════════════════════════════════
// PPM Writer
// ═══════════════════════════════════════════════════════════════════════════════

void write_ppm(const char* filename, float* r, float* g, float* b,
               int width, int height) {
    FILE* fp = fopen(filename, "wb");
    if (!fp) { fprintf(stderr, "Error: cannot open %s\n", filename); return; }

    fprintf(fp, "P6\n%d %d\n255\n", width, height);

    // PPM writes top-to-bottom; our y=0 is bottom, so flip
    for (int y = height - 1; y >= 0; y--) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            unsigned char pixel[3];
            pixel[0] = (unsigned char)(fminf(fmaxf(r[idx], 0.0f), 1.0f) * 255.999f);
            pixel[1] = (unsigned char)(fminf(fmaxf(g[idx], 0.0f), 1.0f) * 255.999f);
            pixel[2] = (unsigned char)(fminf(fmaxf(b[idx], 0.0f), 1.0f) * 255.999f);
            fwrite(pixel, 1, 3, fp);
        }
    }
    fclose(fp);
    printf("Saved: %s (%dx%d)\n", filename, width, height);
}

// ═══════════════════════════════════════════════════════════════════════════════
// GPU Device Info
// ═══════════════════════════════════════════════════════════════════════════════

void print_gpu_info() {
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);

    printf("╔══════════════════════════════════════════════╗\n");
    printf("║  GPU: %-38s ║\n", prop.name);
    printf("╠══════════════════════════════════════════════╣\n");
    printf("║  CUDA Cores:        %-24d ║\n", prop.multiProcessorCount * 64);
    printf("║  SMs:               %-24d ║\n", prop.multiProcessorCount);
    printf("║  Clock:             %-20.0f MHz ║\n", prop.clockRate / 1000.0);
    printf("║  Global Memory:     %-20.1f MB  ║\n", prop.totalGlobalMem / 1048576.0);
    printf("║  Constant Memory:   %-20.1f KB  ║\n", prop.totalConstMem / 1024.0);
    printf("║  Shared Mem/Block:  %-20.1f KB  ║\n", prop.sharedMemPerBlock / 1024.0);
    printf("║  Max Threads/Block: %-24d ║\n", prop.maxThreadsPerBlock);
    printf("║  Warp Size:         %-24d ║\n", prop.warpSize);
    printf("║  Compute Cap:       %d.%-22d ║\n", prop.major, prop.minor);
    printf("╚══════════════════════════════════════════════╝\n\n");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main — CLI interface
// ═══════════════════════════════════════════════════════════════════════════════

int main(int argc, char* argv[]) {
    // Defaults
    std::string device    = "cuda";
    int         width     = 400;
    int         height    = 300;
    int         spp       = 16;
    int         max_depth = 5;
    uint64_t    seed      = 42;
    std::string output    = "";
    int         block_dim = 16;
    int         num_runs  = 5;   // Statistical rigor: multiple trials
    bool        quiet     = false;

    // Parse CLI
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if      (arg == "--device"  && i+1 < argc) device    = argv[++i];
        else if (arg == "--width"   && i+1 < argc) width     = atoi(argv[++i]);
        else if (arg == "--height"  && i+1 < argc) height    = atoi(argv[++i]);
        else if (arg == "--spp"     && i+1 < argc) spp       = atoi(argv[++i]);
        else if (arg == "--depth"   && i+1 < argc) max_depth = atoi(argv[++i]);
        else if (arg == "--seed"    && i+1 < argc) seed      = strtoull(argv[++i], NULL, 10);
        else if (arg == "-o"        && i+1 < argc) output    = argv[++i];
        else if (arg == "--output"  && i+1 < argc) output    = argv[++i];
        else if (arg == "--block"   && i+1 < argc) block_dim = atoi(argv[++i]);
        else if (arg == "--runs"    && i+1 < argc) num_runs  = atoi(argv[++i]);
        else if (arg == "--quiet" || arg == "-q") quiet = true;
        else if (arg == "--help" || arg == "-h") {
            printf("Usage: %s [options]\n", argv[0]);
            printf("  --device cpu|cuda|both  Rendering device (default: cuda)\n");
            printf("  --width  <int>    Image width (default: 400)\n");
            printf("  --height <int>    Image height (default: 300)\n");
            printf("  --spp    <int>    Samples per pixel (default: 16)\n");
            printf("  --depth  <int>    Max bounce depth (default: 5)\n");
            printf("  --seed   <int>    Random seed (default: 42)\n");
            printf("  -o       <file>   Output PPM file\n");
            printf("  --block  <int>    CUDA block dimension (default: 16)\n");
            printf("  --runs   <int>    Number of timed trials (default: 5)\n");
            printf("  --quiet           Minimal output\n");
            return 0;
        }
    }

    if (output.empty())
        output = (device == "cuda") ? "out_cuda.ppm" : "out_cpu.ppm";

    int num_pixels = width * height;
    float* h_r = new float[num_pixels];
    float* h_g = new float[num_pixels];
    float* h_b = new float[num_pixels];

    // NOTE: Both CPU and CUDA paths use float32 precision (Vec3 { float x,y,z }).
    // This is a controlled comparison — no float-vs-double confound.
    // Phase 1/2 baselines used double precision, so cross-phase comparisons
    // include a precision change that should be disclosed.

    if (!quiet) {
        printf("╔══════════════════════════════════════════════╗\n");
        printf("║  Phase 3: CUDA Monte Carlo Path Tracer      ║\n");
        printf("║  Sri Sai Krishna (CS23B2019)                 ║\n");
        printf("║  Precision: float32 (both CPU and CUDA)      ║\n");
        printf("╚══════════════════════════════════════════════╝\n\n");
    }

    if (device == "cuda") {
        if (!quiet) print_gpu_info();

        if (!quiet) {
            printf("Config: %dx%d, %d spp, depth %d, seed %llu, block %dx%d, runs %d\n",
                   width, height, spp, max_depth, (unsigned long long)seed,
                   block_dim, block_dim, num_runs);
        }

        float ms = render_cuda(width, height, spp, max_depth, seed,
                                h_r, h_g, h_b, block_dim, num_runs, !quiet);

        double total_rays  = (double)width * height * spp;
        double rays_per_s  = total_rays / (ms / 1000.0);

        printf("CUDA Render Time: %.3f ms (%.6f s)\n", ms, ms / 1000.0);
        printf("Total Rays:   %.0f\n", total_rays);
        printf("Throughput:   %.2e rays/sec\n", rays_per_s);

        write_ppm(output.c_str(), h_r, h_g, h_b, width, height);

    } else if (device == "cpu") {
        if (!quiet) {
            printf("Config: %dx%d, %d spp, depth %d, seed %llu (CPU serial float32), runs %d\n",
                   width, height, spp, max_depth, (unsigned long long)seed, num_runs);
        }

        float ms = render_cpu(width, height, spp, max_depth, seed,
                               h_r, h_g, h_b, num_runs, !quiet);

        double total_rays = (double)width * height * spp;
        double rays_per_s = total_rays / (ms / 1000.0);

        printf("CPU Render Time: %.3f ms (%.6f s)\n", ms, ms / 1000.0);
        printf("Total Rays:   %.0f\n", total_rays);
        printf("Throughput:   %.2e rays/sec\n", rays_per_s);

        write_ppm(output.c_str(), h_r, h_g, h_b, width, height);

    } else if (device == "both") {
        // Fair controlled comparison: same machine, same precision (float32)
        if (!quiet) print_gpu_info();

        printf("═══ CPU Serial Baseline (float32, %d runs + warmup) ═══\n", num_runs);
        float cpu_ms = render_cpu(width, height, spp, max_depth, seed,
                                   h_r, h_g, h_b, num_runs, true);
        printf("CPU Mean Time: %.3f ms\n", cpu_ms);
        write_ppm("out_cpu.ppm", h_r, h_g, h_b, width, height);

        printf("\n═══ CUDA GPU (float32, %d runs + warmup) ═══\n", num_runs);
        float cuda_ms = render_cuda(width, height, spp, max_depth, seed,
                                     h_r, h_g, h_b, block_dim, num_runs, true);
        printf("CUDA Mean Time: %.3f ms\n", cuda_ms);
        write_ppm("out_cuda.ppm", h_r, h_g, h_b, width, height);

        double cpu_rps  = (double)width*height*spp / (cpu_ms/1000.0);
        double cuda_rps = (double)width*height*spp / (cuda_ms/1000.0);

        printf("\n═══ Speedup Summary (same-machine, float32 vs float32) ═══\n");
        printf("CPU (float32):  %.3f ms | %.2e rays/sec\n", cpu_ms, cpu_rps);
        printf("CUDA (float32): %.3f ms | %.2e rays/sec\n", cuda_ms, cuda_rps);
        printf("Speedup:        %.2fx (wall-clock, same machine)\n", cpu_ms / cuda_ms);

    } else {
        fprintf(stderr, "Unknown device: %s (use cpu, cuda, or both)\n", device.c_str());
        delete[] h_r; delete[] h_g; delete[] h_b;
        return 1;
    }

    delete[] h_r;
    delete[] h_g;
    delete[] h_b;
    return 0;
}
