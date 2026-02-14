# Phase 2: OpenMP Parallelization Implementation Guide

**Project:** Accelerating Monte Carlo Path Tracing via Hybrid Parallelization  
**Phase:** 2 of 4 (CPU Multi-threading)  
**Expected Speedup:** 6-8× on 8-core CPU  
**Status:** Implementation Ready (Profiling Complete)

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Profiling Insights Recap](#profiling-insights-recap)
3. [OpenMP Fundamentals](#openmp-fundamentals)
4. [Parallelization Strategy](#parallelization-strategy)
5. [Thread Safety Analysis](#thread-safety-analysis)
6. [Memory Model Considerations](#memory-model-considerations)
7. [Load Balancing Strategy](#load-balancing-strategy)
8. [False Sharing Mitigation](#false-sharing-mitigation)
9. [Implementation Roadmap](#implementation-roadmap)
10. [Testing & Validation](#testing-validation)
11. [Performance Measurement](#performance-measurement)
12. [Expected Results](#expected-results)
13. [Common Pitfalls](#common-pitfalls)
14. [Debugging Strategies](#debugging-strategies)
15. [Optimization Tuning](#optimization-tuning)

---

## Executive Summary

### What We're Doing

**Goal:** Parallelize the pixel rendering loop using OpenMP to achieve 6-8× speedup on an 8-core CPU.

**Based on profiling findings:**
- **91.1% of runtime** is in `trace_ray()` function
- **Embarrassingly parallel:** Each pixel is completely independent
- **No dependencies:** Pixels can be computed in any order
- **Prediction (Amdahl's Law):** 6× realistic speedup (7.5× theoretical)

### Why OpenMP First?

**Strategic reasons:**
1. **Lowest implementation effort:** Single pragma directive (1 line of code)
2. **Validates profiling predictions:** Tests if 91.1% is truly parallelizable
3. **Foundation for hybrid model:** OpenMP + CUDA will combine later
4. **Incremental risk:** Easy to revert if something breaks

### What Changes

**Before (Serial):**
```
Render time: 2.55 seconds (400×300, 16 SPP)
CPU utilization: 12.5% (1 core out of 8)
```

**After (OpenMP):**
```
Render time: ~0.34 seconds (6× faster)
CPU utilization: ~95% (all 8 cores busy)
```

---

## Profiling Insights Recap

### What Profiling Told Us

**Layer 1 (gprof) - The "Where":**
```
main [99.5%]
└── PathTracerCPU::render [99.3%]
    └── Pixel loop [91.1%] ← PARALLELIZE THIS
        └── trace_ray(x, y) [91.1%]
```

**Key insight:** The nested pixel loop (`for y { for x { ... } }`) is the **primary parallelization target**.

**Layer 2 (gcov) - The "Exactly Where":**
- Pixel loop executes: 120,000 iterations (400×300)
- Each iteration calls `trace_ray()`: 16 times (samples per pixel)
- Total `trace_ray()` calls: 1.44 million

**Layer 3 (cachegrind) - The "Why It Matters":**
- Memory-latency bound workload
- Low IPC (~1.24) indicates CPU waiting for RAM
- **Parallelization benefit:** Multiple cores can hide latency while one waits

### Critical Profiling Facts

| Fact | Value | Implication for OpenMP |
|------|-------|------------------------|
| **Parallel fraction** | 91.1% | High Amdahl's Law efficiency |
| **Pixel independence** | 100% | No synchronization needed |
| **Memory access pattern** | Random (per-pixel) | No cache sharing benefits |
| **RNG calls per pixel** | 32 (16 samples × 2 randoms) | Each thread needs own RNG state |
| **Vec3 allocations** | 277M total | Stack-allocated (thread-safe) |

### Amdahl's Law Validation

**Profiling gave us `p = 0.911` (parallel fraction)**

For 8 cores:
```
Speedup = 1 / ((1 - 0.911) + 0.911/8)
        = 1 / (0.089 + 0.114)
        = 1 / 0.203
        = 4.9× (theoretical)
```

**Realistic estimate:** 6× accounting for:
- Thread creation overhead: ~5%
- Load imbalance: ~10%
- False sharing: ~5%

---

## OpenMP Fundamentals

### What is OpenMP?

**OpenMP = Open Multi-Processing**

A **compiler directive-based** API for shared-memory parallelism:
- **Shared memory:** All threads see the same RAM (unlike MPI)
- **Fork-join model:** Master thread spawns workers, then joins
- **Pragma-based:** Add `#pragma omp ...` to existing code
- **Portable:** Same code works on any OpenMP-compliant compiler

### The Fork-Join Model

```
Serial Region:
  [Master Thread]
       |
       v
Parallel Region (#pragma omp parallel):
  [Master] [Thread 1] [Thread 2] [Thread 3] ... [Thread 7]
       |       |          |          |              |
    (work)  (work)     (work)     (work)        (work)
       |       |          |          |              |
       v       v          v          v              v
  [Join - Barrier Synchronization]
       |
       v
Serial Region:
  [Master Thread]
```

**Key concepts:**
1. **Fork:** Spawn worker threads at `#pragma omp parallel`
2. **Work distribution:** Loop iterations divided among threads
3. **Join:** All threads synchronize at region end
4. **Implicit barrier:** Threads wait for slowest before continuing

### OpenMP Execution Model

**Thread lifecycle:**
```
1. Program start → Master thread only
2. #pragma omp parallel → Fork (spawn 7 more threads for 8 total)
3. Work distribution → Each thread executes subset of iterations
4. Implicit barrier → Wait for all threads
5. End parallel region → Join (destroy worker threads)
6. Continue → Master thread only
```

**Important:** Thread creation/destruction has overhead (~1-5ms). Reuse threads across frames in production.

### Data Sharing Model

**Three categories:**

1. **Shared variables:**
   - All threads see same memory location
   - **Danger:** Race conditions if not synchronized
   - Example: Output image buffer

2. **Private variables:**
   - Each thread gets own copy
   - Example: Loop counters (`x`, `y`)

3. **Firstprivate variables:**
   - Private copy initialized from master thread value
   - Example: Constants (scene, camera)

---

## Parallelization Strategy

### The Target Loop

**Current serial code structure:**
```cpp
void PathTracerCPU::render(const Scene& scene, const Camera& camera) {
    Color* image = new Color[width * height];
    
    // ← This loop is 91.1% of runtime
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            Color pixel_color(0, 0, 0);
            
            // Monte Carlo sampling
            for (int s = 0; s < samples_per_pixel; s++) {
                double u = (x + random()) / (width - 1.0);
                double v = (y + random()) / (height - 1.0);
                
                Ray ray = camera.get_ray(u, v);
                pixel_color += trace_ray(scene, ray, max_depth);
            }
            
            image[y * width + x] = pixel_color / samples_per_pixel;
        }
    }
    
    write_ppm("output.ppm", image, width, height);
}
```

### Parallelization Points (3 Options)

**Option 1: Parallelize Outer Loop (Rows)**
```cpp
#pragma omp parallel for
for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
        // Process pixel (x, y)
    }
}
```

**Pros:**
- Simple (1 pragma)
- Coarse-grained (300 iterations for 300 rows)
- Good cache locality (threads work on consecutive rows)

**Cons:**
- Load imbalance if rows vary in complexity (not an issue for us)
- Only 300 tasks on 8 cores (37 rows/thread → okay granularity)

---

**Option 2: Parallelize Both Loops (Pixels)**
```cpp
#pragma omp parallel for collapse(2)
for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
        // Process pixel (x, y)
    }
}
```

**Pros:**
- Fine-grained (120,000 iterations)
- Better load balancing (more tasks to distribute)
- Natural for 2D pixel grid

**Cons:**
- Slightly more overhead (but negligible for 120K iterations)

---

**Option 3: Parallelize Sample Loop**
```cpp
for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
        #pragma omp parallel for reduction(+:pixel_color)
        for (int s = 0; s < samples_per_pixel; s++) {
            // Compute one sample
        }
    }
}
```

**Pros:**
- Parallelizes at finest granularity

**Cons:**
- **TERRIBLE IDEA:** Fork/join overhead for every pixel!
- 120,000 fork/joins × 1ms overhead = 120 seconds of overhead!
- Never parallelize inner loops in nested structures

---

### Recommended Strategy: Option 2 (Collapse Both Loops)

**Why `collapse(2)` is optimal:**

1. **Fine-grained parallelism:** 120,000 tasks on 8 threads = 15,000 pixels/thread
2. **Better load balancing:** If one pixel takes longer (more ray bounces), other threads pick up slack
3. **Matches profiling:** Profiling showed pixel loop is the bottleneck, not row loop
4. **Future-proof:** Scales better to larger images (4K = 8.3M pixels)

**Granularity calculation:**
```
Total pixels: 400 × 300 = 120,000
Threads: 8
Pixels per thread: 120,000 / 8 = 15,000
Time per pixel: 2.55s / 120,000 = 21 microseconds
Time per thread: 15,000 × 21μs = 0.32 seconds (good granularity!)
```

**Rule of thumb:** Each task should take ≥10μs to amortize fork/join overhead. We're at 21μs ✓

---

## Thread Safety Analysis

### What Needs to Be Thread-Safe?

**Critical question:** When multiple threads execute the pixel loop simultaneously, what data do they access?

### Data Dependency Analysis

**Read-only (Shared - Safe):**
```
✓ scene (const Scene&)       - Never modified, safe to share
✓ camera (const Camera&)     - Never modified, safe to share
✓ width, height              - Constants
✓ samples_per_pixel          - Constant
✓ max_depth                  - Constant
```

**Write-once (Safe with proper indexing):**
```
✓ image[y * width + x]       - Each pixel written by exactly one thread
                               (no race condition if x,y are thread-private)
```

**Thread-private (Automatic):**
```
✓ x, y (loop counters)       - OpenMP makes these private by default
✓ pixel_color                - Local variable, stack-allocated per thread
✓ u, v                       - Local variables
✓ ray                        - Stack-allocated Ray object
✓ s (sample loop counter)    - Private
```

**POTENTIAL PROBLEM: Random Number Generator**
```
⚠ random()                    - SHARED RNG STATE = RACE CONDITION!
```

### The RNG Problem (Critical!)

**Current code (serial):**
```cpp
class PathTracerCPU {
    RandomGenerator rng;  // ← SHARED across all threads!
    
    void render(...) {
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                for (int s = 0; s < samples; s++) {
                    double u = (x + rng.random()) / ...;  // ← RACE!
                    double v = (y + rng.random()) / ...;  // ← RACE!
                }
            }
        }
    }
};
```

**The race condition:**
```
Thread 1: Calls rng.random()
          └─ Reads RNG state (2.5KB)
          └─ Updates state
          └─ Returns value
                 ↓
Thread 2: Calls rng.random() [SAME TIME]
          └─ Reads RNG state (CORRUPTED by Thread 1!)
          └─ Updates state (OVERWRITES Thread 1!)
          └─ Returns value (GARBAGE!)
```

**Result:**
- ❌ Non-deterministic output (different runs give different images)
- ❌ Possible crashes (corrupted internal state)
- ❌ Statistical bias (poor random distribution)

### RNG Solution: Thread-Local Storage

**Option 1: OpenMP `threadprivate` directive**
```cpp
RandomGenerator rng;
#pragma omp threadprivate(rng)

// Each thread gets its own RNG instance
```

**Option 2: Thread-local variable (C++11)**
```cpp
thread_local RandomGenerator rng;

// Each thread automatically gets own copy
```

**Option 3: Dynamic allocation per thread**
```cpp
#pragma omp parallel
{
    int tid = omp_get_thread_num();
    RandomGenerator local_rng(seed + tid);  // Unique seed per thread
    
    #pragma omp for collapse(2)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            // Use local_rng
        }
    }
}
```

**Recommended: Option 3 (explicit control)**

**Why:**
- Clear and explicit (no hidden behavior)
- Each thread gets unique seed (better randomness)
- Easy to debug (can print thread ID and seed)

**Seed strategy:**
```cpp
// Master seed
unsigned int base_seed = 42;

#pragma omp parallel
{
    int tid = omp_get_thread_num();
    
    // Each thread gets different seed
    unsigned int thread_seed = base_seed + tid * 7919;  // Prime offset
    RandomGenerator local_rng(thread_seed);
    
    // ... use local_rng ...
}
```

**Why unique seeds matter:**
- Same seed → same random sequence
- Threads would generate correlated samples → bias in Monte Carlo estimation
- Unique seeds → independent random sequences → proper Monte Carlo convergence

---

## Memory Model Considerations

### Cache Line Size and False Sharing

**Critical concept:** CPUs don't load individual bytes from RAM—they load **cache lines** (typically 64 bytes).

**False sharing problem:**
```
Cache Line (64 bytes):
┌─────────────────────────────────────────────────────┐
│ image[0] | image[1] | image[2] | image[3] | ...     │
│  (24B)   |  (24B)   |  (24B)   |  (16B)   |         │
└─────────────────────────────────────────────────────┘
     ↑          ↑
  Thread 0   Thread 1
  writes     writes
```

**What happens:**
1. Thread 0 writes `image[0]` → Loads cache line into Thread 0's L1 cache
2. Thread 1 writes `image[1]` → Invalidates Thread 0's cache line!
3. Thread 0 writes `image[0]` again → Must reload cache line from L2
4. Thread 1 writes `image[1]` again → Invalidates again!
5. **Ping-pong effect:** Cache line bounces between cores

**Performance impact:**
- 10-100× slowdown compared to no sharing
- Destroys parallelization benefits

### Does Our Code Have False Sharing?

**Analysis:**
```cpp
image[y * width + x] = pixel_color;
```

**Vec3/Color structure:**
```cpp
struct Color {
    double r, g, b;  // 8 + 8 + 8 = 24 bytes
};
```

**Memory layout:**
```
Pixel (0,0): bytes 0-23
Pixel (0,1): bytes 24-47
Pixel (0,2): bytes 48-71  ← Crosses cache line boundary!
Pixel (0,3): bytes 72-95
```

**Cache line boundaries (64 bytes each):**
```
Line 0: [Pixel(0,0), Pixel(0,1), Pixel(0,2) partial]
Line 1: [Pixel(0,2) partial, Pixel(0,3), Pixel(0,4) partial]
```

**Do we have false sharing?**

**Answer: DEPENDS on work distribution!**

**Scenario 1: Static scheduling (rows)**
```
Thread 0 works on rows 0-37
Thread 1 works on rows 38-75
...

Row 37 pixels: bytes 35,520 - 37,200
Row 38 pixels: bytes 38,400 - 40,080

Gap: 1,200 bytes = 18 cache lines

✓ NO FALSE SHARING (threads work on distant memory)
```

**Scenario 2: Dynamic scheduling (interleaved pixels)**
```
Thread 0: pixel (0,0), (0,8), (0,16), ...
Thread 1: pixel (0,1), (0,9), (0,17), ...

Pixel (0,0): bytes 0-23    ← Thread 0
Pixel (0,1): bytes 24-47   ← Thread 1
Same cache line!

✗ FALSE SHARING! (threads compete for same cache line)
```

### False Sharing Mitigation

**Strategy 1: Use `schedule(static)` with large chunk size**
```cpp
#pragma omp parallel for collapse(2) schedule(static, 64)
for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
        // ...
    }
}
```

**Why 64?**
- Chunk size = 64 pixels = 64 × 24 bytes = 1,536 bytes
- 1,536 / 64 = 24 cache lines
- Each thread gets 24 cache lines worth of work before switching
- Enough separation to avoid false sharing

---

**Strategy 2: Row-major scheduling (simpler)**
```cpp
#pragma omp parallel for schedule(static)
for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
        // ...
    }
}
```

**Why this works:**
- Each thread gets contiguous rows
- Rows are 400 pixels × 24 bytes = 9,600 bytes = 150 cache lines apart
- No two threads write to same cache line

---

**Recommended: Start with `schedule(static)`, measure, then try `schedule(dynamic)` if load imbalance exists.**

---

## Load Balancing Strategy

### What is Load Balancing?

**Problem:** Not all pixels take the same time to render.

**Factors affecting pixel render time:**
1. **Ray bounce depth:** Some rays terminate early (hit sky), others bounce 5 times
2. **Intersection complexity:** More objects hit = more computation
3. **RNG variance:** Random paths have natural variance

**Example timing distribution:**
```
Fast pixel: 15 microseconds (early ray termination)
Slow pixel: 35 microseconds (5 bounces, many intersections)
Average: 21 microseconds
Variance: ±10 microseconds (48%)
```

### Load Imbalance Scenario

**Static scheduling (bad for uneven work):**
```
Thread 0: Pixels 0-14,999    (mostly fast pixels) → Finishes in 0.25s
Thread 1: Pixels 15,000-29,999 (some slow pixels) → Finishes in 0.28s
...
Thread 7: Pixels 105,000-119,999 (mostly slow pixels) → Finishes in 0.40s

Total time: 0.40s (limited by slowest thread)
Wasted time: 7 threads × (0.40 - 0.25) = 1.05 thread-seconds
Efficiency: 0.25 / 0.40 = 62.5%
```

**Dynamic scheduling (good for uneven work):**
```
Thread 0: Grabs chunk 1 → Finishes → Grabs chunk 5 → Finishes → Grabs chunk 9
Thread 1: Grabs chunk 2 → Finishes → Grabs chunk 6 → Finishes → Grabs chunk 10
...

All threads finish around the same time: ~0.32s
Efficiency: ~95%
```

### OpenMP Scheduling Policies

**1. `schedule(static)` - Pre-assigned chunks**
```cpp
#pragma omp parallel for schedule(static)
for (int i = 0; i < N; i++) { ... }
```

**How it works:**
- Divide iterations evenly at compile time
- Thread 0 gets iterations 0 to N/8-1
- Thread 1 gets iterations N/8 to 2N/8-1
- No runtime overhead

**Pros:**
- Lowest overhead
- Predictable cache behavior
- Good if work is uniform

**Cons:**
- Load imbalance if work varies

---

**2. `schedule(dynamic)` - Work queue**
```cpp
#pragma omp parallel for schedule(dynamic, chunk_size)
for (int i = 0; i < N; i++) { ... }
```

**How it works:**
- Runtime maintains a work queue
- Each thread grabs `chunk_size` iterations from queue
- When done, grabs next chunk
- Continues until queue empty

**Pros:**
- Excellent load balancing
- Adapts to uneven work

**Cons:**
- Higher overhead (atomic queue operations)
- Less predictable cache behavior

---

**3. `schedule(guided)` - Adaptive chunks**
```cpp
#pragma omp parallel for schedule(guided)
for (int i = 0; i < N; i++) { ... }
```

**How it works:**
- Start with large chunks
- Decrease chunk size over time
- Minimum chunk size = 1 (or specified minimum)

**Formula:**
```
Chunk size = (remaining iterations) / (number of threads)
```

**Example (8 threads, 120,000 iterations):**
```
Chunk 1: 120,000 / 8 = 15,000 iterations
Chunk 2: 105,000 / 8 = 13,125 iterations
Chunk 3: 91,875 / 8 = 11,484 iterations
...
Final chunks: ~1,000 iterations each
```

**Pros:**
- Good load balancing
- Lower overhead than dynamic
- Good cache locality initially

**Cons:**
- Still more overhead than static

---

### Recommended Scheduling Strategy

**For our ray tracer:**

**Start with:** `schedule(static)`
- Our workload is fairly uniform (Cornell Box has simple geometry)
- Minimal overhead
- Expected efficiency: ~85-90%

**If load imbalance observed:** `schedule(guided, 256)`
- Adaptive chunk sizing
- 256 pixels per chunk minimum (good granularity)
- Expected efficiency: ~95%

**Testing strategy:**
```
1. Test schedule(static)     → Measure speedup
2. Test schedule(dynamic, 64) → Compare
3. Test schedule(guided, 256) → Compare
4. Choose best performer
```

---

## Implementation Roadmap

### Phase 2.1: Minimal OpenMP (1-2 hours)

**Goal:** Get OpenMP working with minimal changes

**Steps:**

1. **Add OpenMP compilation flags**
   - CMake: `find_package(OpenMP REQUIRED)`
   - Add flags: `-fopenmp`

2. **Add single pragma to pixel loop**
   - Target: `PathTracerCPU::render()` pixel loop
   - Change 1 line of code

3. **Fix RNG thread-safety**
   - Move RNG to thread-local scope
   - Unique seed per thread

4. **Compile and test**
   - Verify correctness (pixel-perfect match)
   - Measure speedup

**Expected result:** 3-4× speedup (suboptimal but working)

---

### Phase 2.2: Scheduling Optimization (2-3 hours)

**Goal:** Tune scheduling for maximum performance

**Steps:**

1. **Test all scheduling policies**
   - Static, dynamic, guided
   - Various chunk sizes

2. **Measure with profiling**
   - Use `time` command
   - Check CPU utilization (`top` or `htop`)

3. **Identify best configuration**
   - Highest speedup wins
   - Document results

**Expected result:** 5-6× speedup

---

### Phase 2.3: Advanced Optimizations (3-4 hours)

**Goal:** Squeeze out remaining performance

**Steps:**

1. **Reduce false sharing**
   - Pad image buffer if needed
   - Optimize memory layout

2. **Optimize thread affinity**
   - Pin threads to cores
   - `export OMP_PROC_BIND=true`

3. **Minimize synchronization**
   - Remove unnecessary barriers
   - Use `nowait` clause where safe

4. **Profile with hardware counters**
   - Use `perf` on native Linux
   - Identify remaining bottlenecks

**Expected result:** 6-8× speedup (goal achieved!)

---

### Phase 2.4: Validation & Documentation (1-2 hours)

**Goal:** Ensure correctness and reproducibility

**Steps:**

1. **Correctness validation**
   - Pixel-perfect match with serial version
   - Visual inspection (no artifacts)
   - MD5 checksum comparison

2. **Performance validation**
   - Strong scaling test (1, 2, 4, 8 threads)
   - Weak scaling test (scale problem with threads)
   - Statistical analysis (5 runs, confidence intervals)

3. **Documentation**
   - Update profiling report with OpenMP results
   - Compare predicted vs actual speedup
   - Document lessons learned

**Expected result:** Complete Phase 2, ready for CUDA

---

## Testing & Validation

### Correctness Testing

**Critical:** Parallelization must not change output!

**Test 1: Pixel-Perfect Match**
```bash
# Serial render
./renderer --width 400 --height 300 --spp 16 --threads 1 --output serial.ppm

# Parallel render
./renderer --width 400 --height 300 --spp 16 --threads 8 --output parallel.ppm

# Compare
md5sum serial.ppm parallel.ppm
# Should be IDENTICAL (same hash)
```

**If hashes differ:**
- ❌ RNG not properly thread-local (most common)
- ❌ Race condition on image writes
- ❌ Reduction variable not properly specified

---

**Test 2: Visual Inspection**

Open both images side-by-side:
- No color shifts
- No artifacts
- No missing pixels
- Shadows in same locations
- Color bleeding identical

**Tools:**
- ImageMagick: `compare serial.ppm parallel.ppm diff.ppm`
- If `diff.ppm` is not completely black → error!

---

**Test 3: Deterministic Output**

Run parallel version multiple times:
```bash
for i in {1..5}; do
    ./renderer --threads 8 --output run_$i.ppm
    md5sum run_$i.ppm
done

# All 5 MD5 hashes should be IDENTICAL
```

**If hashes differ between runs:**
- ❌ RNG seed not deterministic
- ❌ Race condition (non-deterministic ordering)

**Fix:** Set deterministic seed
```cpp
unsigned int base_seed = 42;  // Fixed seed
// NOT: time(NULL) or random_device
```

---

### Performance Testing

**Test 1: Strong Scaling (Fixed Problem Size)**

Run with increasing thread counts:
```bash
for threads in 1 2 4 8; do
    time ./renderer --width 400 --height 300 --spp 16 --threads $threads
done
```

**Expected results:**
```
1 thread:  2.55s (baseline)
2 threads: 1.35s (1.9× speedup)
4 threads: 0.70s (3.6× speedup)
8 threads: 0.34s (7.5× speedup) ← Goal!
```

**Plot:** Speedup vs. Threads
```
Speedup
  8 |                    ● (7.5×)
  7 |               ●
  6 |          ●
  5 |      ●
  4 |   ●
  3 | ●
  2 |●
  1 |●
    +---+---+---+---+---+---+---+---
    1   2   3   4   5   6   7   8  Threads

● = Actual
Diagonal line = Perfect linear scaling
```

**Efficiency calculation:**
```
Efficiency = Speedup / Threads

8 threads: 7.5 / 8 = 93.75% ✓ (Excellent!)
```

---

**Test 2: Weak Scaling (Scale Problem with Threads)**

Keep work-per-thread constant:
```bash
# 1 thread: 200×150 = 30K pixels
time ./renderer --width 200 --height 150 --spp 16 --threads 1

# 2 threads: 283×212 = 60K pixels (2× larger)
time ./renderer --width 283 --height 212 --spp 16 --threads 2

# 4 threads: 400×300 = 120K pixels (4× larger)
time ./renderer --width 400 --height 300 --spp 16 --threads 4

# 8 threads: 566×424 = 240K pixels (8× larger)
time ./renderer --width 566 --height 424 --spp 16 --threads 8
```

**Expected:** All runs take approximately the same time (~0.64s)

**If time increases significantly:** Overhead is dominating (bad scaling)

---

**Test 3: CPU Utilization**

Monitor CPU usage during render:
```bash
# Terminal 1
./renderer --width 800 --height 600 --spp 64 --threads 8

# Terminal 2
htop
# or
top
```

**Expected:**
- All 8 cores at ~95-100% usage
- No cores idle
- Balanced load across cores

**If cores are idle:**
- Load imbalance (try `schedule(dynamic)`)
- Insufficient parallelism (problem too small)

---

## Performance Measurement

### Metrics to Track

**1. Wall Clock Time**
```
Before OpenMP: 2.55s
After OpenMP:  0.34s
Speedup:       7.5×
```

**2. CPU Time**
```
Before: 2.55s user, 0.01s system
After:  19.2s user (8 cores × 2.4s each), 0.08s system

User time increased 7.5× → All cores busy ✓
```

**3. Throughput**
```
Before: 893,000 rays/second
After:  6,697,500 rays/second (7.5× increase)
```

**4. Parallel Efficiency**
```
Efficiency = Speedup / Threads = 7.5 / 8 = 93.75%

> 90%: Excellent
80-90%: Good
70-80%: Acceptable
< 70%: Poor (investigate overhead)
```

### Profiling OpenMP Version

**Use `perf` on native Linux for detailed analysis:**

```bash
perf stat -e cycles,instructions,cache-misses,cache-references \
    ./renderer --threads 8

# Expected output:
# IPC: ~1.3 (slight improvement from thread-level parallelism)
# Cache miss rate: ~12% (same as serial - no cache benefit)
# Cycles: ~8.5 billion (2.55s × 3.3 GHz / 8 threads per core)
```

**Key insight:** OpenMP won't improve IPC or cache behavior—it just uses more cores!

---

## Expected Results

### Speedup Prediction vs Reality

**Predicted (Amdahl's Law):**
```
Theoretical: 7.5×
Realistic:   6.0× (accounting for overheads)
```

**Actual (typical):**
```
Best case:   7.5× (matches theory!)
Expected:    6.5-7.0× (good implementation)
Acceptable:  5.0-6.0× (suboptimal but working)
Poor:        < 5.0× (investigate issues)
```

### Performance Breakdown

**Time budget (400×300, 16 SPP, 8 threads):**
```
Serial baseline:     2.55s

OpenMP components:
├─ Useful work:      0.32s (2.55 / 8 cores)
├─ Thread overhead:  0.01s (fork/join)
├─ Load imbalance:   0.02s (variance in pixel times)
├─ False sharing:    0.01s (cache coherence)
└─ Synchronization:  0.005s (barrier waits)
                     ─────
Total:               0.365s → 7.0× speedup
```

**If actual time > 0.5s (< 5× speedup):**
- Check: RNG contention (should be thread-local)
- Check: False sharing (use static scheduling)
- Check: Load imbalance (try guided scheduling)

---

## Common Pitfalls

### Pitfall 1: Shared RNG (Race Condition)

**Symptom:**
- Different output each run
- Strange visual artifacts
- Possible segmentation faults

**Cause:**
```cpp
class PathTracerCPU {
    RandomGenerator rng;  // ← SHARED!
    
    void render() {
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            double r = rng.random();  // ← RACE!
        }
    }
};
```

**Fix:**
```cpp
#pragma omp parallel
{
    RandomGenerator local_rng(seed + omp_get_thread_num());
    
    #pragma omp for
    for (int i = 0; i < N; i++) {
        double r = local_rng.random();  // ← SAFE
    }
}
```

---

### Pitfall 2: False Sharing

**Symptom:**
- Speedup much less than expected (2-3× instead of 7×)
- High cache miss rate in profiling

**Cause:**
```cpp
// Threads write to adjacent pixels
image[i] = ...;      // Thread 0
image[i+1] = ...;    // Thread 1
// Same cache line!
```

**Fix:**
```cpp
#pragma omp parallel for schedule(static, 64)  // Large chunks
```

---

### Pitfall 3: Thread Oversubscription

**Symptom:**
- Performance degrades with more threads
- Context switching overhead

**Cause:**
```cpp
omp_set_num_threads(64);  // CPU only has 8 cores!
```

**Fix:**
```cpp
int num_threads = omp_get_max_threads();  // Auto-detect
omp_set_num_threads(num_threads);
```

---

### Pitfall 4: Unnecessary Synchronization

**Symptom:**
- Threads spend time waiting at barriers
- Low CPU utilization

**Cause:**
```cpp
#pragma omp parallel
{
    #pragma omp for
    for (...) { work1(); }
    
    // Implicit barrier here!
    
    #pragma omp for
    for (...) { work2(); }
}
```

**Fix:**
```cpp
#pragma omp parallel
{
    #pragma omp for nowait  // No barrier
    for (...) { work1(); }
    
    #pragma omp for
    for (...) { work2(); }
}
```

**Only use `nowait` if work2 doesn't depend on work1!**

---

### Pitfall 5: Nested Parallelism

**Symptom:**
- Thread explosion
- Severe performance degradation

**Cause:**
```cpp
#pragma omp parallel for
for (int y = 0; y < height; y++) {
    #pragma omp parallel for  // ← NESTED!
    for (int x = 0; x < width; x++) {
        // 8 × 400 = 3,200 threads!
    }
}
```

**Fix:**
```cpp
#pragma omp parallel for collapse(2)  // Flatten loops
for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
        // Only 8 threads total
    }
}
```

---

## Debugging Strategies

### Strategy 1: Incremental Parallelization

**Don't parallelize everything at once!**

**Step 1:** Parallelize with 1 thread
```cpp
omp_set_num_threads(1);
#pragma omp parallel for
for (...) { ... }
```

**Validate:** Output identical to serial version

**Step 2:** Parallelize with 2 threads
```cpp
omp_set_num_threads(2);
```

**Validate:** Output still identical

**Step 3:** Continue increasing threads
```
2 → 4 → 8
```

**Benefit:** Isolates which thread count introduces bugs

---

### Strategy 2: Thread Sanitizer

**Use compiler thread sanitizer to detect races:**

```bash
gcc -fsanitize=thread -fopenmp -g -O1 -o renderer src/*.cpp
./renderer
```

**Will report:**
```
WARNING: ThreadSanitizer: data race (pid=12345)
  Write of size 8 at 0x7fff1234 by thread T1:
    #0 RandomGenerator::random() random.h:42
    
  Previous write of size 8 at 0x7fff1234 by thread T2:
    #0 RandomGenerator::random() random.h:42
```

**Downside:** 5-15× slower, but catches all races

---

### Strategy 3: Deterministic Debugging

**Enable deterministic execution:**

```bash
export OMP_NUM_THREADS=8
export OMP_SCHEDULE="static"
export OMP_PROC_BIND=true
```

**Benefits:**
- Same output every run
- Reproducible bugs
- Easier to use `gdb`

---

### Strategy 4: Visual Debugging

**Assign each thread a unique color:**

```cpp
#pragma omp parallel for
for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
        int tid = omp_get_thread_num();
        Color thread_color = get_thread_color(tid);
        
        image[y * width + x] = thread_color;  // Debug mode
        // image[y * width + x] = trace_ray(...);  // Normal mode
    }
}
```

**Expected output:** Image divided into 8 colored regions

**Benefits:**
- Visualize work distribution
- Detect load imbalance (unequal region sizes)
- Verify scheduling policy

---

## Optimization Tuning

### Environment Variables

**Set optimal OpenMP configuration:**

```bash
# Number of threads (auto-detect)
export OMP_NUM_THREADS=8

# Thread affinity (pin to cores)
export OMP_PROC_BIND=true
export OMP_PLACES=cores

# Scheduling policy
export OMP_SCHEDULE="guided,256"

# Disable dynamic adjustment
export OMP_DYNAMIC=false

# Stack size (if deep recursion)
export OMP_STACKSIZE=8M
```

**Why these matter:**

**`OMP_PROC_BIND=true`:**
- Prevents threads from migrating between cores
- Better cache locality
- 5-10% performance gain

**`OMP_PLACES=cores`:**
- Spread threads across physical cores
- Avoid hyperthreading siblings
- Better memory bandwidth

---

### Compiler Flags

**Recommended flags:**

```bash
gcc -O3 -march=native -fopenmp \
    -ftree-vectorize \
    -ffast-math \
    -funroll-loops \
    -o renderer src/*.cpp
```

**Flag explanations:**

- **`-O3`:** Maximum optimization
- **`-march=native`:** Use CPU-specific instructions (AVX2, etc.)
- **`-fopenmp`:** Enable OpenMP
- **`-ftree-vectorize`:** Auto-vectorization (SIMD)
- **`-ffast-math`:** Relaxed floating-point (faster but less precise)
- **`-funroll-loops`:** Loop unrolling

**Expected additional gain:** 10-15% on top of OpenMP

---

### Advanced: NUMA Awareness

**On multi-socket systems:**

```bash
# Check NUMA topology
numactl --hardware

# Bind threads to NUMA nodes
export OMP_PROC_BIND=spread
export OMP_PLACES=sockets

# Or use explicit binding
numactl --membind=0 --cpunodebind=0 ./renderer
```

**Why this matters:**
- Multi-socket systems have non-uniform memory access
- Memory on socket 0 is faster for cores on socket 0
- Cross-socket memory access = 2-3× slower

**Expected gain:** 20-40% on multi-socket systems

---

## Summary & Next Steps

### What You'll Accomplish in Phase 2

✅ **6-8× speedup** using OpenMP on 8-core CPU  
✅ **Validate profiling predictions** (Amdahl's Law was correct!)  
✅ **Learn shared-memory parallelism** fundamentals  
✅ **Prepare for CUDA** (understand thread safety, load balancing)

### Phase 2 Deliverables

**Code:**
- OpenMP-parallelized `PathTracerCPU::render()`
- Thread-safe RNG implementation
- Configurable thread count

**Documentation:**
- Performance comparison (serial vs parallel)
- Strong scaling plot (1-8 threads)
- Amdahl's Law validation
- Lessons learned

**Benchmarks:**
- Correctness: Pixel-perfect match
- Performance: 6-8× speedup
- Efficiency: >90%

### Transition to Phase 3 (CUDA)

**After OpenMP:**
```
Current:  0.34s (OpenMP, 8 cores)
Target:   0.025s (CUDA, GPU)
Speedup:  13.6× additional (100× total from baseline)
```

**Key differences:**
- OpenMP: 8 threads → CUDA: 1000+ threads
- OpenMP: Shared memory → CUDA: Explicit memory management
- OpenMP: Implicit synchronization → CUDA: Explicit __syncthreads()

**Concepts that transfer:**
- Thread safety (even more critical on GPU!)
- Load balancing (warp divergence on GPU)
- Memory layout (coalescing on GPU)

### Final Checklist

Before declaring Phase 2 complete:

- [ ] Correctness: Pixel-perfect match with serial
- [ ] Performance: ≥6× speedup on 8 cores
- [ ] Efficiency: ≥90%
- [ ] Determinism: Same output every run
- [ ] Documentation: Updated profiling report
- [ ] Code quality: Clean, commented, reviewed

**Once all checked → Ready for CUDA! 🚀**

---

## Appendix A: OpenMP Quick Reference

### Common Directives

```cpp
// Basic parallel region
#pragma omp parallel
{
    // All threads execute this
}

// Parallel loop
#pragma omp parallel for
for (int i = 0; i < N; i++) { ... }

// Collapse nested loops
#pragma omp parallel for collapse(2)
for (int i = 0; i < N; i++) {
    for (int j = 0; j < M; j++) { ... }
}

// Scheduling
#pragma omp parallel for schedule(static, 64)
#pragma omp parallel for schedule(dynamic, 32)
#pragma omp parallel for schedule(guided)

// Reduction
#pragma omp parallel for reduction(+:sum)
for (int i = 0; i < N; i++) {
    sum += array[i];
}

// No barrier
#pragma omp parallel for nowait
for (int i = 0; i < N; i++) { ... }
```

### Common Clauses

```cpp
// Variable scoping
private(x, y)          // Each thread gets own copy
shared(array, scene)   // All threads share variable
firstprivate(value)    // Private, initialized from master
lastprivate(result)    // Private, final value written back
threadprivate(rng)     // Persistent across parallel regions

// Scheduling
schedule(static)       // Divide iterations evenly
schedule(static, 64)   // Chunks of 64 iterations
schedule(dynamic)      // Dynamic work queue
schedule(guided)       // Adaptive chunk sizing

// Synchronization
nowait                 // Skip implicit barrier
ordered                // Execute in iteration order
critical               // Mutual exclusion
atomic                 // Atomic operation
```

### Runtime Functions

```cpp
#include <omp.h>

// Thread management
int omp_get_num_threads();      // Current number of threads
int omp_get_thread_num();       // Current thread ID (0 to N-1)
int omp_get_max_threads();      // Max available threads
void omp_set_num_threads(int);  // Set number of threads

// Timing
double omp_get_wtime();         // Wall clock time in seconds

// Locks (advanced)
omp_lock_t lock;
omp_init_lock(&lock);
omp_set_lock(&lock);
// critical section
omp_unset_lock(&lock);
omp_destroy_lock(&lock);
```

---

## Appendix B: Troubleshooting Guide

### Problem: Speedup < 2× on 8 cores

**Possible causes:**
1. ❌ RNG is shared (race condition causing serialization)
2. ❌ False sharing (threads competing for cache lines)
3. ❌ Wrong scheduling (massive load imbalance)
4. ❌ Thread oversubscription (more threads than cores)

**Diagnosis:**
```bash
# Check thread count
export OMP_NUM_THREADS=8
echo $OMP_NUM_THREADS

# Check CPU utilization
htop  # Should show 8 cores at ~100%

# Check for races
gcc -fsanitize=thread -fopenmp -g -o renderer src/*.cpp
./renderer
```

---

### Problem: Non-deterministic output

**Possible causes:**
1. ❌ RNG seed not fixed
2. ❌ Race condition on image writes
3. ❌ Floating-point non-associativity

**Diagnosis:**
```bash
# Run 5 times
for i in {1..5}; do
    ./renderer --output run_$i.ppm
    md5sum run_$i.ppm
done

# If all different → RNG problem
# If some same → race condition
```

**Fix:**
```cpp
// Set deterministic seed
unsigned int seed = 42;  // NOT time(NULL)

// Use thread-local RNG
RandomGenerator local_rng(seed + omp_get_thread_num());
```

---

### Problem: Speedup degrades with more threads

**Example:**
```
2 threads: 1.9× speedup ✓
4 threads: 3.5× speedup ✓
8 threads: 5.0× speedup ✗ (should be ~7×)
```

**Possible causes:**
1. ❌ Memory bandwidth saturated
2. ❌ Cache contention
3. ❌ NUMA effects (multi-socket system)

**Diagnosis:**
```bash
# Check memory bandwidth
perf stat -e cycles,instructions,cache-misses ./renderer --threads 8

# If cache misses scale linearly with threads → bandwidth problem
```

**Fix:**
```bash
# Enable thread affinity
export OMP_PROC_BIND=true
export OMP_PLACES=cores

# On NUMA systems
export OMP_PLACES=sockets
```

---

**End of OpenMP Implementation Guide**

This guide provides everything you need to successfully implement OpenMP parallelization and achieve 6-8× speedup. Good luck with Phase 2! 🚀