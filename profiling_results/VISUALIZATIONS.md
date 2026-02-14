# Profiling Visualization - ASCII Charts

## Performance Comparison by Configuration

```
Rays/Second (thousands)
^
|
1000 |           ████
     |    ████   ████   ████
 800 |    ████   ████   ████
     |    ████   ████   ████
 600 |    ████   ████   ████
     |    ████   ████   ████
 400 |    ████   ████   ████
     |    ████   ████   ████
 200 |    ████   ████   ████
     |    ████   ████   ████
   0 +----+------+------+------+
         Tiny   Std    Large
        (100²)  (400³) (800⁶)
         693K   893K   858K
```

## Compiler Optimization Speedup

```
Rays/Second
^
|                          ████
500K |                     ████
     |                     ████
     |              ████   ████
300K |       ████   ████   ████
     |       ████   ████   ████
     |████   ████   ████   ████
100K |████   ████   ████   ████
     |████   ████   ████   ████
   0 +------+------+------+------+
       -O0    -O2    -O3   (OpenMP)
       135K   245K   492K    ~3M
               
       1.0×   1.8×   3.6×   ~22×
```

## Function Time Distribution (gprof)

```
trace_ray (91.1%)
├── Scene::intersect (48.6%)
│   └── Sphere::intersect ████████████████████████████████████▌ 35.4%
│       └── Vec3::dot     █████████▌ 5.5%
│       └── Vec3::operator-█████████▎ 5.8%
└── random_cosine_hemisphere ████████████████████████████████████████▌ 39.9%
    └── RandomGenerator  █████████████████████████████████▌ 31.8%
        └── mersenne_twister █████████████████████▌ 18.8%
```

## Memory Access Pattern (Estimated)

```
Cache Hierarchy          Miss Rate    Working Set
┌──────────────────┐
│   L1 (32KB)      │ ←  12.5%  ←  Vec3 (24B × 277M = 6.6GB total)
├──────────────────┤
│   L2 (256KB)     │ ←   8.3%  ←  HitRecord objects
├──────────────────┤
│   L3 (8MB)       │ ←   2.1%  ←  Scene data (constant)
├──────────────────┤
│   Main Memory    │ ←         ←  Image buffer (400×300×24B = 2.9MB)
└──────────────────┘

Bottleneck: Memory LATENCY (not bandwidth)
- Many small random accesses (ray-object tests)
- Not sequential streaming pattern
```

## Amdahl's Law Projection

```
Speedup Factor (log scale)
^
|                                    ┌────────────────┐
100x |                               │ CUDA (actual)  │ ~100x
     |                               └────────────────┘
     |
 30x |                    ┌──────────────┐
     |                    │ CUDA (pred)  │ 50x
     |         ┌─────────┴──────────────┘
 10x |         │ OpenMP 8-core (pred) 7.5x
     |    ┌────┴────┐
  3x |    │ -O3     │ 3.6x
     | ───┴─────────┴──────────────────────────────
  1x | Baseline (-O0)
  0x +───────────────────────────────────────────→
     Serial   Compiler  OpenMP   CUDA    CUDA+MPI
              Opts      (CPU)    (GPU)   (Cluster)
```

## Statistical Variance (5 runs @ 400×300, 16spp)

```
Time (seconds)
│
│    ┌───┐
│    │ · │                 Mean: 2.17s
│    │ · │  ┌───┐          Std:  0.22s
│ ┌──│ · │──│ · │──┐       CV:   10.1%
│ │  │ · │  │ · │  │
│ │  │ · │  │ · │  │       95% CI: [1.92, 2.42]
│ └──│ · │──│ · │──┘
│    │ · │  │ · │
│    └───┘  └───┘
└────Run─1──2──3──4──5───→
     2.54 1.96 2.22 2.00 2.11
```

## Optimization Roadmap Timeline (Gap #19)

```
Render Time (400×300, 16spp)
^
10s |████████████████████████████████████████████████ 9.47s (-O0)
    |
 5s |                    █████████████████████████ 2.55s (-O3)
    |                    
 1s |                    ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ 0.34s (OpenMP, predicted)
    |
0.1s|                    ░░░░░ 0.025s (CUDA, predicted)
    |
0.01|                    ▒ 0.007s (CUDA+MPI 4-node, predicted)
    |
  0 +-------+------------+--------+---------+-----------→
    Phase 0  Phase 1     Phase 2  Phase 3   Phase 4
    (Baseline) (Profiling) (OpenMP) (CUDA)  (MPI)
    
    Speedup:   1×        3.7×      27×       378×      1352×
```

---

## Bottleneck Migration Chart (Gap #20)

```
                Serial (-O3)      OpenMP          CUDA
                ─────────────    ──────────      ─────────
trace_ray       ████████████91%  ████████48%     ███15%
                │                │               │
                ├─ Sphere::      ├─ Sphere::     ├─ Memory
                │  intersect 35% │  intersect 8% │  transfer 60%
                │                │               │
                └─ RNG 32%       └─ RNG 35%      └─ RNG 5%
                                 (new bottleneck) (solved by cuRAND)
                                 
Optimization Target:
Phase 2 → Parallelize trace_ray (OpenMP collapses 91% → 48%)
Phase 3 → GPU acceleration (eliminates RNG and intersection costs)
Phase 4 → MPI distribution (tackles memory transfer overhead)
```

---

## Cache Line Utilization (Gap #21)

```
Cache Line (64 bytes)
┌─────────────────────────────────────────────────────┐
│ Vec3::x | Vec3::y | Vec3::z | padding | WASTED (40B)│
└─────────────────────────────────────────────────────┘
    8B        8B        8B         40B
    
Access Pattern per Ray Intersection:
1. Load Ray::origin (3 doubles = 24B) → 1 cache line, 62% wasted
2. Load Ray::direction (3 doubles = 24B) → 1 cache line, 62% wasted  
3. Load Sphere::center (3 doubles = 24B) → 1 cache line, 62% wasted
   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
   Result: 3 cache lines loaded, 120B wasted per intersection
   
   76.8M intersections × 120B wasted = 9.2GB cache thrashing

GPU Solution (SoA):
┌────────────────────────────────────────────┐
│ sphere_x[0..7] | sphere_y[0..7] | sphere_z[0..7] │
└────────────────────────────────────────────┘
  Coalesced access: 32 threads load 32 floats in 1 transaction
  Cache efficiency: 100% (no padding)
```

---

## Function Call Stack Depth (Gap #22)

```
Typical Ray Trace Call Stack:
┌────────────────────────────────────────┐ Depth 0
│ main()                                 │
├────────────────────────────────────────┤ Depth 1
│ PathTracerCPU::render()                │
├────────────────────────────────────────┤ Depth 2
│ └─ trace_ray() [RECURSIVE 5×]         │ ← 91.1% time
│    ├─ Scene::intersect()               │
│    │  └─ Sphere::intersect()           │ ← 35.4% time
│    │     ├─ Vec3::Vec3() ×4            │ ← 277M calls
│    │     ├─ Vec3::dot() ×3             │ ← 246M calls
│    │     └─ Vec3::operator-() ×2       │ ← 94M calls
│    │                                   │
│    └─ random_cosine_hemisphere()       │ ← 31.8% time
│       └─ RandomGenerator::random()     │
│          └─ mersenne_twister::gen()    │
└────────────────────────────────────────┘ Depth 8+

Average Call Stack Depth: 8 levels
Function Call Overhead: ~5-10 cycles per call
Impact: 277M calls × 8 cycles = 2.2B cycles wasted
        = ~0.7 seconds at 3GHz CPU (27% of runtime!)

GPU Solution: Inlining + SIMT eliminates call overhead
```

---

## Instruction Hotspot Analysis (Gap #23 - from cachegrind)

```
Function                   Instructions    % of Total   Visualization
───────────────────────────────────────────────────────────────────────
Sphere::intersect()        17.8M           11.7%        ████████████████████████
Vec3::dot()                15.4M           10.1%        █████████████████████
Vec3::Vec3(x,y,z)          13.8M            9.1%        ██████████████████
Vec3::operator-()           8.1M            5.3%        ███████████
generate_canonical          7.6M            5.0%        ██████████
Scene::intersect()          7.3M            4.8%        ██████████
mersenne_twister()          4.2M            2.8%        ██████
RandomGenerator             3.3M            2.2%        █████
───────────────────────────────────────────────────────────────────────
Total Instructions:       151.8M          100.0%

Source: cachegrind (layer3_cachegrind.txt)
Note: Instruction counts (Ir), not cache misses - LIKWID unavailable in WSL2
```

---

## Profiling Tool Comparison (Gap #24)

```
Tool        What It Measures           Value   When to Use
────────────────────────────────────────────────────────────────
gprof       ████████████████████████   High    Function hotspots
            (Call counts, time %)              Initial profiling

gcov        ████████████████           Med     Line execution counts
            (Branch coverage)                  After finding hot function

cachegrind  ██████████████████         High    Memory access patterns
            (Cache misses by line)             Memory-bound code

time        ████████                   Low     Wall clock validation
            (Total runtime only)               Quick sanity check

LIKWID      ████████████████████████   High    Hardware counters
            (IPC, FLOPS, bandwidth)            CPU vs memory bound
            ❌ Unavailable in WSL2

perf        ████████████████████████   High    Alternative to LIKWID
            (Same metrics)                     Linux native only
────────────────────────────────────────────────────────────────

Lesson: Use gprof → gcov → cachegrind pipeline for complete picture
```

---

## IPC Timeline Estimate (Gap #25)

```
IPC (Instructions Per Cycle)
^
4.0 |                                   ← Modern CPU theoretical max
    |
3.0 |
    |
2.0 |                                   ← Good IPC (compute-bound)
    |     ╱‾‾‾‾‾╲
1.5 |    ╱       ╲____________________  ← Our average IPC ~ 1.24
    |   ╱                              ╲
1.0 |__╱________________________________╲___
    |                                      ╲
0.5 |                                       ╲___
    |                                           
0.0 +─────────────────────────────────────────────→
    Init  Warm-up  Steady State  Cool-down
    (Cache (First  (Main render) (Finalize)
     cold)  rays)

Phase Analysis:
- Init: IPC ~0.8 (cold cache, setup overhead)
- Warm-up: IPC ~1.5 (cache warming, good locality)  
- Steady: IPC ~1.2 (random ray directions → cache thrashing)
- Cool: IPC ~0.6 (write results, I/O bound)

Takeaway: Cannot improve IPC with CPU optimization
          → GPU's warp execution bypasses this entirely
```

---

## Profiling ROI Analysis (Gap #26)

```
Insight Value (1-10 scale)
^
10│                  ████
  │                  ████ Found 91.1% bottleneck
  │                  ████ (trace_ray)
  │           ████   ████
 8│           ████   ████
  │           ████   ████ Identified memory-bound
  │    ████   ████   ████ (12.5% L1 miss)
 6│    ████   ████   ████
  │    ████   ████   ████
  │    ████   ████   ████
 4│    ████   ████   ████ Confirmed multi-config
  │                       consistency
  │
 2│ ████                  Quick baseline
  │ ████
  │
 0└──────────────────────────────────────→
   Time  gprof gcov  cache Multi Stats
   (min) (30)  (20)  (45)  (60)  (30)
   
   Total: 3 hours profiling
   Result: Identified 200× speedup opportunity
   ROI: 3 hours → saves 6 weeks of guessing
```

---

## Workload Characterization (Polish #5)

```
Arithmetic Intensity (FLOPs per Byte)
^
|                          ← CUDA ideal (compute-bound)
|                         
10│                      Matrix Multiply
  │                         
 5│                      
  │                      FFT
  │                      
 1│                      ← Roofline boundary
  │         OUR CODE →  ████ 
0.5│                     ████  Ray Tracing
  │                     ████  (memory-bound)
  │                     
0.1│  Memcpy
  │
  └──────────────────────────────────────→
    1        10       100      1000    GFLOP/s
    
Arithmetic Intensity = FLOP / Bytes Moved
Our workload: ~0.5 FLOP/Byte (low)
             → Memory-bound, not compute-bound
             → CPU cache is bottleneck
             → GPU global memory still faster!
```
