#!/bin/bash
# Layered Profiling Workflow for HPC Ray Tracer
# Run this script from the HPC directory

set -e
cd "$(dirname "$0")"

echo "============================================"
echo "  Layered Profiling Workflow"
echo "  HPC Ray Tracer - Performance Analysis"
echo "============================================"
echo

# Create profiling output directory
mkdir -p profiling_results

# ==========================================
# LAYER 1: gprof (Function-level profiling)
# ==========================================
echo "=== LAYER 1: gprof (Function-level timing) ==="
echo

# Rebuild with profiling enabled
echo "Building with profiling flags (-pg)..."
mkdir -p build_profiling
cd build_profiling
cmake .. -DENABLE_PROFILING=ON -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
cd ..

# Run the profiled executable
echo "Running profiled executable..."
./build_profiling/renderer --width 400 --height 300 --spp 16 --device cpu --output profiling_results/render_profiled.ppm --quiet

# Generate gprof report
echo "Generating gprof report..."
gprof ./build_profiling/renderer gmon.out > profiling_results/layer1_gprof.txt
gprof ./build_profiling/renderer gmon.out | head -40

echo
echo "Full report saved to: profiling_results/layer1_gprof.txt"
echo

# ==========================================
# LAYER 2: gcov/lcov (Line-level coverage)
# ==========================================
echo "=== LAYER 2: gcov/lcov (Code coverage) ==="
echo

# Rebuild with coverage enabled
echo "Building with coverage flags..."
mkdir -p build_coverage
cd build_coverage
cmake .. -DENABLE_COVERAGE=ON -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
cd ..

# Run the coverage executable
echo "Running coverage executable..."
./build_coverage/renderer --width 200 --height 150 --spp 8 --device cpu --output profiling_results/render_coverage.ppm --quiet

# Generate coverage report
echo "Generating coverage report..."
cd build_coverage
lcov --capture --directory . --output-file ../profiling_results/coverage.info 2>/dev/null || echo "lcov warning (non-fatal)"
genhtml ../profiling_results/coverage.info --output-directory ../profiling_results/coverage_html 2>/dev/null || echo "genhtml warning (non-fatal)"
cd ..

echo "Coverage HTML report: profiling_results/coverage_html/index.html"
echo

# ==========================================
# LAYER 3: LIKWID (Hardware counters)
# ==========================================
echo "=== LAYER 3: LIKWID (Hardware performance) ==="
echo

# Check if LIKWID is available
if command -v likwid-perfctr &> /dev/null; then
    echo "Running LIKWID analysis..."
    
    # Rebuild with optimizations for realistic measurements
    mkdir -p build_hw
    cd build_hw
    cmake .. -DCMAKE_BUILD_TYPE=Release
    make -j$(nproc)
    cd ..
    
    # Run LIKWID with different event groups
    echo "Measuring FLOPS..."
    likwid-perfctr -C 0 -g FLOPS_DP ./build_hw/renderer --width 200 --height 150 --spp 8 --device cpu --output /dev/null --quiet > profiling_results/layer3_flops.txt 2>&1 || echo "FLOPS measurement failed (may need sudo)"
    
    echo "Measuring Cache behavior..."
    likwid-perfctr -C 0 -g L2 ./build_hw/renderer --width 200 --height 150 --spp 8 --device cpu --output /dev/null --quiet > profiling_results/layer3_cache.txt 2>&1 || echo "Cache measurement failed (may need sudo)"
    
    echo "Measuring Memory bandwidth..."
    likwid-perfctr -C 0 -g MEM ./build_hw/renderer --width 200 --height 150 --spp 8 --device cpu --output /dev/null --quiet > profiling_results/layer3_memory.txt 2>&1 || echo "Memory measurement failed (may need sudo)"
    
    echo "LIKWID reports saved to: profiling_results/layer3_*.txt"
else
    echo "LIKWID not installed. Using perf as alternative..."
    
    if command -v perf &> /dev/null; then
        # Use perf stat as alternative
        mkdir -p build_hw
        cd build_hw
        cmake .. -DCMAKE_BUILD_TYPE=Release
        make -j$(nproc) 2>/dev/null
        cd ..
        
        perf stat -e cache-misses,cache-references,instructions,cycles ./build_hw/renderer --width 200 --height 150 --spp 8 --device cpu --output /dev/null --quiet 2> profiling_results/layer3_perf.txt || echo "perf failed (may need kernel.perf_event_paranoid=-1)"
        
        cat profiling_results/layer3_perf.txt
    else
        echo "Neither LIKWID nor perf available. Install with:"
        echo "  sudo apt install likwid"
        echo "  sudo apt install linux-tools-common linux-tools-generic"
    fi
fi

echo
echo "============================================"
echo "  Profiling Complete!"
echo "============================================"
echo "Results saved to: profiling_results/"
echo
ls -la profiling_results/
