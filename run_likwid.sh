#!/bin/bash
# ============================================
# LIKWID Profiling Script for Native Linux
# Run this on your friend's Linux laptop
# ============================================

echo "============================================"
echo "  LIKWID Hardware Performance Profiling"
echo "============================================"

# Step 1: Install LIKWID if not present
echo "[1/6] Checking LIKWID installation..."
if ! command -v likwid-perfctr &> /dev/null; then
    echo "LIKWID not found. Installing..."
    sudo apt-get update
    sudo apt-get install -y likwid
fi

# Step 2: Load MSR module and set permissions
echo "[2/6] Setting up MSR access..."
sudo modprobe msr
sudo chmod 666 /dev/cpu/*/msr 2>/dev/null || echo "Note: MSR permissions may need sudo"

# Step 3: Build the project
echo "[3/6] Building the renderer..."
cd "$(dirname "$0")"
mkdir -p build_release
cd build_release
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-O3 -march=native"
make -j$(nproc)
cd ..

# Step 4: Run LIKWID with different performance groups
echo "[4/6] Running LIKWID profiling..."

echo ""
echo "========== FLOPS_DP (Floating Point Operations) =========="
sudo likwid-perfctr -C 0 -g FLOPS_DP ./build_release/renderer --width 400 --height 300 --spp 16 --device cpu --output /dev/null 2>&1 | tee likwid_flops.txt

echo ""
echo "========== L2CACHE (Cache Performance) =========="
sudo likwid-perfctr -C 0 -g L2CACHE ./build_release/renderer --width 400 --height 300 --spp 16 --device cpu --output /dev/null 2>&1 | tee likwid_cache.txt

echo ""
echo "========== BRANCH (Branch Prediction) =========="
sudo likwid-perfctr -C 0 -g BRANCH ./build_release/renderer --width 400 --height 300 --spp 16 --device cpu --output /dev/null 2>&1 | tee likwid_branch.txt

echo ""
echo "========== MEM (Memory Bandwidth) =========="
sudo likwid-perfctr -C 0 -g MEM ./build_release/renderer --width 400 --height 300 --spp 16 --device cpu --output /dev/null 2>&1 | tee likwid_mem.txt

echo ""
echo "[5/6] Results saved to:"
echo "  - likwid_flops.txt"
echo "  - likwid_cache.txt"
echo "  - likwid_branch.txt"
echo "  - likwid_mem.txt"

echo ""
echo "[6/6] Quick Summary:"
echo "============================================"
grep -E "MFLOP|IPC|CPI|Runtime|L2 miss|Branch" likwid_flops.txt likwid_cache.txt likwid_branch.txt 2>/dev/null | head -20

echo ""
echo "============================================"
echo "  LIKWID Profiling Complete!"
echo "============================================"
