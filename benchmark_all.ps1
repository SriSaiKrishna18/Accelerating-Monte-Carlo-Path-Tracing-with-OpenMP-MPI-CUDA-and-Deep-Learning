# benchmark_all.ps1 - OpenMP Phase 2 Reproducibility Script
# Run: .\benchmark_all.ps1
# Expected runtime: ~10-15 minutes on i5-1035G7
#
# NOTE: Uses Get-Date instead of Measure-Command to avoid PowerShell
# pipe deadlock with renderer's stderr progress bar.

param(
    [string]$Renderer = ".\build_omp\renderer.exe",
    [int]$Width = 400,
    [int]$Height = 300,
    [int]$SPP = 16,
    [int]$Seed = 42
)

Write-Host "============================================"
Write-Host "   OpenMP Benchmark Suite - Reproducibility"
Write-Host "   Phase 2: CPU Multi-threading Analysis"
Write-Host "============================================`n"
Write-Host "Renderer: $Renderer"
Write-Host "Resolution: ${Width}x${Height}, SPP: $SPP, Seed: $Seed`n"

# Helper: time a render (avoids Measure-Command deadlock)
function Time-Render {
    param([string]$Args)
    $argArray = $Args -split '\s+'
    $before = Get-Date
    & $Renderer $argArray
    $elapsed = ((Get-Date) - $before).TotalSeconds
    return $elapsed
}

$common = "--width $Width --height $Height --spp $SPP --seed $Seed --output bench.ppm"

# [1/5] Serial Baseline (3 runs)
Write-Host "[1/5] Serial Baseline (3 runs)..."
$serial_times = @()
for ($i=1; $i -le 3; $i++) {
    $t = Time-Render "--device cpu $common"
    $serial_times += $t
    Write-Host "  Run $i`: $($t.ToString('F3'))s"
}
$serial_mean = ($serial_times | Measure-Object -Average).Average
Write-Host "  Mean: $($serial_mean.ToString('F3'))s`n"

# [2/5] Strong Scaling (1-8 threads, XorShift64)
Write-Host "[2/5] Strong Scaling (XorShift64)..."
foreach ($n in @(1,2,4,8)) {
    $t = Time-Render "--device omp --threads $n --schedule guided --fast-rng $common"
    $speedup = ($serial_mean / $t)
    Write-Host "  $n thread(s): $($t.ToString('F3'))s  speedup: $($speedup.ToString('F2'))x"
}
Write-Host ""

# [3/5] Strong Scaling (1-8 threads, MT19937)
Write-Host "[3/5] Strong Scaling (MT19937)..."
foreach ($n in @(1,2,4,8)) {
    $t = Time-Render "--device omp --threads $n --schedule guided $common"
    $speedup = ($serial_mean / $t)
    Write-Host "  $n thread(s): $($t.ToString('F3'))s  speedup: $($speedup.ToString('F2'))x"
}
Write-Host ""

# [4/5] Determinism Validation (5 runs, check MD5)
Write-Host "[4/5] Determinism Validation (5 runs)..."
$hashes = @()
for ($i=1; $i -le 5; $i++) {
    & $Renderer --device omp --width $Width --height $Height --spp $SPP --seed $Seed --output "det_$i.ppm" --threads 8 --schedule guided --fast-rng
    $h = (Get-FileHash "det_$i.ppm" -Algorithm MD5).Hash
    $hashes += $h
    Write-Host "  Run $i`: $h"
}
$unique = ($hashes | Select-Object -Unique).Count
if ($unique -eq 1) { Write-Host "  PASS: All 5 runs identical`n" } else { Write-Host "  FAIL: Non-deterministic output!`n" }

# [5/5] Affinity Test
Write-Host "[5/5] Affinity Test (8 threads)..."
$t_default = Time-Render "--device omp --threads 8 --schedule guided --fast-rng $common"
Write-Host "  No affinity: $($t_default.ToString('F3'))s"

$env:OMP_PROC_BIND = "close"; $env:OMP_PLACES = "cores"
$t_close = Time-Render "--device omp --threads 8 --schedule guided --fast-rng $common"
Write-Host "  close/cores: $($t_close.ToString('F3'))s"

Remove-Item Env:\OMP_PROC_BIND -ErrorAction SilentlyContinue
Remove-Item Env:\OMP_PLACES -ErrorAction SilentlyContinue

# Cleanup temp files
Remove-Item det_*.ppm, bench.ppm -ErrorAction SilentlyContinue

Write-Host "`n============================================"
Write-Host "   Benchmark Complete"
Write-Host "   Serial baseline: $($serial_mean.ToString('F3'))s"
Write-Host "============================================"
