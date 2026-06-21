$ErrorActionPreference = "Stop"

if (!(Test-Path ".\gemm_openmp_simd.exe")) {
    g++ -O3 -march=native -mavx2 -mfma -fopenmp ".\gemm_openmp_simd.cpp" -o ".\gemm_openmp_simd.exe"
}

$rows = New-Object System.Collections.Generic.List[string]
$headerAdded = $false

function Add-Run {
    param(
        [int]$N,
        [int]$Threads,
        [string]$Mode,
        [string]$Schedule = "static",
        [int]$Chunk = 1,
        [int]$Aligned = 1,
        [int]$Repeat = 3,
        [int]$Check = 1
    )
    $output = & ".\gemm_openmp_simd.exe" --n $N --threads $Threads --repeat $Repeat --mode $Mode --schedule $Schedule --chunk $Chunk --aligned $Aligned --check $Check
    foreach ($line in $output) {
        if ($line.StartsWith("algorithm,")) {
            if (-not $script:headerAdded) {
                $script:rows.Add($line)
                $script:headerAdded = $true
            }
        } elseif ($line.Trim().Length -gt 0) {
            $script:rows.Add($line)
        }
    }
}

# Main algorithm comparison under one representative size.
Add-Run -N 512 -Threads 8 -Mode all -Schedule static -Chunk 1 -Aligned 1 -Repeat 3

# Problem-size scaling for the combined OpenMP+AVX2 kernel.
foreach ($n in 256, 512, 768, 1024) {
    Add-Run -N $n -Threads 8 -Mode omp_simd -Schedule static -Chunk 1 -Aligned 1 -Repeat 3 -Check 0
}

# Thread scaling.
foreach ($t in 1, 2, 4, 8, 16) {
    Add-Run -N 768 -Threads $t -Mode omp_simd -Schedule static -Chunk 1 -Aligned 1 -Repeat 3 -Check 0
}

# SIMD alignment comparison.
Add-Run -N 768 -Threads 8 -Mode omp_simd -Schedule static -Chunk 1 -Aligned 1 -Repeat 3 -Check 0
Add-Run -N 768 -Threads 8 -Mode omp_simd -Schedule static -Chunk 1 -Aligned 0 -Repeat 3 -Check 0

# Scheduling overhead comparison for balanced row-wise partitioning.
Add-Run -N 768 -Threads 8 -Mode omp_simd -Schedule static -Chunk 1 -Aligned 1 -Repeat 3 -Check 0
Add-Run -N 768 -Threads 8 -Mode omp_simd -Schedule dynamic -Chunk 1 -Aligned 1 -Repeat 3 -Check 0
Add-Run -N 768 -Threads 8 -Mode omp_simd -Schedule dynamic -Chunk 8 -Aligned 1 -Repeat 3 -Check 0

$rows | Set-Content -Encoding UTF8 ".\results.csv"
Write-Host "Wrote results.csv with $($rows.Count - 1) data rows."
