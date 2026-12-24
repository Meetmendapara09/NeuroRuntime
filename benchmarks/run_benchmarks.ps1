param(
    [int]$Runs = 7,
    [switch]$Build,
    [string]$Filter = ""
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

function Add-ToolDir([string]$dir) {
    if ((Test-Path -LiteralPath $dir) -and ($env:PATH -notlike "*$dir*")) {
        $env:PATH = "$dir;$env:PATH"
    }
}

Add-ToolDir (Join-Path $env:USERPROFILE '.cargo\bin')
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
    Add-ToolDir 'D:\Strawberry\c\bin'
}

$bloodExe = 'build/neuroruntime_release.exe'
$cppExe = 'build/bench_cpp.exe'
$rustExe = 'bench/rust/target/release/neuroruntime-bench.exe'

if ($Build) {
    $tmp = Join-Path $root '.tmp'
    if (-not (Test-Path -LiteralPath $tmp)) { New-Item -ItemType Directory -Path $tmp | Out-Null }
    $env:TEMP = $tmp
    $env:TMP = $tmp

    blood build --release -o $bloodExe
    if ($LASTEXITCODE -ne 0) { throw 'Blood build failed' }

    g++ -std=c++17 -O2 -Wall -Wextra bench/cpp/bench.cpp -o $cppExe
    if ($LASTEXITCODE -ne 0) { throw 'C++ build failed' }

    cargo build --release --manifest-path bench/rust/Cargo.toml
    if ($LASTEXITCODE -ne 0) { throw 'Rust build failed' }
}

foreach ($exe in @($bloodExe, $cppExe, $rustExe)) {
    if (-not (Test-Path -LiteralPath $exe)) {
        throw "Missing $exe; run with -Build first"
    }
}

$harnesses = @(
    @{ Name = 'Blood'; Exe = $bloodExe; Args = $(if ($Filter) { @('bench', $Filter) } else { @('bench') }) },
    @{ Name = 'C++';   Exe = $cppExe;   Args = $(if ($Filter) { @($Filter) } else { @() }) },
    @{ Name = 'Rust';  Exe = $rustExe;  Args = $(if ($Filter) { @($Filter) } else { @() }) }
)

$pattern = '^(?<name>\w+): reps=(?<reps>\d+) total_ns=(?<ns>\d+) ns_per_rep=(?<per>\d+) checksum=(?<checksum>\d+)$'

function Invoke-Harness($h) {
    $lines = & $h.Exe @($h.Args) 2>&1
    if ($LASTEXITCODE -ne 0) { throw "$($h.Name) exited with $LASTEXITCODE" }
    $rows = @()
    foreach ($line in $lines) {
        $match = [regex]::Match([string]$line, $pattern)
        if ($match.Success) {
            $rows += [pscustomobject]@{
                Harness = $h.Name
                Workload = $match.Groups['name'].Value
                Reps = [int64]$match.Groups['reps'].Value
                TotalNs = [int64]$match.Groups['ns'].Value
                PerRep = [int64]$match.Groups['per'].Value
                Checksum = [int64]$match.Groups['checksum'].Value
            }
        }
    }
    if ($rows.Count -eq 0) { throw "$($h.Name) produced no benchmark lines" }
    return $rows
}

Write-Host "Warming up..."
foreach ($h in $harnesses) { Invoke-Harness $h | Out-Null }

Write-Host "Measuring $Runs run(s)..."
$samples = @()
for ($run = 1; $run -le $Runs; $run++) {
    foreach ($h in $harnesses) {
        $rows = Invoke-Harness $h
        foreach ($row in $rows) {
            $samples += [pscustomobject]@{
                Run = $run
                Harness = $row.Harness
                Workload = $row.Workload
                Reps = $row.Reps
                TotalNs = $row.TotalNs
                PerRep = $row.PerRep
                Checksum = $row.Checksum
            }
        }
    }
}

$workloads = @('gemm', 'axpy', 'bfs', 'spmv', 'pagerank', 'memory', 'scheduler', 'trace')
$harnessNames = @('Blood', 'C++', 'Rust')

function Get-Median([double[]]$values) {
    $sorted = @($values | Sort-Object)
    $mid = [int][math]::Floor($sorted.Count / 2)
    if (($sorted.Count % 2) -eq 1) { return [double]$sorted[$mid] }
    return ([double]$sorted[$mid - 1] + [double]$sorted[$mid]) / 2.0
}

$checksumFailures = @()
foreach ($workload in $workloads) {
    $entries = @($samples | Where-Object { $_.Workload -eq $workload })
    if ($entries.Count -eq 0) { continue }
    $distinct = @($entries | Select-Object -ExpandProperty Checksum -Unique)
    if ($distinct.Count -ne 1) {
        $checksumFailures += "${workload}: $($distinct -join ', ')"
    }
}
if ($checksumFailures.Count -gt 0) {
    throw "Checksum mismatch: $($checksumFailures -join '; ')"
}

Write-Host ""
Write-Host "Median microseconds per operation (lower is better); reps in parentheses"
Write-Host ""
Write-Host "| Workload (reps) | Blood | C++ | Rust | Checksum |"
Write-Host "|---|---:|---:|---:|---:|"
foreach ($workload in $workloads) {
    $entries = @($samples | Where-Object { $_.Workload -eq $workload })
    if ($entries.Count -eq 0) { continue }
    $reps = $entries[0].Reps
    $checksum = $entries[0].Checksum
    $cells = @()
    foreach ($name in $harnessNames) {
        $vals = @($entries | Where-Object { $_.Harness -eq $name } | ForEach-Object { [double]$_.TotalNs / [double]$_.Reps })
        if ($vals.Count -eq 0) {
            $cells += "-"
        } else {
            $cells += ('{0:N2}' -f ((Get-Median $vals) / 1000.0))
        }
    }
    Write-Host "| $workload ($reps) | $($cells[0]) | $($cells[1]) | $($cells[2]) | $checksum |"
}
