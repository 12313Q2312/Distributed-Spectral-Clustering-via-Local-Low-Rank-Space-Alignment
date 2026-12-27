<#
.SYNOPSIS
    Fail-fast, global-Python-safe Windows setup and reproduction script for LLFA V7.

.DESCRIPTION
    1. Strictly halts on the very first error ($ErrorActionPreference = "Stop").
    2. Auto-detects Python 3.12 (including Astral/uv registrations in `py --list-paths`) or a compatible
       Python >=3.10,<3.15 interpreter, without relying on `py -3.12` existing.
    3. Creates an isolated `.venv` and cryptographically/programmatically verifies `sys.prefix != sys.base_prefix`
       BEFORE invoking `pip`, making silent modification of any global/system Python impossible.
    4. Invokes `.venv\Scripts\python.exe` by explicit path (never bare `python` or fragile shell activation).

.PARAMETER Stage
    - setup-only : Create `.venv`, install `requirements-v7.txt`, and run `pip check`.
    - check      : Setup + unit/guard tests (`python` & `python -O`) + `check-v7 --offline` + `smoke-v7 --offline`.
    - paper      : `check` + full offline `paper-v7 --offline` + `figures-v7`.
    - large      : Setup + `large-v7` (uses `-DataDir`; pass `-Offline` if cache is already populated).
    - all        : `paper` + `large-v7`.
#>
[CmdletBinding()]
param(
    [ValidateSet("setup-only", "check", "paper", "large", "all")]
    [string]$Stage = "check",
    [string]$PythonExe = "",
    [string]$VenvDir = ".venv",
    [string]$DataDir = "..\llfa-data",
    [string]$OutputRoot = "",
    [string]$IndexUrl = "",
    [switch]$Offline
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Test-CandidatePython {
    param([string]$Exe, [string[]]$PrefixArgs = @())
    try {
        $probe = & $Exe @PrefixArgs -c "import sys; v=sys.version_info; print(f'{v.major}.{v.minor}.{v.micro}|{sys.executable}')" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $probe) { return $null }
        $parts = ($probe | Select-Object -Last 1).Trim().Split("|", 2)
        if ($parts.Count -ne 2) { return $null }
        $verParts = $parts[0].Split(".")
        $maj = [int]$verParts[0]
        $min = [int]$verParts[1]
        if ($maj -eq 3 -and $min -ge 10 -and $min -lt 15) {
            return [PSCustomObject]@{
                Version    = $parts[0]
                Minor      = $min
                Executable = $parts[1]
            }
        }
    } catch {
        return $null
    }
    return $null
}

function Resolve-BasePython {
    param([string]$Requested)
    if ($Requested -ne "") {
        $cand = Test-CandidatePython -Exe $Requested
        if (-not $cand) {
            throw "Requested -PythonExe '$Requested' is unavailable or outside supported range >=3.10,<3.15."
        }
        return $cand
    }

    # 1. Standard py -3.12
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        $c312 = Test-CandidatePython -Exe "py.exe" -PrefixArgs @("-3.12")
        if ($c312) { return $c312 }

        # 2. Scan `py --list-paths` (catches uv/Astral tags like `-V:Astral/CPython3.12.15`)
        try {
            $listLines = & py.exe --list-paths 2>$null
            foreach ($line in $listLines) {
                if ($line -match "3\.12" -and $line -match "([A-Za-z]:\\.+python\.exe)") {
                    $cTag = Test-CandidatePython -Exe $Matches[1].Trim()
                    if ($cTag) { return $cTag }
                }
            }
        } catch {}
    }

    # 3. Check `uv python find 3.12` if uv is installed
    if (Get-Command uv.exe -ErrorAction SilentlyContinue) {
        try {
            $uvPy = (& uv.exe python find 3.12 2>$null | Select-Object -Last 1)
            if ($LASTEXITCODE -eq 0 -and $uvPy) {
                $cUv = Test-CandidatePython -Exe $uvPy.Trim()
                if ($cUv) { return $cUv }
            }
        } catch {}
    }

    # 4. Fallback to other supported 3.10..3.14 interpreters via `py` or PATH
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        foreach ($tag in @("-3.13", "-3.11", "-3.14", "-3.10")) {
            $cAlt = Test-CandidatePython -Exe "py.exe" -PrefixArgs @($tag)
            if ($cAlt) { return $cAlt }
        }
    }
    foreach ($cmdName in @("python3.12", "python3", "python")) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd -and ($cmd.Source -notlike "*\WindowsApps\*")) {
            $cPath = Test-CandidatePython -Exe $cmd.Source
            if ($cPath) { return $cPath }
        }
    }

    throw "No compatible Python (>=3.10,<3.15) found. Install Python 3.12 (https://www.python.org/downloads/) or pass -PythonExe C:\path\to\python.exe."
}

$BasePy = Resolve-BasePython -Requested $PythonExe
Write-Host "[1/4] Selected base Python $($BasePy.Version) at: $($BasePy.Executable)" -ForegroundColor Cyan

$VenvPath = if ([System.IO.Path]::IsPathRooted($VenvDir)) { $VenvDir } else { Join-Path $RepoRoot $VenvDir }
$VenvPy = Join-Path $VenvPath "Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "[2/4] Creating isolated virtual environment at: $VenvPath" -ForegroundColor Cyan
    & $BasePy.Executable -m venv $VenvPath
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) {
        throw "Failed to create virtual environment at '$VenvPath'. Aborting immediately; global Python was NOT modified."
    }
} else {
    Write-Host "[2/4] Reusing existing isolated virtual environment at: $VenvPath" -ForegroundColor Cyan
}

# Hard isolation guard: refuse to run pip unless $VenvPy is strictly inside an isolated venv
& $VenvPy -c "import os, pathlib, sys; ok = (sys.prefix != sys.base_prefix) and (pathlib.Path(sys.executable).resolve() == pathlib.Path(r'$VenvPy').resolve()); sys.exit(0 if ok else 99)"
if ($LASTEXITCODE -ne 0) {
    throw "CRITICAL SAFETY ABORT: '$VenvPy' is not an isolated virtual environment (sys.prefix == sys.base_prefix). Refusing to run pip."
}

Write-Host "[3/4] Installing locked V7 dependencies into isolated .venv and running pip check..." -ForegroundColor Cyan
$pipArgs = @("-m", "pip", "install", "--timeout", "60", "--retries", "5", "-r", (Join-Path $RepoRoot "requirements-v7.txt"))
if ($IndexUrl -ne "") {
    $pipArgs += @("--index-url", $IndexUrl)
}
& $VenvPy @pipArgs
if ($LASTEXITCODE -ne 0) { throw "pip install -r requirements-v7.txt inside .venv failed with exit code $LASTEXITCODE." }

& $VenvPy -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check inside .venv detected dependency conflicts (exit code $LASTEXITCODE)." }

if ($Stage -eq "setup-only") {
    Write-Host "[DONE] Isolated environment is ready. Run commands with: `"$VenvPy`" reproduce.py --mode check-v7 --offline" -ForegroundColor Green
    exit 0
}

$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:BLIS_NUM_THREADS = "1"

if ($OutputRoot -eq "") {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $OutputRoot = Join-Path (Split-Path $RepoRoot -Parent) "llfa-repro-$stamp"
}
$ResolvedDataDir = if ([System.IO.Path]::IsPathRooted($DataDir)) { $DataDir } else { [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $DataDir)) }

Write-Host "[4/4] Running reproduction stage '$Stage' (outputs -> $OutputRoot)..." -ForegroundColor Cyan

if ($Stage -in @("check", "paper", "all")) {
    & $VenvPy -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Unit/guard test suite failed." }

    & $VenvPy -O -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Optimized (-O) unit/guard test suite failed." }

    & $VenvPy reproduce.py --mode check-v7 --offline
    if ($LASTEXITCODE -ne 0) { throw "check-v7 --offline failed." }

    & $VenvPy reproduce.py --mode smoke-v7 --offline --output (Join-Path $OutputRoot "llfa-smoke")
    if ($LASTEXITCODE -ne 0) { throw "smoke-v7 --offline failed." }
}

if ($Stage -in @("paper", "all")) {
    $PaperOut = Join-Path $OutputRoot "llfa-paper"
    $FigOut = Join-Path $OutputRoot "llfa-figures"
    & $VenvPy reproduce.py --mode paper-v7 --offline --output $PaperOut
    if ($LASTEXITCODE -ne 0) { throw "paper-v7 --offline failed." }

    & $VenvPy reproduce.py --mode figures-v7 --input $PaperOut --output $FigOut
    if ($LASTEXITCODE -ne 0) { throw "figures-v7 failed." }
}

if ($Stage -in @("large", "all")) {
    $LargeOut = Join-Path $OutputRoot "llfa-large"
    $largeArgs = @("reproduce.py", "--mode", "large-v7", "--data-dir", $ResolvedDataDir, "--output", $LargeOut)
    if ($Offline) { $largeArgs += "--offline" }
    & $VenvPy @largeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "large-v7 exited with code $LASTEXITCODE. Inspect $LargeOut\PARTIAL_OR_FAILED_MANIFEST.json for completed vs. incomplete datasets and recovery steps."
    }
}

Write-Host "[SUCCESS] Stage '$Stage' completed cleanly using isolated interpreter: $VenvPy" -ForegroundColor Green
