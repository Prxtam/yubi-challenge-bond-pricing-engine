<#
.SYNOPSIS
    Local Windows PowerShell convenience wrapper mirroring the primary Makefile targets.
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("test", "lint", "typecheck", "run")]
    [string]$Target = "test"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $VenvPython) {
        $PyCmd = @($VenvPython)
    } else {
        $PyCmd = @("py", "-3.12")
    }

    function Invoke-Py {
        param([string[]]$PyArgs)
        $exe = $PyCmd[0]
        $prefix = if ($PyCmd.Count -gt 1) { $PyCmd[1..($PyCmd.Count - 1)] } else { @() }
        & $exe @($prefix + $PyArgs)
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }

    $env:PYTHONPATH = (Join-Path $RepoRoot "src")

    switch ($Target) {
        "lint" {
            Invoke-Py @("-m", "ruff", "check", "src", "tests")
        }
        "typecheck" {
            Invoke-Py @("-m", "mypy", "--strict", "src")
        }
        "test" {
            Invoke-Py @("-m", "ruff", "check", "src", "tests")
            Invoke-Py @("-m", "mypy", "--strict", "src")
            Invoke-Py @("-m", "pytest", "-q")
        }
        "run" {
            Write-Host "End-to-end CLI demo will be wired in M6 (see docs/SPEC.md)."
            Invoke-Py @("-c", "import bondengine; print('Bond Pricing Engine', bondengine.__version__)")
        }
    }
}
finally {
    Pop-Location
}
