[CmdletBinding()]
param(
    [string]$Existing = "D:\LIBAD_FromScratch\outputs\complementary30_fix2",
    [string]$Output = "D:\LIBAD_FromScratch\outputs\mean_supplement_v1",
    [string]$Python = "python",
    [string]$Paths = "",
    [switch]$PreflightOnly
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $Root
try {
    $env:PYTHONIOENCODING = "utf-8"
    $env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    & $Python ".\scripts\verify_release.py"
    if ($LASTEXITCODE -ne 0) { throw "Release static verification failed." }
    & $Python ".\scripts\check_protocol.py" --server-run
    if ($LASTEXITCODE -ne 0) { throw "Server contract checks failed." }
    $Phase = "run"
    if ($PreflightOnly) { $Phase = "preflight" }
    $RunArgs = @(".\scripts\run_mean_supplement.py", "--existing", $Existing, "--output", $Output, "--phase", $Phase, "--server-run")
    if (-not [string]::IsNullOrWhiteSpace($Paths)) { $RunArgs += @("--paths", (Resolve-Path -LiteralPath $Paths).Path) }
    Write-Host "Mean supplement: 18 new 50-epoch fits; original results remain read-only."
    Write-Host "Single GPU sequential execution. No downloads, automatic retries or CPU fallback."
    & $Python @RunArgs
    if ($LASTEXITCODE -ne 0) { throw "Supplement failed. Preserve output and inspect its latest log." }
    Write-Host "Requested stage finished. Inspect supplement output receipts and tables."
}
finally { Pop-Location }
