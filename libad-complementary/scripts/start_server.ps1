[CmdletBinding()]
param(
    [ValidateSet('cache','raw')][string]$Mode = 'cache',
    [switch]$Pilot,
    [string]$Python = 'python',
    [string]$Paths = '',
    [string]$ExtractionConfig = ''
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if (-not [string]::IsNullOrWhiteSpace($Paths)) { $Paths = (Resolve-Path -LiteralPath $Paths).Path }
if (-not [string]::IsNullOrWhiteSpace($ExtractionConfig)) { $ExtractionConfig = (Resolve-Path -LiteralPath $ExtractionConfig).Path }
Push-Location -LiteralPath $Root
try {
    $env:PYTHONIOENCODING = 'utf-8'
    $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    Write-Host 'Single GPU sequential queue. Stop other GPU jobs first.'
    Write-Host 'No downloads, automatic retries, CPU fallback or TEST threshold selection.'
    & $Python '.\scripts\verify_release.py'
    if ($LASTEXITCODE -ne 0) { throw 'Release verification failed.' }
    if ([string]::IsNullOrWhiteSpace($Paths)) {
        if ($Mode -eq 'cache') { $Paths = '.\configs\paths.local.json' }
        else { $Paths = '.\configs\paths.raw.local.json' }
    }
    if (-not (Test-Path -LiteralPath $Paths -PathType Leaf)) {
        if ($Mode -eq 'cache') { $Example = '.\configs\paths.example.json' }
        else { $Example = '.\configs\paths.raw.example.json' }
        throw "Missing config $Paths. Copy $Example to that path and check server paths."
    }
    if ($Mode -eq 'raw') {
        if ([string]::IsNullOrWhiteSpace($ExtractionConfig)) { $ExtractionConfig = '.\configs\extraction.local.json' }
        if (-not (Test-Path -LiteralPath $ExtractionConfig -PathType Leaf)) {
            throw "Missing $ExtractionConfig. Copy configs/extraction.example.json and set local dataset/weights/cache paths."
        }
    }
    & $Python '.\scripts\check_protocol.py' '--server-run'
    if ($LASTEXITCODE -ne 0) { throw 'Server protocol checks failed. Preserve logs; no automatic retry.' }
    if ($Mode -eq 'raw') {
        & $Python '.\scripts\extract_features.py' '--config' $ExtractionConfig '--server-run'
        if ($LASTEXITCODE -ne 0) { throw 'Offline extraction failed. Preserve incomplete cache; no fallback or retry.' }
    }
    $RunArgs = @('.\scripts\run_suite.py','run','--paths',$Paths,'--server-run')
    if ($Pilot) { $RunArgs += '--pilot' }
    & $Python @RunArgs
    if ($LASTEXITCODE -ne 0) { throw 'Experiment queue failed. Preserve output; inspect the latest log.' }
    Write-Host 'Requested queue finished. See output tables and receipts.'
}
finally { Pop-Location }
