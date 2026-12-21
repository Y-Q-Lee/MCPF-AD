[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Command,
    [Parameter(Mandatory=$true)][string]$WorkRoot,
    [string]$DatasetRoot = '',
    [string]$WeightsDir = '',
    [string]$NormalCache = '',
    [string]$TestCache = '',
    [string]$SourceRun = '',
    [string]$Python = 'python',
    [switch]$Pilot
)
$ErrorActionPreference = 'Stop'
$Script = Join-Path $PSScriptRoot 'reproduce.py'
$RunArgs = @('-u', $Script, $Command, '--work-root', $WorkRoot, '--server-run')
foreach ($Pair in @(@('dataset-root',$DatasetRoot), @('weights-dir',$WeightsDir), @('normal-cache',$NormalCache), @('test-cache',$TestCache), @('source-run',$SourceRun))) {
    if (-not [string]::IsNullOrWhiteSpace($Pair[1])) { $RunArgs += @('--' + $Pair[0], $Pair[1]) }
}
if ($Pilot) { $RunArgs += '--pilot' }
& $Python @RunArgs
if ($LASTEXITCODE -ne 0) { throw "Reproduction command failed (exit $LASTEXITCODE). Preserve outputs and inspect logs. No automatic retry was made." }
