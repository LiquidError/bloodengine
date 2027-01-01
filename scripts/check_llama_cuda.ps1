# Live optional integration check. Run from PowerShell 7 with trusted local artifacts.
param(
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Plugin,
    [Parameter(Mandatory)][string]$Model,
    [switch]$LongPrompt
)
$ErrorActionPreference = 'Stop'
$lib = (Resolve-Path -LiteralPath $Plugin).Path
$file = (Resolve-Path -LiteralPath $Model).Path
$base = @('run', '--backend', 'llama-cuda', '--model', $file)
$opt = @('--engine-lib', $lib, '--max-context', '2048', '--gen', '16')
$prompt = "namespace greetings`n`n// Return a friendly greeting.`npub fn greet(name: str) -> str {`n    `"Hello"

function Assert-Rejection([string[]]$Options, [string]$Reason) {
    $msg = & $Engine @base @Options 2>&1
    if ($LASTEXITCODE -eq 0 -or ($msg -join ' ') -notmatch $Reason) {
        throw "Expected $Reason, got $msg"
    }
}

Assert-Rejection @('--ids','1','--engine-lib','relative.dll') 'cannot load plugin'
Assert-Rejection @('--ids','1,-2','--engine-lib',$lib) 'nonnegative'
Assert-Rejection @('--ids','1,2','--engine-lib',$lib,'--max-context','1') 'fit --max-context'
Assert-Rejection @('--ids','1','--engine-lib',$lib,'--spec','auto') 'does not support'

$inputLine = & $Engine tokenize --model $file --prompt $prompt
if ($LASTEXITCODE -or $inputLine -notmatch '^TOKENS=[0-9,]+$') { throw 'Input tokenization failed' }
$ids = $inputLine.Substring(7)
$raw = & $Engine @base @opt --prompt $prompt 2>&1
if ($LASTEXITCODE -or ($raw -join ' ') -notmatch 'llama-cuda: CUDA0' -or
    ($raw -join ' ') -notmatch 'offloaded ([1-9][0-9]*)/\1 layers to GPU') {
    throw "Expected full CUDA offload. $($raw | Select-Object -Last 4)"
}
$line = $raw | Where-Object { $_ -match '^TOKENS=\d+(,\d+)*$' }
if (!$line) { throw 'No tokens generated' }
# Exercise Windows paths written with forward slashes as well as native ones.
if ($IsWindows) { $opt[1] = $lib.Replace('\', '/') }
$direct = & $Engine @base @opt --ids $ids 2>&1
if ($LASTEXITCODE -or $direct -cnotcontains $line) { throw 'Raw token and text inputs diverged' }
$raw | Where-Object { $_ -match 'llama-cuda: CUDA0|offloaded .* layers to GPU|^TOKENS=|^TEXT=' }

if ($LongPrompt) {
    $seq = ((1..1025 | ForEach-Object { '1' }) -join ',')
    $long = & $Engine @base @opt --ids $seq 2>&1
    if ($LASTEXITCODE -or !($long -match '^TOKENS=')) { throw 'Chunked prefill failed' }
    Write-Output 'ok 1025 token prefill'
}
