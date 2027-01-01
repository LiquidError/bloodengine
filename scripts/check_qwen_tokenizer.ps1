# Compare full ID sequences, without generating tokens or loading model weights.
param(
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Tokenizer,
    [Parameter(Mandatory)][string[]]$Model
)
$ErrorActionPreference = 'Stop'
$cases = @(
    "namespace greetings`n`n// Return a friendly greeting.`npub fn greet(name: str) -> str {`n    `"Hello",
    "  pub fn field2(x: u64) -> str {`r`n    x.to_str()`r`n}`r`n",
    "foo(Bar) 42.07 // don't I'LL   `n`n    end   ",
    "café cafe`u{0301} 日本語 Δοκιμή 🐦 007",
    "<|im_start|>user`nHello<|im_end|>`n<|im_start|>assistant`n"
)
foreach ($path in $Model) {
    $file = (Resolve-Path -LiteralPath $path).Path
    foreach ($text in $cases) {
        $raw = & $Tokenizer -m $file --ids --no-escape -p $text
        if ($LASTEXITCODE) { throw "Reference tokenizer failed ($file)" }
        $want = (($raw -join '') | ConvertFrom-Json) -join ','
        $output = & $Engine tokenize --model $file --prompt $text
        if ($LASTEXITCODE -or !$want -or ($output -join '') -cne "TOKENS=$want") {
            throw "Token mismatch for $file and '$text'`nExpected $want`nReceived $output"
        }
        Write-Output "ok $(Split-Path -Leaf $file) $($want.Split(',').Count) IDs"
    }
}
