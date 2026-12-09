[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)] [string]$ModelRoot,
    [ValidateRange(1,65535)] [int]$Port = 8080,
    [string]$PixelCache,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if (-not $PixelCache) { $PixelCache = Join-Path $PSScriptRoot 'pixel-lookup/pixel.ngram' }
$server = Join-Path $ModelRoot 'llmash-v0.6.2a-cu13/llama-server.exe'
$model = Join-Path $ModelRoot 'models/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf'
$draft = Join-Path $ModelRoot 'centroid-assistant/qat-mtp-gemma-4-E4B-it-Q4_0-centroids.gguf'
$missing = @($server, $model, $draft, $PixelCache | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
$serverArgs = @(
    '-m', $model, '--alias', 'huihui-gemma-4-e4b', '--host', '127.0.0.1', '--port', "$Port", '--ui', '--cors-origins', 'localhost',
    '-np', '1', '-c', '131072', '--no-context-shift', '--ctx-checkpoints', '0', '--cache-ram', '0',
    '--fit', 'off', '-ngl', '999', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-b', '2048', '-ub', '512',
    '-md', $draft, '-ngld', '999', '-bs',
    '--spec-type', 'ngram-cache,draft-mtp', '--lookup-cache-static', $PixelCache, '--spec-draft-n-max', '2',
    '--reasoning', 'off', '--reasoning-budget', '-1', '--temp', '0'
)
if ($DryRun) {
    [ordered]@{ executable = $server; arguments = $serverArgs; environment = @{ LLAMA_DRAFT_CENTROIDS = '1' };
                missing_files = $missing; ui = "http://127.0.0.1:$Port/" } | ConvertTo-Json -Depth 4
    exit 0
}
if ($missing.Count) { throw ('Missing files: ' + ($missing -join ', ')) }
Write-Host "Huihui + Pixel, 131072-token context | http://127.0.0.1:$Port/ | Ctrl+C to stop"
$previous = $env:LLAMA_DRAFT_CENTROIDS
try {
    $env:LLAMA_DRAFT_CENTROIDS = '1'
    & $server @serverArgs
    $status = $LASTEXITCODE
} finally {
    $env:LLAMA_DRAFT_CENTROIDS = $previous
}
exit $status
