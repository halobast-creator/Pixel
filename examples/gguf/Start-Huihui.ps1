[CmdletBinding()]
param(
    [Parameter(Position=0)]
    [ValidateSet('Chat', 'Parallel', 'Edit', 'Baseline')]
    [string]$Mode = 'Chat',
    [ValidateRange(1,65535)]
    [int]$Port = 8080,
    [ValidateSet(4, 8, 16)]
    [int]$ParallelSlots = 8,
    [Parameter(Mandatory=$true)]
    [ValidateNotNullOrEmpty()]
    [string]$ModelRoot,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if ($Mode -ne 'Parallel' -and $PSBoundParameters.ContainsKey('ParallelSlots')) {
    throw '-ParallelSlots applies only to Parallel mode.'
}
$server = Join-Path $ModelRoot 'llama-b13077-cu135\llama-server.exe'
$target = Join-Path $ModelRoot 'models\Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf'
$draft = Join-Path $ModelRoot 'models\qat-mtp-gemma-4-E4B-it-Q4_0.gguf'
$origin = "http://127.0.0.1:$Port"
$required = @($server, $target)
$slots = 1
$ctx = 4096
$attention = 'on'
$spec = @()
switch ($Mode) {
    'Chat' {
        $attention = 'off'
        $required += $draft
        $spec = @('--spec-type', 'ngram-mod,draft-mtp', '-md', $draft, '--spec-draft-n-max', '3',
                  '--spec-ngram-mod-n-match', '8', '--spec-ngram-mod-n-min', '4',
                  '--spec-ngram-mod-n-max', '48', '-b', '256', '-ub', '64')
    }
    'Parallel' {
        $slots = $ParallelSlots
        $ctx = 1024 * $slots
    }
    'Edit' {
        $spec = @('--spec-type', 'ngram-mod', '--spec-ngram-mod-n-match', '8',
                  '--spec-ngram-mod-n-min', '4', '--spec-ngram-mod-n-max', '48')
    }
}
$serverArgs = @('-m', $target, '--alias', 'huihui-gemma-4-e4b',
                '--host', '127.0.0.1', '--port', [string]$Port, '--ui', '--cors-origins', 'localhost',
                '-ngl', '999', '-c', [string]$ctx, '-np', [string]$slots, '-fa', $attention,
                '--fit', 'off', '--cache-ram', '0', '--temp', '0', '--reasoning-budget', '0') + $spec

$missing = @($required | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
if ($DryRun) {
    [ordered]@{ mode = $Mode; ui = "$origin/"; api = "$origin/v1"; executable = $server
                arguments = $serverArgs; missing_files = $missing } | ConvertTo-Json -Depth 3
    exit 0
}
if ($missing.Count) {
    throw ("Required files were not found: " + ($missing -join ', '))
}

Write-Host "Huihui $Mode | Web UI: $origin/ | OpenAI API: $origin/v1"
Write-Host 'After loading, open the Web UI in a browser. Press Ctrl+C here to stop.'
& $server @serverArgs
exit $LASTEXITCODE
