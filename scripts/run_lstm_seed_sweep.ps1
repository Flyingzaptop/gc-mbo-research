$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$env:PYTHONPATH = 'src;scripts'
$logDirectory = Join-Path $projectRoot 'artifacts\logs\lstm_seed_sweep'
New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null

foreach ($seed in 45..49) {
    $env:CONTEXT_LSTM_SEED = [string]$seed
    $env:CONTEXT_LSTM_OUTPUT = Join-Path $projectRoot "artifacts\models\minute_boundary_lstm_seed$seed"
    $log = Join-Path $logDirectory "seed$seed.log"
    & $python (Join-Path $PSScriptRoot 'train_context_lstm.py') *>&1 | Tee-Object -FilePath $log
}

Remove-Item Env:CONTEXT_LSTM_SEED -ErrorAction SilentlyContinue
Remove-Item Env:CONTEXT_LSTM_OUTPUT -ErrorAction SilentlyContinue
& $python (Join-Path $PSScriptRoot 'build_lstm_seed_sweep_consensus.py') *>&1 |
    Tee-Object -FilePath (Join-Path $logDirectory 'consensus.log')
