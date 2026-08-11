$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$env:PYTHONPATH = 'src;scripts'

function Invoke-CheckedNative {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [string[]]$Arguments = @()
    )
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

Push-Location $projectRoot
try {
    Invoke-CheckedNative $python @('scripts\verify_databento_manifest.py')
    Invoke-CheckedNative $python @('scripts\audit_timestamp_semantics.py')
    Invoke-CheckedNative $python @('scripts\audit_unknown_side_vwap.py')
    Invoke-CheckedNative $python @('scripts\analyze_all_trade_candidate_impact.py')
    Invoke-CheckedNative $python @('scripts\analyze_all_trade_xgb_diagnostic.py')
    Invoke-CheckedNative $python @('scripts\audit_research_split.py')
    Invoke-CheckedNative $python @('-m', 'pytest', '-q')
    Invoke-CheckedNative $python @('-m', 'compileall', '-q', 'src', 'scripts', 'tests')
    Invoke-CheckedNative $python @('-m', 'pip', 'check')
    Invoke-CheckedNative $python @('scripts\validate_demo_runtime_parity.py')
    Invoke-CheckedNative $python @(
        'scripts\validate_demo_runtime_parity.py',
        '--config', 'configs\demo_policy_v2_8seed.json',
        '--expected-trades', 'artifacts\models\lstm_seed_sweep_consensus\votes_8_trades.parquet',
        '--output', 'artifacts\reports\demo_runtime_parity_v2_8seed.json'
    )
    Invoke-CheckedNative $python @(
        'scripts\validate_demo_runtime_parity.py',
        '--config', 'configs\demo_policy_v3_wait120.json',
        '--expected-trades', 'artifacts\models\wait120_vote8_v1\current_exact_trades.parquet',
        '--output', 'artifacts\reports\demo_runtime_parity_v3_wait120.json'
    )
    $pythonScripts = @(
        'scripts\analyze_exit_horizons.py',
        'scripts\analyze_policy_robustness.py',
        'scripts\analyze_execution_costs.py',
        'scripts\audit_execution_integrity.py',
        'scripts\analyze_contract_regimes.py',
        'scripts\analyze_candidate_slippage_stress.py',
        'scripts\analyze_persistence_candidate.py',
        'scripts\analyze_entry_selection_null.py',
        'scripts\analyze_v2_latency_stress.py',
        'scripts\analyze_statistical_confidence.py',
        'scripts\analyze_retrace_sensitivity.py',
        'scripts\analyze_direction_placebo.py',
        'scripts\analyze_walk_forward_consensus.py',
        'scripts\analyze_walk_forward_target60.py',
        'scripts\analyze_walk_forward_xgb_wait30.py',
        'scripts\analyze_walk_forward_meta_gate.py',
        'scripts\analyze_vote8_gate_robustness.py',
        'scripts\analyze_vote_threshold_selection.py',
        'scripts\analyze_wait_floor_sensitivity.py',
        'scripts\plot_walk_forward_gate.py',
        'scripts\plot_vote8_gate.py',
        'scripts\plot_wait120_comparison.py',
        'scripts\plot_overnight_summary.py',
        'scripts\plot_v2_latency_stress.py',
        'scripts\scan_credentials.py',
        'scripts\benchmark_v2_inference.py',
        'scripts\build_prospective_lockbox.py',
        'scripts\validate_release_bundle.py'
    )
    foreach ($script in $pythonScripts) {
        Invoke-CheckedNative $python @($script)
    }

    Push-Location (Join-Path $projectRoot 'rust\gc-mbo')
    try {
        Invoke-CheckedNative 'cargo' @('test', '--release')
        Invoke-CheckedNative 'cargo' @('clippy', '--release', '--', '-D', 'warnings')
    }
    finally {
        Pop-Location
    }

    Invoke-CheckedNative $python @('scripts\build_artifact_manifest.py')
    Invoke-CheckedNative $python @('scripts\verify_artifact_manifest.py')
}
finally {
    Pop-Location
}
