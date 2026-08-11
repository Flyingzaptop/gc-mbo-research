from __future__ import annotations

import json
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reports/release_validation.json"


def main() -> None:
    report_text = (
        ROOT / "artifacts/reports/overnight_2026-08-06.md"
    ).read_text(encoding="utf-8")
    report_paths = {
        value
        for value in re.findall(r"`([^`]+)`", report_text)
        if value.startswith(("artifacts/", "configs/", "scripts/", "src/"))
    }
    config = json.loads((ROOT / "configs/demo_policy_v1.json").read_text(encoding="utf-8"))
    config_v2 = json.loads(
        (ROOT / "configs/demo_policy_v2_8seed.json").read_text(encoding="utf-8")
    )
    config_v3 = json.loads(
        (ROOT / "configs/demo_policy_v3_wait120.json").read_text(encoding="utf-8")
    )
    symbol = json.loads(
        (ROOT / "artifacts/ctrader/xauusd_symbol_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    trades = pl.read_parquet(
        ROOT / "artifacts/models/high_confidence_v1/exit_60s/ctrader_trades.parquet"
    ).sort("entry_ts")
    entries = trades["entry_ts"].to_numpy()
    exits = trades["exit_ts"].to_numpy()
    pnl = float(trades["ctrader_net_pnl_usd"].sum())
    trades_v2 = pl.read_parquet(
        ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet"
    ).sort("entry_ts")
    pnl_v2 = float(trades_v2["ctrader_net_pnl_usd"].sum())
    trades_v3 = pl.read_parquet(
        ROOT / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet"
    ).sort("entry_ts")
    pnl_v3 = float(trades_v3["ctrader_net_pnl_usd"].sum())
    wait120 = json.loads(
        (ROOT / "artifacts/models/wait120_vote8_v1/metrics.json").read_text(
            encoding="utf-8"
        )
    )
    execution_integrity = json.loads(
        (ROOT / "artifacts/reports/execution_integrity.json").read_text(
            encoding="utf-8"
        )
    )
    prospective = json.loads(
        (ROOT / "configs/prospective_shadow_protocol.json").read_text(
            encoding="utf-8"
        )
    )
    timestamp_semantics = json.loads(
        (ROOT / "artifacts/reports/timestamp_semantics.json").read_text(
            encoding="utf-8"
        )
    )
    persistence = json.loads(
        (
            ROOT / "artifacts/models/persistence_wait120_diagnostic/metrics.json"
        ).read_text(encoding="utf-8")
    )
    lockbox = json.loads(
        (ROOT / "artifacts/reports/prospective_lockbox.json").read_text(
            encoding="utf-8"
        )
    )
    lockbox_hashes_match = True
    for name, expected in lockbox["files"].items():
        digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest().upper()
        lockbox_hashes_match &= digest == expected["sha256"]
    lockbox_frozen_at = datetime.fromisoformat(
        lockbox["frozen_at_utc"].replace("Z", "+00:00")
    ).timestamp()
    latest_frozen_file_mtime = max(
        (ROOT / name).stat().st_mtime for name in lockbox["files"]
    )
    sweep_v2 = json.loads(
        (
            ROOT
            / "artifacts/models/walk_forward_lstm_seed_sweep_v1/metrics.json"
        ).read_text(encoding="utf-8")
    )
    latency_v2 = json.loads(
        (ROOT / "artifacts/reports/v2_walk_forward_latency_stress.json").read_text(
            encoding="utf-8"
        )
    )
    confidence = json.loads(
        (ROOT / "artifacts/reports/statistical_confidence.json").read_text(
            encoding="utf-8"
        )
    )
    retrace = json.loads(
        (ROOT / "artifacts/reports/retrace_sensitivity.json").read_text(
            encoding="utf-8"
        )
    )
    research_split = json.loads(
        (ROOT / "artifacts/reports/research_split_audit.json").read_text(
            encoding="utf-8"
        )
    )
    benchmark = json.loads(
        (ROOT / "artifacts/reports/v2_inference_benchmark.json").read_text(
            encoding="utf-8"
        )
    )
    direction_placebo = json.loads(
        (ROOT / "artifacts/reports/direction_placebo.json").read_text(
            encoding="utf-8"
        )
    )
    unknown_side_vwap = json.loads(
        (ROOT / "artifacts/reports/unknown_side_vwap_audit.json").read_text(
            encoding="utf-8"
        )
    )
    all_trade_impact = json.loads(
        (ROOT / "artifacts/reports/all_trade_candidate_impact.json").read_text(
            encoding="utf-8"
        )
    )
    all_trade_xgb = json.loads(
        (
            ROOT
            / "artifacts/models/minute_boundary_xgb_all_trade_v2_diagnostic/metrics.json"
        ).read_text(encoding="utf-8")
    )
    all_trade_xgb_diagnostic = json.loads(
        (ROOT / "artifacts/reports/all_trade_xgb_diagnostic.json").read_text(
            encoding="utf-8"
        )
    )
    models = [config["xgboost"]["model_path"], *[
        item["model_path"] for item in config["context_lstm"]
    ]]
    models_v2 = [config_v2["xgboost"]["model_path"], *[
        item["model_path"] for item in config_v2["context_lstm"]
    ]]
    models_v3 = [config_v3["xgboost"]["model_path"], *[
        item["model_path"] for item in config_v3["context_lstm"]
    ]]
    commission_artifacts = 0
    all_commissions_match = True
    for artifact in (ROOT / "artifacts/models").rglob("*.parquet"):
        if "ctrader_commission_usd" not in pl.read_parquet_schema(artifact):
            continue
        commission_artifacts += 1
        execution = pl.read_parquet(
            artifact,
            columns=[
                "ctrader_entry_px",
                "ctrader_exit_px",
                "ctrader_commission_usd",
            ],
        )
        expected = (
            execution["ctrader_entry_px"] + execution["ctrader_exit_px"]
        ).to_numpy() * 25.0 / 1_000_000.0
        all_commissions_match &= bool(
            np.allclose(execution["ctrader_commission_usd"].to_numpy(), expected)
        )
    order_api_tokens = (
        "ProtoOA" + "NewOrderReq",
        "ProtoOA" + "ClosePositionReq",
    )
    order_capable_sources = []
    for source_root in (ROOT / "src", ROOT / "scripts"):
        for source in source_root.rglob("*.py"):
            body = source.read_text(encoding="utf-8")
            if any(token in body for token in order_api_tokens):
                order_capable_sources.append(source.relative_to(ROOT).as_posix())
    checks = {
        "all_model_files_exist": all((ROOT / path).is_file() for path in models),
        "direction_is_long_only": config["direction"] == "long_only"
        and trades["direction"].unique().to_list() == [1],
        "fixed_60_second_exit": config["exit_seconds"] == 60
        and bool(((exits - entries) == 60_000_000_000).all()),
        "exit_timer_is_fill_anchored": all(
            item.get("exit_timer_anchor", "").startswith("confirmed broker entry fill")
            for item in (config, config_v2, config_v3)
        ),
        "one_position_no_overlap": bool((entries[1:] >= exits[:-1]).all()),
        "trade_count_matches_config": trades.height
        == config["historical_exact_bbo"]["trades"],
        "pnl_matches_config_rounded": round(pnl, 2)
        == config["historical_exact_bbo"]["net_pnl_usd"],
        "size_0_01_lot_is_1_unit": config["size_lots"] == 0.01
        and symbol["protocol_volume"]["units_for_0_01_lot"] == 1.0
        and config["commission"]["position_units"] == 1.0,
        "commission_schedule_matches_account": (
            symbol["commission"]["type"] == config["commission"]["type"]
            and symbol["commission"]["rate_in_declared_units"]
            == config["commission"]["rate_usd_per_million_per_side"]
        ),
        "all_ctrader_artifact_commissions_match": all_commissions_match,
        "execution_integrity_audit_passes": execution_integrity[
            "all_checks_passed"
        ],
        "prospective_protocol_is_shadow_only": not prospective[
            "broker_orders_allowed"
        ]
        and [item["config"] for item in prospective["policies"]]
        == [
            "configs/demo_policy_v2_8seed.json",
            "configs/demo_policy_v3_wait120.json",
        ]
        and prospective["evaluation"]["minimum_primary_signals"] >= 100
        and prospective["evaluation"]["minimum_elapsed_weeks"] >= 4,
        "prospective_lockbox_hashes_match": lockbox_hashes_match
        and not lockbox["broker_orders_allowed"],
        "prospective_lockbox_time_covers_frozen_files": lockbox_frozen_at
        >= latest_frozen_file_mtime - 1.0
        and lockbox_frozen_at <= datetime.now(timezone.utc).timestamp() + 60.0,
        "no_broker_order_api_in_runtime_or_scripts": not order_capable_sources,
        "timestamp_semantics_audit_passes": timestamp_semantics[
            "all_checks_passed"
        ]
        and timestamp_semantics["totals"]["trade_events"]
        == timestamp_semantics["totals"]["trade_side_bid"]
        + timestamp_semantics["totals"]["trade_side_ask"]
        + timestamp_semantics["totals"]["trade_side_none"]
        + timestamp_semantics["totals"]["trade_side_other"]
        and timestamp_semantics["totals"]["trade_side_other"] == 0,
        "unknown_side_vwap_audit_is_documented": unknown_side_vwap[
            "trade_event_side_counts"
        ]["trade_side_none"]
        == timestamp_semantics["totals"]["trade_side_none"]
        and unknown_side_vwap["cadence_volume"]["unknown_fraction"] > 0
        and unknown_side_vwap["release_entry_count"] > 0
        and unknown_side_vwap["release_entry_direction_sign_changes"] == 0
        and unknown_side_vwap["release_entry_max_shift_fraction_of_old_delta"]
        < 0.05
        and "rebuild candidates/features/models" in unknown_side_vwap["decision"],
        "all_trade_candidate_impact_requires_retraining": all(
            month["jaccard"] < 1.0 for month in all_trade_impact["months"]
        )
        and all_trade_impact["release_entries_present_in_all_trade_candidates"]
        == all_trade_impact["release_entry_keys"]
        and "Retrain every model" in all_trade_impact["decision"],
        "all_trade_xgb_remains_proxy_diagnostic": all_trade_xgb["status"]
        == "post_hoc_m1_proxy_only_requires_exact_bbo_and_walk_forward"
        and all_trade_xgb["feature_semantics"]
        == all_trade_impact["feature_versions"]["corrected"]
        and all_trade_xgb["selected_horizon_seconds"] == 60,
        "all_trade_xgb_is_rejected_by_walk_forward": all_trade_xgb_diagnostic[
            "status"
        ]
        == "rejected_as_release_candidate_regime_dependent"
        and all_trade_xgb_diagnostic["current_exact_bbo"]["missing_quotes"] == 0
        and all_trade_xgb_diagnostic["current_exact_bbo_latency_5000ms"][
            "missing_quotes"
        ]
        == 0
        and all_trade_xgb_diagnostic["early_expanding_walk_forward_m1_proxy"][
            "positive_test_months"
        ]
        == 0,
        "maybe_bad_book_rows_are_excluded": timestamp_semantics["totals"][
            "maybe_bad_book_events"
        ]
        > 0
        and timestamp_semantics["totals"]["maybe_bad_book_rows_marked_valid"]
        == 0
        and timestamp_semantics["cadence_invalid_rows"] == 0,
        "failed_persistence_candidate_is_not_promoted": persistence["status"]
        == "post_hoc_diagnostic_not_release_candidate"
        and persistence["latency_5000ms"]["pnl_usd"] < 0
        and persistence["continuous_trailing20_gate"]["pnl_usd"] < 0,
        "stale_quote_guard_enabled": 0
        < config["execution_guards"]["max_quote_age_ms"]
        <= 3_000,
        "risk_gate_runtime_is_continuous": config["live_entry_gate"]["reset_policy"]
        == "never"
        and config_v2["live_entry_gate"]["reset_policy"] == "never",
        "v2_all_9_model_files_exist": all(
            (ROOT / path).is_file() for path in models_v2
        ),
        "v2_gpu_inference_benchmark_passes": benchmark["device"] == "cuda"
        and benchmark["lstm_models"] == 8
        and benchmark["mean_milliseconds_per_decision_row"] < 100.0,
        "v2_is_8of8_long_only_60s": config_v2["minimum_lstm_votes"] == 8
        and len(config_v2["context_lstm"]) == 8
        and config_v2["direction"] == "long_only"
        and config_v2["exit_seconds"] == 60
        and trades_v2["direction"].unique().to_list() == [1],
        "runtime_entry_guards_are_explicit_in_configs": all(
            item["minimum_retrace_ticks"] == 1.0
            and item["last_allowed_utc_hour"] == 15
            for item in (config, config_v2, config_v3)
        ),
        "frozen_configs_declare_side_resolved_vwap": all(
            item["feature_semantics"]
            == "side_resolved_v1_excludes_T_side_N_from_rolling_vwap"
            for item in (config, config_v2, config_v3)
        )
        and "feature semantics" in prospective["frozen_fields"],
        "v2_trade_count_and_pnl_match_config": trades_v2.height
        == config_v2["historical_exact_bbo"]["trades"]
        and round(pnl_v2, 2)
        == config_v2["historical_exact_bbo"]["net_pnl_usd"],
        "v2_runtime_parity_exact": json.loads(
            (ROOT / "artifacts/reports/demo_runtime_parity_v2_8seed.json").read_text(
                encoding="utf-8"
            )
        )["exact_match"],
        "v2_walk_forward_metrics_match_config": round(
            sweep_v2["overall_exact"]["8"]["net_pnl_usd"], 2
        )
        == config_v2["expanding_walk_forward_exact"]["net_pnl_usd"]
        and round(
            sweep_v2["vote8_preconfigured_trailing20_gate"]["continuous"][
                "pnl_usd"
            ],
            2,
        )
        == config_v2["expanding_walk_forward_exact"][
            "trailing20_gate_continuous_net_pnl_usd"
        ]
        and round(
            sweep_v2["vote8_preconfigured_trailing20_gate"][
                "reset_each_test_month"
            ]["pnl_usd"],
            2,
        )
        == config_v2["expanding_walk_forward_exact"][
            "trailing20_gate_reset_net_pnl_usd"
        ]
        and round(
            sweep_v2["vote8_preconfigured_trailing20_gate"][
                "seeded_with_validation_confirmation_proxy"
            ]["pnl_usd"],
            2,
        )
        == config_v2["expanding_walk_forward_exact"][
            "trailing20_gate_confirmation_seeded_net_pnl_usd"
        ]
        and round(latency_v2["symmetric_latency"]["1000ms"]["raw"]["pnl_usd"], 2)
        == config_v2["expanding_walk_forward_exact"][
            "latency_1000ms_net_pnl_usd"
        ]
        and round(
            latency_v2["symmetric_latency"]["1000ms"][
                "continuous_trailing20_gate_using_delayed_outcomes"
            ]["pnl_usd"],
            2,
        )
        == config_v2["expanding_walk_forward_exact"][
            "latency_1000ms_trailing20_gate_net_pnl_usd"
        ]
        and round(latency_v2["symmetric_latency"]["5000ms"]["raw"]["pnl_usd"], 2)
        == config_v2["expanding_walk_forward_exact"][
            "latency_5000ms_net_pnl_usd"
        ]
        and round(
            latency_v2["symmetric_latency"]["5000ms"][
                "continuous_trailing20_gate_using_delayed_outcomes"
            ]["pnl_usd"],
            2,
        )
        == config_v2["expanding_walk_forward_exact"][
            "latency_5000ms_trailing20_gate_net_pnl_usd"
        ],
        "statistical_confidence_is_descriptive_and_consistent": round(
            confidence["candidates"]["v2_expanding_walk_forward"][
                "net_pnl_usd"
            ],
            2,
        )
        == config_v2["expanding_walk_forward_exact"]["net_pnl_usd"]
        and confidence["candidates"]["v2_expanding_walk_forward"][
            "active_day_cluster_bootstrap"
        ]["fraction_nonpositive"]
        > 0
        and "Post-selection descriptive" in confidence["candidates"][
            "v2_expanding_walk_forward"
        ]["active_day_cluster_bootstrap"]["warning"],
        "retrace_filter_is_not_promoted": retrace[
            "leave_one_test_month_out"
        ]["positive_test_months"]
        < 3
        and retrace["decision"].startswith("Rejected"),
        "requested_research_split_audit_passes": research_split[
            "all_checks_passed"
        ]
        and "post-hoc" in research_split["selection_warning"],
        "direction_placebo_is_negative_for_v2_v3": all(
            dataset["same_timestamps_reverse_short"]["pnl_usd"] < 0
            for dataset in direction_placebo["datasets"].values()
        ),
        "v3_wait120_shadow_config_is_consistent": all(
            (ROOT / path).is_file() for path in models_v3
        )
        and config_v3["minimum_lstm_votes"] == 8
        and config_v3["minimum_armed_wait_seconds"] == 120
        and config_v3["mode"].startswith("shadow_only")
        and trades_v3.height == config_v3["historical_exact_bbo"]["trades"]
        and round(pnl_v3, 2) == config_v3["historical_exact_bbo"]["net_pnl_usd"]
        and round(
            wait120["wait120"]["walk_forward_exact"]["pnl_usd"], 2
        )
        == config_v3["expanding_walk_forward_exact"]["net_pnl_usd"]
        and json.loads(
            (ROOT / "artifacts/reports/demo_runtime_parity_v3_wait120.json").read_text(
                encoding="utf-8"
            )
        )["exact_match"],
        "report_utf8_has_no_replacement_character": "\ufffd"
        not in report_text,
        "all_report_artifact_paths_exist": all(
            (ROOT / path).exists() for path in report_paths
        ),
    }
    report = {
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "exact_trades": trades.height,
        "exact_net_pnl_usd": pnl,
        "v2_exact_trades": trades_v2.height,
        "v2_exact_net_pnl_usd": pnl_v2,
        "v3_exact_trades": trades_v3.height,
        "v3_exact_net_pnl_usd": pnl_v3,
        "ctrader_commission_artifacts_checked": commission_artifacts,
        "broker_order_capable_sources": order_capable_sources,
        "report_artifact_paths_checked": len(report_paths),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
