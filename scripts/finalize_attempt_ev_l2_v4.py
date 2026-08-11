from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "reports" / "attempt_ev_l2_v4"
FEATURES = ROOT / "artifacts" / "features"
PACKAGE = ROOT / "artifacts" / "reports" / "attempt_ev_l2_v4_package_20260811"
ZIP_PATH = ROOT / "artifacts" / "reports" / "attempt_ev_l2_v4_full_20260811.zip"
LATENCIES = [50, 100, 250, 500]
DEV_MONTHS = [202606, 202607]


def event_path(month: int) -> Path:
    matches = sorted(FEATURES.glob(f"*{month:06d}*.events.bin.zst"))
    if len(matches) != 1:
        raise RuntimeError(f"event file ambiguity for {month}")
    return matches[0]


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    value = spearmanr(x, y).statistic
    return float(value) if np.isfinite(value) else np.nan


def assign_deciles(frame: pd.DataFrame, score: str, group: str = "latency_ms") -> pd.Series:
    output = pd.Series(index=frame.index, dtype="Int64")
    for _, block in frame.groupby(group, sort=True):
        ranks = block[score].rank(method="first")
        output.loc[block.index] = pd.qcut(ranks, 10, labels=False, duplicates="drop").astype(int) + 1
    return output


def fill_diagnostics() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_parquet(OUT / "fill_diagnostics.parquet")
    oof = frame[frame.phase == "walk_forward"].copy()
    oof["probability_decile"] = assign_deciles(oof, "calibrated_probability")
    metrics = []
    for latency, block in oof.groupby("latency_ms"):
        y = block.actual_fill.to_numpy()
        raw = block.raw_probability.to_numpy()
        calibrated = block.calibrated_probability.to_numpy()
        baseline = block.training_base_rate.to_numpy()
        base_brier = float(np.mean((y - baseline) ** 2))
        cal_brier = brier_score_loss(y, calibrated)
        reliability = block.groupby("probability_decile", observed=True).agg(
            rows=("actual_fill", "size"),
            mean_predicted=("calibrated_probability", "mean"),
            realized_fill_rate=("actual_fill", "mean"),
        )
        ece = float(
            np.average(
                np.abs(reliability.mean_predicted - reliability.realized_fill_rate),
                weights=reliability.rows,
            )
        )
        metrics.append(
            {
                "latency_ms": int(latency),
                "rows": int(len(block)),
                "fill_rate": float(y.mean()),
                "roc_auc_raw": float(roc_auc_score(y, raw)),
                "pr_auc_raw": float(average_precision_score(y, raw)),
                "brier_raw": float(brier_score_loss(y, raw)),
                "roc_auc_calibrated": float(roc_auc_score(y, calibrated)),
                "pr_auc_calibrated": float(average_precision_score(y, calibrated)),
                "brier_calibrated": float(cal_brier),
                "brier_constant_baseline": base_brier,
                "brier_skill_calibrated": float(1.0 - cal_brier / base_brier),
                "ece_decile": ece,
            }
        )
    reliability = (
        oof.groupby(["latency_ms", "probability_decile"], observed=True)
        .agg(
            rows=("actual_fill", "size"),
            probability_min=("calibrated_probability", "min"),
            probability_max=("calibrated_probability", "max"),
            mean_predicted=("calibrated_probability", "mean"),
            realized_fill_rate=("actual_fill", "mean"),
        )
        .reset_index()
    )
    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(OUT / "fill_oof_metrics.csv", index=False)
    reliability.to_csv(OUT / "fill_oof_reliability_deciles.csv", index=False)
    return metrics_frame, reliability


def conditional_diagnostics() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pd.read_parquet(OUT / "conditional_l2_diagnostics.parquet")
    oof = frame[frame.phase == "walk_forward"].copy()
    oof["score_decile"] = assign_deciles(oof, "predicted_net_usd")
    metrics = []
    for latency, block in oof.groupby("latency_ms"):
        y = block.actual_net_usd.to_numpy()
        pred = block.predicted_net_usd.to_numpy()
        constant = block.constant_train_action_mean_usd.to_numpy()
        model_mse = float(np.mean((y - pred) ** 2))
        constant_mse = float(np.mean((y - constant) ** 2))
        top = block[block.score_decile == block.score_decile.max()]
        metrics.append(
            {
                "latency_ms": int(latency),
                "filled_action_rows": int(len(block)),
                "standard_oof_r2": float(r2_score(y, pred)),
                "mse_skill_vs_train_action_mean": float(1.0 - model_mse / constant_mse),
                "spearman": safe_spearman(pred, y),
                "prediction_std_usd": float(np.std(pred)),
                "actual_std_usd": float(np.std(y)),
                "prediction_mean_usd": float(np.mean(pred)),
                "actual_mean_usd": float(np.mean(y)),
                "top_decile_realized_ev_usd": float(top.actual_net_usd.mean()),
                "top_decile_uplift_vs_all_usd": float(
                    top.actual_net_usd.mean() - block.actual_net_usd.mean()
                ),
            }
        )
    deciles = (
        oof.groupby(["latency_ms", "score_decile"], observed=True)
        .agg(
            rows=("actual_net_usd", "size"),
            prediction_min=("predicted_net_usd", "min"),
            prediction_max=("predicted_net_usd", "max"),
            predicted_ev_usd=("predicted_net_usd", "mean"),
            realized_ev_usd=("actual_net_usd", "mean"),
            realized_win_rate=("actual_net_usd", lambda values: float((values > 0).mean())),
        )
        .reset_index()
    )
    action = (
        oof.groupby(["latency_ms", "side", "horizon_s"], observed=True)
        .agg(
            rows=("actual_net_usd", "size"),
            predicted_ev_usd=("predicted_net_usd", "mean"),
            realized_ev_usd=("actual_net_usd", "mean"),
            prediction_std_usd=("predicted_net_usd", "std"),
            actual_std_usd=("actual_net_usd", "std"),
        )
        .reset_index()
    )
    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(OUT / "conditional_l2_oof_metrics.csv", index=False)
    deciles.to_csv(OUT / "conditional_l2_oof_score_deciles.csv", index=False)
    action.to_csv(OUT / "conditional_l2_oof_by_side_horizon.csv", index=False)
    return metrics_frame, deciles, action


def aggregate_policy() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(OUT / "policy_summary_by_month.csv")
    ledger = pd.read_csv(OUT / "policy_trade_ledger.csv")
    aggregate = (
        summary.groupby(["phase", "scheme", "latency_ms"], dropna=False)
        .agg(
            months=("month", "nunique"),
            positive_sample_decisions=("positive_sample_decisions", "sum"),
            attempts=("attempts", "sum"),
            fills=("fills", "sum"),
            net_sum_usd=("net_sum_usd", "sum"),
            mean_monthly_net_usd=("net_sum_usd", "mean"),
            positive_month_rate=("net_sum_usd", lambda values: float((values > 0).mean())),
            worst_month_usd=("net_sum_usd", "min"),
            best_month_usd=("net_sum_usd", "max"),
        )
        .reset_index()
    )
    daily = (
        ledger.groupby(["phase", "scheme", "latency_ms", "day"], observed=True)
        .agg(trades=("net_usd", "size"), net_usd=("net_usd", "sum"))
        .reset_index()
    )
    bootstrap_rows = []
    rng = np.random.default_rng(20260811)
    for (scheme, latency), block in ledger[ledger.phase == "frozen"].groupby(
        ["scheme", "latency_ms"], observed=True
    ):
        weekly = block.groupby("week").net_usd.sum().to_numpy()
        if len(weekly):
            draw = rng.integers(0, len(weekly), size=(10_000, len(weekly)))
            totals = weekly[draw].sum(axis=1)
            low, high = np.quantile(totals, [0.025, 0.975])
        else:
            low = high = 0.0
        bootstrap_rows.append(
            {
                "scheme": scheme,
                "latency_ms": int(latency),
                "week_blocks": int(len(weekly)),
                "net_sum_usd": float(weekly.sum()),
                "weekly_block_bootstrap_total_low95_usd": float(low),
                "weekly_block_bootstrap_total_high95_usd": float(high),
            }
        )
    for latency in LATENCIES:
        bootstrap_rows.append(
            {
                "scheme": "no_trade",
                "latency_ms": latency,
                "week_blocks": 0,
                "net_sum_usd": 0.0,
                "weekly_block_bootstrap_total_low95_usd": 0.0,
                "weekly_block_bootstrap_total_high95_usd": 0.0,
            }
        )
    bootstrap = pd.DataFrame(bootstrap_rows)
    aggregate.to_csv(OUT / "policy_aggregate.csv", index=False)
    daily.to_csv(OUT / "policy_daily.csv", index=False)
    bootstrap.to_csv(OUT / "policy_weekly_block_bootstrap.csv", index=False)
    return aggregate, daily, bootstrap


def integrity_audit() -> dict[str, object]:
    ledger = pd.read_csv(OUT / "policy_trade_ledger.csv")
    frozen_decisions = pd.read_parquet(OUT / "frozen_sample_decisions.parquet")
    candidate_parts = []
    outcome_parts = []
    for month in [202601, 202602, 202603, 202604, 202605, 202606, 202607]:
        candidate = pd.read_csv(OUT / f"attempt_target_candidates_{month}.csv")
        candidate["month"] = month
        candidate_parts.append(candidate)
        outcome = pd.read_csv(
            OUT / f"attempt_targets_{month}.csv",
            usecols=[
                "candidate_id",
                "horizon_s",
                "exit_ts",
                "exit_raw",
                "net_usd",
                "exact_mfe_usd",
                "exact_mae_usd",
                "exit_reason",
            ],
        )
        outcome["month"] = month
        outcome_parts.append(outcome)
    candidates = pd.concat(candidate_parts, ignore_index=True)
    outcomes = pd.concat(outcome_parts, ignore_index=True)
    merged = ledger.merge(
        candidates[
            [
                "month",
                "candidate_id",
                "latency_ms",
                "sample_index",
                "side",
                "fill_ts",
                "entry_raw",
                "cancel_ack_ts",
            ]
        ],
        on=["month", "candidate_id", "latency_ms", "sample_index", "side", "fill_ts", "entry_raw"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_candidate"),
    ).merge(
        outcomes,
        on=["month", "candidate_id", "horizon_s"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_target"),
    )
    arithmetic = np.where(
        merged.side.to_numpy() > 0,
        (merged.exit_raw.to_numpy() - merged.entry_raw.to_numpy()) / 1e9 * 100.0 - 5.0,
        (merged.entry_raw.to_numpy() - merged.exit_raw.to_numpy()) / 1e9 * 100.0 - 5.0,
    )
    overlaps = 0
    for _, block in ledger.groupby(["group_id", "month"], observed=True):
        ordered = block.sort_values("fill_ts")
        overlaps += int(
            np.sum(
                ordered.fill_ts.to_numpy()[1:]
                < ordered.exit_ts.to_numpy()[:-1]
            )
        )
    positive = frozen_decisions.action_index >= 0
    checks = {
        "all_ledgers_matched_candidate": bool(merged.cancel_ack_ts.notna().all()),
        "all_ledgers_matched_target": bool(merged.net_usd_target.notna().all()),
        "fills_before_cancel_ack": bool((merged.fill_ts <= merged.cancel_ack_ts).all()),
        "net_matches_target": bool(np.allclose(merged.net_usd, merged.net_usd_target, atol=1e-8)),
        "exit_ts_matches_target": bool((merged.exit_ts == merged.exit_ts_target).all()),
        "exit_raw_matches_target": bool((merged.exit_raw == merged.exit_raw_target).all()),
        "executable_arithmetic": bool(np.allclose(merged.net_usd, arithmetic, atol=1e-8)),
        "no_overlapping_positions": overlaps == 0,
        "no_fallback_exit_reason": not merged.exit_reason_target.astype(str).str.contains("fallback").any(),
        "positive_actions_have_positive_score": bool(
            (frozen_decisions.loc[positive, "predicted_attempt_ev_usd"] > 0).all()
        ),
        "no_trade_has_zero_reported_score": bool(
            (frozen_decisions.loc[~positive, "predicted_attempt_ev_usd"] == 0).all()
        ),
    }
    replay_audits = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(OUT.glob("attempt_targets_*.audit.json"))
    ]
    alignment = json.loads((OUT / "alignment_audit.json").read_text(encoding="utf-8"))
    audit = {
        "pass": all(checks.values())
        and all(item["implementation_pass"] for item in replay_audits)
        and alignment["pass"],
        "checks": checks,
        "ledger_rows": int(len(ledger)),
        "overlaps": overlaps,
        "max_abs_pnl_arithmetic_error_usd": float(np.max(np.abs(merged.net_usd - arithmetic))),
        "reset_force_close_rows": int(sum(item["reset_force_closes"] for item in replay_audits)),
        "eof_force_close_rows": int(sum(item["eof_force_closes"] for item in replay_audits)),
        "alignment_pass": alignment["pass"],
        "all_replay_audits_pass": all(item["implementation_pass"] for item in replay_audits),
    }
    (OUT / "integrity_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if not audit["pass"]:
        raise RuntimeError(f"integrity audit failed: {audit}")
    return audit


def run_mtm() -> pd.DataFrame:
    ledger = pd.read_csv(OUT / "policy_trade_ledger.csv")
    frozen = ledger[ledger.phase == "frozen"].copy()
    outputs = []
    for month in DEV_MONTHS:
        block = frozen[frozen.month == month]
        input_path = OUT / f"frozen_portfolio_input_{month}.csv"
        output_path = OUT / f"frozen_portfolio_mtm_{month}.csv"
        curve_path = OUT / f"frozen_portfolio_mtm_curve_{month}.csv"
        block.to_csv(input_path, index=False)
        subprocess.run(
            [
                "cargo",
                "run",
                "--release",
                "--manifest-path",
                str(ROOT / "rust" / "gc-mbo" / "Cargo.toml"),
                "--bin",
                "portfolio_mtm",
                "--",
                "--input",
                str(event_path(month)),
                "--ledger",
                str(input_path),
                "--output",
                str(output_path),
                "--curve",
                str(curve_path),
            ],
            cwd=ROOT,
            check=True,
        )
        item = pd.read_csv(output_path)
        item.insert(0, "month", month)
        outputs.append(item)
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(OUT / "frozen_portfolio_mtm_all.csv", index=False)
    if (result.arithmetic_mismatches != 0).any() or (result.incomplete_total != 0).any():
        raise RuntimeError("portfolio MTM audit failed")
    return result


def objective_audit() -> dict[str, object]:
    rows = []
    for latency in LATENCIES:
        direct = xgb.Booster()
        direct.load_model(OUT / "models" / f"direct_attempt_l2_L{latency}.json")
        direct_config = json.loads(direct.save_config())
        direct_objective = direct_config["learner"]["objective"]["name"]
        conditional = lgb.Booster(model_file=str(OUT / "models" / f"conditional_pnl_l2_L{latency}.txt"))
        fill = lgb.Booster(model_file=str(OUT / "models" / f"fill_L{latency}.txt"))
        rows.append(
            {
                "latency_ms": latency,
                "direct_engine": "xgboost_gpu_quantile_dmatrix",
                "direct_objective": direct_objective,
                "conditional_objective": conditional.dump_model()["objective"],
                "fill_objective": fill.dump_model()["objective"],
            }
        )
    audit = {
        "pass": all(item["direct_objective"] == "reg:squarederror" for item in rows)
        and all("regression" in item["conditional_objective"] for item in rows)
        and all("binary" in item["fill_objective"] for item in rows),
        "models": rows,
        "interpretation": "reg:squarederror and LightGBM regression_l2 both minimize squared-error L2 loss.",
    }
    (OUT / "model_objective_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if not audit["pass"]:
        raise RuntimeError(f"objective audit failed: {audit}")
    return audit


def render_report(
    fill: pd.DataFrame,
    conditional: pd.DataFrame,
    policy: pd.DataFrame,
    bootstrap: pd.DataFrame,
    mtm: pd.DataFrame,
    integrity: dict[str, object],
) -> str:
    frozen = policy[policy.phase == "frozen"].copy()
    oof = policy[policy.phase == "walk_forward"].copy()
    best_frozen = frozen.sort_values("net_sum_usd", ascending=False).iloc[0]
    best_oof = oof.sort_values("net_sum_usd", ascending=False).iloc[0]
    lower = bootstrap.sort_values("weekly_block_bootstrap_total_low95_usd", ascending=False).iloc[0]
    conditional_pass = bool(
        (conditional.standard_oof_r2 > 0).any()
        and (conditional.spearman > 0).any()
        and (conditional.top_decile_uplift_vs_all_usd > 0).any()
    )
    deployable = bool(
        best_frozen.net_sum_usd > 0
        and lower.weekly_block_bootstrap_total_low95_usd > 0
        and conditional_pass
    )
    verdict = (
        "DEVELOPMENT SIGNAL ONLY — нужен новый untouched future MBO"
        if deployable
        else "FAIL / NO_TRADE — надёжный conditional-on-fill edge не подтверждён"
    )
    fill_table = fill.round(6).to_markdown(index=False)
    cond_table = conditional.round(6).to_markdown(index=False)
    frozen_table = frozen[
        [
            "scheme",
            "latency_ms",
            "fills",
            "net_sum_usd",
            "positive_month_rate",
            "worst_month_usd",
            "best_month_usd",
        ]
    ].round(4).to_markdown(index=False)
    mtm_table = mtm[
        ["month", "group_id", "trades", "ending_realized_usd", "mtm_max_drawdown_usd"]
    ].round(4).to_markdown(index=False)
    return f"""# Direct attempt-EV + fill-conditional L2 v4

## Вердикт

**{verdict}.**

Это development-эксперимент. June и July уже многократно изучались и не являются untouched test. Никаких live/demo-ордеров не размещалось.

## Что исправлено

- Direct target для каждого `(side, horizon)`: `0` без FIFO-fill, executable net PnL после fill.
- Direct-модель обучена L2 (`reg:squarederror`, эквивалент `regression_l2`) на всех 16 action-строках каждого sample без downsampling no-fill.
- Two-part ветка: calibrated `P(fill) × E[PnL|fill]`; conditional regressor теперь L2, не Huber.
- `no_trade` входит в каждый sample: `argmax(0, predicted_attempt_EV)`.
- Ни один недоступный horizon не заменяется более ранним. Fixed order выходит на первом valid BBO после deadline; reset вызывает заранее заданный first-valid-BBO force-close.
- Feature/label alignment проверен на всех 980,161 строках; приложен полный feature-generator source chain.

## Fill model: OOF October→May

{fill_table}

Полные probability-deciles: `fill_oof_reliability_deciles.csv`.

## Conditional L2: OOF только фактические fills

{cond_table}

Главные критерии: OOF R²/skill против causal train-action mean, Spearman, prediction dispersion и top-decile uplift. Полные deciles и разрез `(side,horizon)` приложены.

## Frozen October–May → June/July development

{frozen_table}

Лучший raw development-результат: `{best_frozen.scheme}` L{int(best_frozen.latency_ms)}, ${best_frozen.net_sum_usd:,.2f}. Лучший OOF aggregate: `{best_oof.scheme}` L{int(best_oof.latency_ms)}, ${best_oof.net_sum_usd:,.2f}. Это не разрешение торговать: weekly block-bootstrap lower bound лучшего варианта = ${lower.weekly_block_bootstrap_total_low95_usd:,.2f}.

## Event-by-event MTM

{mtm_table}

## Проверки

- Alignment/replay/ledger integrity: **{'PASS' if integrity['pass'] else 'FAIL'}**.
- Ledger rows: {integrity['ledger_rows']:,}; overlaps: {integrity['overlaps']}.
- Maximum PnL arithmetic error: ${integrity['max_abs_pnl_arithmetic_error_usd']:.10f}.
- Reset force-close target rows: {integrity['reset_force_close_rows']}; EOF force-close target rows: {integrity['eof_force_close_rows']}.
- Commission: exactly $5 round trip per GC; Long exits at Bid, Short at Ask.

## Честное ограничение

Этот эксперимент отвечает только на вопрос, научились ли две конкретные L2-конструкции ранжировать attempt EV на текущих causal L3 features. Даже положительный June/July результат остаётся development. Финальное решение возможно только после заморозки одной политики и проверки на новых будущих GC MBO.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package() -> None:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    (PACKAGE / "results").mkdir(parents=True)
    (PACKAGE / "source" / "python").mkdir(parents=True)
    (PACKAGE / "source" / "rust").mkdir(parents=True)
    result_patterns = [
        "*.md",
        "*.json",
        "*.csv",
        "*.parquet",
    ]
    for pattern in result_patterns:
        for path in OUT.glob(pattern):
            shutil.copy2(path, PACKAGE / "results" / path.name)
    shutil.copytree(OUT / "models", PACKAGE / "models")
    python_sources = [
        ROOT / "scripts" / "build_attempt_target_replay.py",
        ROOT / "scripts" / "audit_attempt_ev_alignment.py",
        ROOT / "scripts" / "train_attempt_ev_l2_v4.py",
        ROOT / "scripts" / "finalize_attempt_ev_l2_v4.py",
        ROOT / "scripts" / "build_l3_uniform_candidates.py",
        ROOT / "scripts" / "build_l3_uniform_snapshots.py",
        ROOT / "scripts" / "audit_fifo_trap_v2.py",
        ROOT / "src" / "gc_mbo" / "attempt_ev.py",
        ROOT / "src" / "gc_mbo" / "fifo_horizon.py",
        ROOT / "src" / "gc_mbo" / "binary.py",
        ROOT / "src" / "gc_mbo" / "rule_strategy.py",
        ROOT / "src" / "gc_mbo" / "l3_research.py",
        ROOT / "src" / "gc_mbo" / "l3_rules.py",
        ROOT / "src" / "gc_mbo" / "seventh_l3.py",
    ]
    for path in python_sources:
        shutil.copy2(path, PACKAGE / "source" / "python" / path.name)
    rust_sources = [
        ROOT / "rust" / "gc-mbo" / "Cargo.toml",
        ROOT / "rust" / "gc-mbo" / "src" / "bin" / "attempt_targets.rs",
        ROOT / "rust" / "gc-mbo" / "src" / "bin" / "fifo_horizon.rs",
        ROOT / "rust" / "gc-mbo" / "src" / "bin" / "portfolio_mtm.rs",
        ROOT / "rust" / "gc-mbo" / "src" / "bin" / "seventh_l3.rs",
    ]
    for path in rust_sources:
        shutil.copy2(path, PACKAGE / "source" / "rust" / path.name)
    manifest = []
    for path in sorted(item for item in PACKAGE.rglob("*") if item.is_file()):
        manifest.append(
            {
                "path": str(path.relative_to(PACKAGE)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    (PACKAGE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(item for item in PACKAGE.rglob("*") if item.is_file()):
            archive.write(path, path.relative_to(PACKAGE))


def main() -> None:
    fill, _ = fill_diagnostics()
    conditional, _, _ = conditional_diagnostics()
    policy, _, bootstrap = aggregate_policy()
    integrity = integrity_audit()
    objective = objective_audit()
    mtm = run_mtm()
    report = render_report(fill, conditional, policy, bootstrap, mtm, integrity)
    (OUT / "resultativity.md").write_text(report, encoding="utf-8")
    metrics = {
        "verdict": report.splitlines()[4].strip("*"),
        "integrity": integrity,
        "objective_audit": objective,
        "fill_oof": fill.to_dict(orient="records"),
        "conditional_oof": conditional.to_dict(orient="records"),
        "policy": policy.to_dict(orient="records"),
        "weekly_block_bootstrap": bootstrap.to_dict(orient="records"),
        "mtm": mtm.to_dict(orient="records"),
        "holdout_status": "BLOCKED: local data ends 2026-07-30; June/July are development only.",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8")
    package()
    print(f"report: {OUT / 'resultativity.md'}")
    print(f"zip: {ZIP_PATH}")


if __name__ == "__main__":
    main()
