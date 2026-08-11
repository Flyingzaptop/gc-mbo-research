from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "mbo_rule_discovery"
DISCOVERY_MONTHS = (202510, 202511, 202512)
CONFIRMATION_MONTHS = (202601, 202602, 202603, 202604, 202605)
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def profit_factor(values: np.ndarray) -> float | None:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    return positive / negative if negative > 0 else None


def load_train() -> pl.DataFrame:
    paths = [FEATURES / f"l3_rules_{month}.snapshots.parquet" for month in (*DISCOVERY_MONTHS, *CONFIRMATION_MONTHS)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing snapshots: {missing}")
    return pl.concat([pl.read_parquet(path) for path in paths], how="vertical_relaxed")


def baseline_table(frame: pl.DataFrame, outcomes: list[str]) -> pl.DataFrame:
    rows = []
    for candidate_type in sorted(frame["candidate_type"].unique().to_list()):
        typed = frame.filter(pl.col("candidate_type") == candidate_type)
        for outcome in outcomes:
            for month in (*DISCOVERY_MONTHS, *CONFIRMATION_MONTHS):
                values = typed.filter(pl.col("month") == month)[outcome].drop_nulls().to_numpy()
                values = values[np.isfinite(values)]
                if not len(values):
                    continue
                rows.append(
                    {
                        "candidate_type": candidate_type,
                        "outcome": outcome,
                        "month": month,
                        "trades": len(values),
                        "mean_net_usd": float(values.mean()),
                        "profit_factor": profit_factor(values),
                        "win_rate": float(np.mean(values > 0)),
                    }
                )
    return pl.DataFrame(rows)


def scan(frame: pl.DataFrame, features: list[str], outcomes: list[str]) -> pl.DataFrame:
    month = frame["month"].to_numpy()
    kind = frame["candidate_type"].to_numpy()
    rows = []
    for candidate_type in sorted(set(kind)):
        discovery_type = np.isin(month, DISCOVERY_MONTHS) & (kind == candidate_type)
        confirmation_type = np.isin(month, CONFIRMATION_MONTHS) & (kind == candidate_type)
        if discovery_type.sum() < 100:
            continue
        for feature in features:
            values = frame[feature].to_numpy()
            finite_discovery = discovery_type & np.isfinite(values)
            if finite_discovery.sum() < 100:
                continue
            thresholds = np.unique(np.quantile(values[finite_discovery], QUANTILES))
            for threshold in thresholds:
                for operator in ("le", "ge"):
                    condition = values <= threshold if operator == "le" else values >= threshold
                    for outcome in outcomes:
                        pnl = frame[outcome].to_numpy()
                        discovery = finite_discovery & condition & np.isfinite(pnl)
                        confirmation = confirmation_type & condition & np.isfinite(values) & np.isfinite(pnl)
                        if discovery.sum() < 80 or confirmation.sum() < 100:
                            continue
                        discovery_values = pnl[discovery]
                        confirmation_values = pnl[confirmation]
                        monthly_means = []
                        for confirmation_month in CONFIRMATION_MONTHS:
                            mask = confirmation & (month == confirmation_month)
                            monthly_means.append(float(pnl[mask].mean()) if mask.any() else None)
                        rows.append(
                            {
                                "candidate_type": candidate_type,
                                "feature": feature,
                                "operator": operator,
                                "threshold": float(threshold),
                                "outcome": outcome,
                                "discovery_n": int(discovery.sum()),
                                "discovery_mean": float(discovery_values.mean()),
                                "discovery_profit_factor": profit_factor(discovery_values),
                                "confirmation_n": int(confirmation.sum()),
                                "confirmation_mean": float(confirmation_values.mean()),
                                "confirmation_profit_factor": profit_factor(confirmation_values),
                                "confirmation_positive_months": sum(
                                    value is not None and value > 0 for value in monthly_means
                                ),
                                "confirmation_monthly_means": monthly_means,
                            }
                        )
    return pl.DataFrame(rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = load_train()
    features = [name for name in frame.columns if name.startswith(("support_", "resistance_"))]
    outcomes = [name for name in frame.columns if name.startswith("barrier_net_")]
    baseline = baseline_table(frame, outcomes)
    baseline.write_parquet(OUTPUT / "l3_barrier_baselines.parquet", compression="zstd")
    edges = scan(frame, features, outcomes)
    edges = edges.sort(
        ["candidate_type", "outcome", "discovery_mean"], descending=[False, False, True]
    )
    edges.write_parquet(OUTPUT / "l3_univariate_edge_scan.parquet", compression="zstd")

    robust = edges.filter(
        (pl.col("discovery_mean") > 0)
        & (pl.col("confirmation_mean") > 0)
        & (pl.col("confirmation_positive_months") >= 4)
    ).sort("confirmation_mean", descending=True)
    robust.with_columns(
        pl.col("confirmation_monthly_means")
        .map_elements(lambda value: json.dumps(value), return_dtype=pl.String)
        .alias("confirmation_monthly_means")
    ).write_csv(OUTPUT / "l3_robust_univariate_rules.csv")
    summary = {
        "rows": frame.height,
        "features_scanned": len(features),
        "barrier_outcomes": outcomes,
        "hypotheses_tested": edges.height,
        "robust_rules": robust.height,
        "warning": "The scan is hypothesis generation; only June validation may confirm a frozen rule.",
    }
    (OUTPUT / "l3_edge_scan_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    if robust.height:
        print(robust.head(20), flush=True)


if __name__ == "__main__":
    main()
