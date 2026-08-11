from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts" / "reports" / "mbo_rule_discovery"
INPUT = REPORTS / "opening_drive_surface_asof_50ms_ledger.parquet"
CONFIG_ID = "min0_a50_t30_xg10"
ENTRY_SPREAD_GUARD_TICKS = 10.0
SEED = 20_260_810
BOOTSTRAPS = 200_000


def profit_factor(pnl: np.ndarray) -> float | None:
    gains = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    return gains / losses if losses > 0 else None


def max_drawdown(pnl: np.ndarray) -> float:
    equity = np.r_[0.0, np.cumsum(pnl)]
    return float(np.max(np.maximum.accumulate(equity) - equity))


def basic_metrics(frame: pl.DataFrame) -> dict:
    pnl = frame["net_pnl_usd"].to_numpy()
    monthly = frame.group_by("month").agg(pl.col("net_pnl_usd").sum().alias("pnl"))
    return {
        "trades": len(pnl),
        "total_pnl_usd": float(pnl.sum()),
        "mean_pnl_usd": float(pnl.mean()),
        "median_pnl_usd": float(np.median(pnl)),
        "win_rate": float(np.mean(pnl > 0)),
        "profit_factor": profit_factor(pnl),
        "max_trade_equity_drawdown_usd": max_drawdown(pnl),
        "worst_trade_usd": float(pnl.min()),
        "best_trade_usd": float(pnl.max()),
        "positive_months": int((monthly["pnl"] > 0).sum()),
        "months_traded": monthly.height,
        "median_duration_seconds": float(frame["duration_seconds"].median()),
        "maximum_duration_seconds": float(frame["duration_seconds"].max()),
        "median_entry_spread_ticks": float(frame["entry_spread_ticks"].median()),
        "maximum_entry_spread_ticks": float(frame["entry_spread_ticks"].max()),
        "median_exit_spread_ticks": float(frame["exit_spread_ticks"].median()),
        "maximum_exit_spread_ticks": float(frame["exit_spread_ticks"].max()),
        "median_entry_bbo_age_ms": float(frame["entry_bbo_age_ms"].median()),
        "maximum_entry_bbo_age_ms": float(frame["entry_bbo_age_ms"].max()),
        "median_exit_bbo_age_ms": float(frame["exit_bbo_age_ms"].median()),
        "maximum_exit_bbo_age_ms": float(frame["exit_bbo_age_ms"].max()),
        "exit_reasons": {
            row["exit_reason"]: row["len"]
            for row in frame.group_by("exit_reason").len().sort("exit_reason").to_dicts()
        },
    }


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> dict:
    draws = rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "mean_95pct_ci_usd": [float(low), float(high)],
        "bootstrap_probability_mean_positive": float(np.mean(draws > 0)),
    }


def counter_direction_pnl(frame: pl.DataFrame) -> np.ndarray:
    direction = -frame["direction"].to_numpy()
    entry_bid = frame["entry_bid_px"].to_numpy() / 1e9
    entry_ask = frame["entry_ask_px"].to_numpy() / 1e9
    exit_bid = frame["exit_bid_px"].to_numpy() / 1e9
    exit_ask = frame["exit_ask_px"].to_numpy() / 1e9
    entry = np.where(direction > 0, entry_ask, entry_bid)
    exit_price = np.where(direction > 0, exit_bid, exit_ask)
    return direction * (exit_price - entry) - 0.50


def direction_randomization(frame: pl.DataFrame, rng: np.random.Generator) -> dict:
    actual = frame["net_pnl_usd"].to_numpy()
    counter = counter_direction_pnl(frame)
    observed = float(actual.sum())
    totals = np.empty(BOOTSTRAPS, dtype=np.float64)
    # Chunking keeps the null test comfortably below a few hundred MB.
    for start in range(0, BOOTSTRAPS, 10_000):
        size = min(10_000, BOOTSTRAPS - start)
        choose_actual = rng.integers(0, 2, size=(size, len(actual)), dtype=np.int8)
        totals[start : start + size] = np.where(choose_actual, actual, counter).sum(axis=1)
    return {
        "observed_total_pnl_usd": observed,
        "counter_direction_total_pnl_usd": float(counter.sum()),
        "random_direction_expected_total_pnl_usd": float(totals.mean()),
        "random_direction_95pct_interval_usd": [
            float(np.quantile(totals, 0.025)),
            float(np.quantile(totals, 0.975)),
        ],
        "one_sided_randomization_p_value": float(
            (np.count_nonzero(totals >= observed) + 1) / (BOOTSTRAPS + 1)
        ),
    }


def inference(frame: pl.DataFrame, rng: np.random.Generator) -> dict:
    pnl = frame["net_pnl_usd"].to_numpy()
    monthly = (
        frame.group_by("month")
        .agg(pl.col("net_pnl_usd").sum().alias("pnl"))
        .sort("month")["pnl"]
        .to_numpy()
    )
    ttest = stats.ttest_1samp(pnl, popmean=0.0, alternative="greater")
    sign = stats.binomtest(int(np.count_nonzero(pnl > 0)), len(pnl), 0.5, alternative="greater")
    return {
        "trade_bootstrap": bootstrap_ci(pnl, rng),
        "month_bootstrap": bootstrap_ci(monthly, rng),
        "one_sided_t_test_p_value": float(ttest.pvalue),
        "one_sided_sign_test_p_value": float(sign.pvalue),
        "warning": "Exploratory p-values; they do not correct for the large prior strategy search.",
    }


def concentration(frame: pl.DataFrame) -> dict:
    pnl = frame["net_pnl_usd"].to_numpy()
    monthly = (
        frame.group_by("month")
        .agg(pl.col("net_pnl_usd").sum().alias("pnl"))
        .sort("month")
    )
    month_values = monthly["pnl"].to_numpy()
    total = float(pnl.sum())
    return {
        "total_without_best_trade_usd": float(total - pnl.max()),
        "total_without_two_best_trades_usd": float(total - np.sort(pnl)[-2:].sum()),
        "best_trade_share_of_total": float(pnl.max() / total) if total else None,
        "leave_one_month_out_min_total_usd": float(total - month_values.max()),
        "leave_one_month_out_max_total_usd": float(total - month_values.min()),
        "largest_positive_month_share_of_total": (
            float(month_values.max() / total) if total else None
        ),
    }


def cost_stress(frame: pl.DataFrame) -> list[dict]:
    rows = []
    base = frame["net_pnl_usd"].to_numpy()
    for extra_round_trip in (0.0, 0.25, 0.50, 1.00, 2.00):
        pnl = base - extra_round_trip
        rows.append(
            {
                "extra_round_trip_cost_usd": extra_round_trip,
                "trades": len(pnl),
                "total_pnl_usd": float(pnl.sum()),
                "mean_pnl_usd": float(pnl.mean()),
                "profit_factor": profit_factor(pnl),
            }
        )
    return rows


def surface_robustness(ledger: pl.DataFrame) -> dict:
    guarded = ledger.filter(pl.col("entry_spread_ticks") <= ENTRY_SPREAD_GUARD_TICKS)
    grouped = guarded.group_by(["config_id", "split"]).agg(
        pl.len().alias("trades"),
        pl.col("net_pnl_usd").sum().alias("pnl"),
        pl.col("net_pnl_usd")
        .filter(pl.col("net_pnl_usd") > 0)
        .sum()
        .alias("gains"),
        (-pl.col("net_pnl_usd").filter(pl.col("net_pnl_usd") < 0).sum()).alias("losses"),
    ).with_columns(
        pl.when(pl.col("losses") > 0)
        .then(pl.col("gains") / pl.col("losses"))
        .otherwise(None)
        .alias("profit_factor")
    )
    monthly = guarded.group_by(["config_id", "month"]).agg(
        pl.col("net_pnl_usd").sum().alias("month_pnl")
    )
    positive_train_months = (
        monthly.filter(pl.col("month") <= 202605)
        .group_by("config_id")
        .agg((pl.col("month_pnl") > 0).sum().alias("positive_train_months"))
    )
    wide = (
        grouped.pivot(on="split", index="config_id", values=["trades", "pnl", "profit_factor"])
        .join(positive_train_months, on="config_id")
        .sort("config_id")
    )
    qualified = wide.filter(
        (pl.col("pnl_train") > 0)
        & (pl.col("profit_factor_train") > 1)
        & (pl.col("positive_train_months") >= 6)
    )

    # Parameter combinations are highly correlated because they trade the same days.
    matrix = (
        guarded.pivot(
            on="config_id",
            index=["month", "trade_id"],
            values="net_pnl_usd",
            aggregate_function="first",
        )
        .drop(["month", "trade_id"])
        .to_numpy()
    )
    corr = np.corrcoef(matrix, rowvar=False)
    upper = corr[np.triu_indices_from(corr, k=1)]
    return {
        "configs": wide.height,
        "train_qualified_configs": qualified.height,
        "qualified_positive_in_validation": int((qualified["pnl_validation"] > 0).sum()),
        "qualified_positive_in_test": int((qualified["pnl_test"] > 0).sum()),
        "qualified_positive_in_both": int(
            ((qualified["pnl_validation"] > 0) & (qualified["pnl_test"] > 0)).sum()
        ),
        "median_pairwise_config_pnl_correlation": float(np.nanmedian(upper)),
        "minimum_pairwise_config_pnl_correlation": float(np.nanmin(upper)),
        "warning": "Configurations share entry days and are not independent confirmations.",
    }


def main() -> None:
    ledger = pl.read_parquet(INPUT).sort(["entry_event_ts", "config_id"])
    selected = ledger.filter(
        (pl.col("config_id") == CONFIG_ID)
        & (pl.col("entry_spread_ticks") <= ENTRY_SPREAD_GUARD_TICKS)
    ).sort("entry_event_ts")
    if selected.height == 0:
        raise RuntimeError("canonical strategy selection is empty")

    rng = np.random.default_rng(SEED)
    report = {
        "strategy": {
            "config_id": CONFIG_ID,
            "entry_spread_guard_ticks": ENTRY_SPREAD_GUARD_TICKS,
            "selection_note": "Central point of the precomputed profitable neighborhood; not the ex-post maximum.",
        },
        "splits": {
            split: basic_metrics(selected.filter(pl.col("split") == split))
            for split in ("train", "validation", "test")
        },
        "all": basic_metrics(selected),
        "train_inference": inference(selected.filter(pl.col("split") == "train"), rng),
        "all_direction_randomization": direction_randomization(selected, rng),
        "all_concentration": concentration(selected),
        "cost_stress": {
            split: cost_stress(selected.filter(pl.col("split") == split))
            for split in ("train", "validation", "test",)
        },
        "surface_robustness": surface_robustness(ledger),
    }

    clean = selected.with_columns(
        pl.from_epoch("entry_event_ts", time_unit="ns").alias("entry_time_utc"),
        pl.from_epoch("exit_event_ts", time_unit="ns").alias("exit_time_utc"),
    )
    clean.write_parquet(REPORTS / "opening_drive_frozen_candidate_ledger.parquet", compression="zstd")
    clean.write_csv(REPORTS / "opening_drive_frozen_candidate_ledger.csv")
    monthly = clean.group_by(["month", "split"]).agg(
        pl.len().alias("trades"),
        pl.col("net_pnl_usd").sum().alias("pnl_usd"),
        pl.col("net_pnl_usd").mean().alias("mean_pnl_usd"),
        pl.col("net_pnl_usd").min().alias("worst_trade_usd"),
        pl.col("net_pnl_usd").max().alias("best_trade_usd"),
    ).sort("month")
    monthly.write_csv(REPORTS / "opening_drive_frozen_candidate_monthly.csv")
    (REPORTS / "opening_drive_frozen_candidate_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
