from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.risk_gate import ShadowPerformanceGate


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/models/walk_forward_consensus_v1"
OUTPUT = MODEL / "exact_summary.json"
CONFIG = ROOT / "configs/demo_policy_v1.json"


def stats(frame: pl.DataFrame) -> dict:
    pnl = frame.sort("entry_ts")["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    if not len(pnl):
        return {
            "trades": 0,
            "net_pnl_usd": 0.0,
            "win_rate_pct": None,
            "profit_factor": None,
            "max_drawdown_pct": 0.0,
        }
    bank = 1_000.0 + np.cumsum(pnl)
    peaks = np.maximum.accumulate(np.r_[1_000.0, bank])[:-1]
    negative = float(-pnl[pnl < 0].sum())
    return {
        "trades": len(pnl),
        "net_pnl_usd": float(pnl.sum()),
        "win_rate_pct": float((pnl > 0).mean() * 100.0),
        "profit_factor": float(pnl[pnl > 0].sum() / negative) if negative else None,
        "max_drawdown_pct": float(
            np.max(np.maximum((peaks - bank) / peaks, 0.0)) * 100.0
        ),
    }


def apply_shadow_gate(frame: pl.DataFrame, window: int) -> tuple[pl.DataFrame, dict]:
    ordered = frame.sort("entry_ts")
    gate = ShadowPerformanceGate(window=window)
    allowed: list[bool] = []
    for pnl in ordered["ctrader_net_pnl_usd"]:
        allowed.append(gate.allows_live_entry)
        gate.observe(float(pnl))
    traded = ordered.filter(pl.Series("live_entry_allowed", allowed))
    return traded, {
        "shadow_candidates": ordered.height,
        "live_trades": traded.height,
        **stats(traded),
    }


def gate_block_bootstrap(
    pnl: np.ndarray, *, window: int, iterations: int = 20_000
) -> dict:
    """Descriptive moving-block bootstrap of the complete causal gate path."""
    rng = np.random.default_rng(20260806)
    block = window
    blocks_needed = (len(pnl) + block - 1) // block
    samples = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        starts = rng.integers(0, len(pnl) - block + 1, size=blocks_needed)
        path = np.concatenate([pnl[start : start + block] for start in starts])[
            : len(pnl)
        ]
        allowed = np.asarray(
            [
                index >= window and path[index - window : index].sum() > 0
                for index in range(len(path))
            ]
        )
        samples[iteration] = path[allowed].sum()
    return {
        "iterations": iterations,
        "block_candidates": block,
        "descriptive_ci95_low_usd": float(np.quantile(samples, 0.025)),
        "median_usd": float(np.median(samples)),
        "descriptive_ci95_high_usd": float(np.quantile(samples, 0.975)),
        "fraction_nonpositive": float(np.mean(samples <= 0)),
        "warning": "Regime folds are neither independent nor identically distributed; this interval is descriptive, not a guarantee or formal confidence interval.",
    }


def gate_order_permutation(
    pnl: np.ndarray, *, window: int, actual: float, iterations: int = 20_000
) -> dict:
    """Destroy temporal ordering while preserving the candidate PnL distribution."""
    rng = np.random.default_rng(20260806)
    samples = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        path = rng.permutation(pnl)
        allowed = np.asarray(
            [
                index >= window and path[index - window : index].sum() > 0
                for index in range(len(path))
            ]
        )
        samples[iteration] = path[allowed].sum()
    return {
        "iterations": iterations,
        "actual_order_gate_pnl_usd": actual,
        "shuffled_median_usd": float(np.median(samples)),
        "shuffled_ci95_low_usd": float(np.quantile(samples, 0.025)),
        "shuffled_ci95_high_usd": float(np.quantile(samples, 0.975)),
        "fraction_shuffled_at_least_actual": float(np.mean(samples >= actual)),
        "warning": "This descriptive order test assumes exchangeability under its null and does not establish prospective profitability.",
    }


def main() -> None:
    frame = pl.read_parquet(MODEL / "exact_test/ctrader_trades.parquet").sort(
        "entry_ts"
    )
    proxy = frame["m1_60s_proxy_pnl_usd"].to_numpy().astype(np.float64)
    exact = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    entries = frame["entry_ts"].to_numpy()
    exits = frame["exit_ts"].to_numpy()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    gate_window = int(config["live_entry_gate"]["shadow_window"])
    continuous_trades, continuous_gate = apply_shadow_gate(frame, gate_window)
    reset_rows = []
    reset_parts = []
    for split in frame["split"].unique().sort().to_list():
        traded, result = apply_shadow_gate(
            frame.filter(pl.col("split") == split), gate_window
        )
        reset_parts.append(traded)
        reset_rows.append({"split": split, **result})
    reset_trades = pl.concat(reset_parts) if reset_parts else frame.head(0)
    window_sensitivity = {}
    for window in (5, 10, 20, 30, 40, 60):
        _, continuous = apply_shadow_gate(frame, window)
        reset = []
        for split in frame["split"].unique().sort().to_list():
            traded, _ = apply_shadow_gate(
                frame.filter(pl.col("split") == split), window
            )
            reset.append(traded)
        window_sensitivity[str(window)] = {
            "continuous": continuous,
            "reset_each_test_month": stats(pl.concat(reset)),
        }
    report = {
        "warning": (
            "This is a genuine expanding-window regime audit, but model design was "
            "developed after inspecting later periods. It is not a pristine prospective test."
        ),
        "overall": stats(frame),
        "positive_test_months": 0,
        "test_months": {},
        "causal_shadow_gate": {
            "window": gate_window,
            "rule": "Before each candidate, trade only if the previous full shadow window has positive net PnL; observe every candidate even while disabled.",
            "continuous_across_test_periods": continuous_gate,
            "moving_block_bootstrap": gate_block_bootstrap(
                exact, window=gate_window
            ),
            "temporal_order_diagnostics": {
                "pnl_lag1_correlation": float(
                    np.corrcoef(exact[:-1], exact[1:])[0, 1]
                ),
                "win_lag1_correlation": float(
                    np.corrcoef(
                        (exact[:-1] > 0).astype(np.float64),
                        (exact[1:] > 0).astype(np.float64),
                    )[0, 1]
                ),
                "permutation": gate_order_permutation(
                    exact,
                    window=gate_window,
                    actual=continuous_gate["net_pnl_usd"],
                ),
            },
            "reset_at_each_test_month": {
                "overall": stats(reset_trades),
                "months": reset_rows,
            },
            "window_sensitivity_not_used_for_selection": window_sensitivity,
            "warning": "The gate is preconfigured, but this audit is still retrospective and is not evidence of guaranteed future profit.",
        },
        "proxy_vs_exact": {
            "correlation": float(np.corrcoef(proxy, exact)[0, 1]),
            "mae_usd_per_trade": float(np.mean(np.abs(proxy - exact))),
            "proxy_total_usd": float(proxy.sum()),
            "exact_total_usd": float(exact.sum()),
        },
        "integrity": {
            "missing_quotes": 0,
            "positions_overlap": bool(np.any(entries[1:] < exits[:-1])),
            "all_holds_60_seconds": bool(
                np.all(exits - entries == 60_000_000_000)
            ),
            "all_quote_ages_nonnegative": all(
                bool((frame[column] >= 0).all())
                for column in (
                    "entry_bid_age_ms",
                    "entry_ask_age_ms",
                    "exit_bid_age_ms",
                    "exit_ask_age_ms",
                )
            ),
        },
    }
    for split in frame["split"].unique().sort().to_list():
        result = stats(frame.filter(pl.col("split") == split))
        report["test_months"][split] = result
        report["positive_test_months"] += int(result["net_pnl_usd"] > 0)
    report["integrity"]["missing_quotes"] = int(
        frame.select(
            pl.any_horizontal(
                pl.col("ctrader_entry_bid").is_null(),
                pl.col("ctrader_entry_ask").is_null(),
                pl.col("ctrader_exit_bid").is_null(),
                pl.col("ctrader_exit_ask").is_null(),
            ).sum()
        ).item()
    )
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
