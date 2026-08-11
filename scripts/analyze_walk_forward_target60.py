from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/models/walk_forward_consensus_v1"
MODEL = ROOT / "artifacts/models/walk_forward_consensus_60s_v1"
OUTPUT = MODEL / "execution_estimate.json"
KEYS = ["entry_ts", "direction"]
PNL = "m1_60s_proxy_pnl_usd"
EXACT = "ctrader_net_pnl_usd"
ITERATIONS = 50_000
GATE_WINDOW = 20


def gated_reset(frame: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for split in frame["split"].unique().sort().to_list():
        month = frame.filter(pl.col("split") == split).sort("entry_ts")
        pnl = month[PNL].to_numpy()
        allowed = [
            index >= GATE_WINDOW
            and pnl[index - GATE_WINDOW : index].sum() > 0
            for index in range(len(pnl))
        ]
        parts.append(month.filter(pl.Series("allowed", allowed)))
    return pl.concat(parts) if parts else frame.head(0)


def estimate(
    frame: pl.DataFrame, exact_reference: pl.DataFrame, residual: np.ndarray, seed: int
) -> dict:
    joined = frame.join(
        exact_reference.select(KEYS + [EXACT]), on=KEYS, how="left"
    )
    known = joined.filter(pl.col(EXACT).is_not_null())
    unknown = joined.filter(pl.col(EXACT).is_null())
    known_total = float(known[EXACT].sum())
    unknown_proxy = float(unknown[PNL].sum())
    rng = np.random.default_rng(seed)
    if unknown.height:
        sampled = rng.choice(
            residual,
            size=(ITERATIONS, unknown.height),
            replace=True,
        ).sum(axis=1)
        samples = known_total + unknown_proxy + sampled
    else:
        samples = np.repeat(known_total, ITERATIONS)
    return {
        "trades": frame.height,
        "proxy_pnl_usd": float(frame[PNL].sum()),
        "exact_known_trades": known.height,
        "exact_unknown_trades": unknown.height,
        "known_exact_pnl_usd": known_total,
        "estimated_exact_mean_usd": float(samples.mean()),
        "execution_residual_bootstrap_ci95_low_usd": float(
            np.quantile(samples, 0.025)
        ),
        "execution_residual_bootstrap_ci95_high_usd": float(
            np.quantile(samples, 0.975)
        ),
        "fraction_estimated_nonpositive": float(np.mean(samples <= 0)),
    }


def main() -> None:
    exact_reference = pl.read_parquet(
        BASE / "exact_test/ctrader_trades.parquet"
    ).sort("entry_ts")
    candidate = pl.read_parquet(MODEL / "test_selected_trades.parquet").sort(
        "entry_ts"
    )
    residual = (
        exact_reference[EXACT] - exact_reference[PNL]
    ).to_numpy()
    overlap = candidate.join(
        exact_reference.select(KEYS + [EXACT]), on=KEYS, how="inner"
    )
    report = {
        "warning": (
            "Only overlapping entries are exact. Unknown entries are estimated by "
            "resampling proxy-to-exact residuals from the 238-trade 120s-target "
            "walk-forward. This quantifies execution-repricing uncertainty only; "
            "it does not quantify model/regime uncertainty and is not a substitute "
            "for exact BID/ASK retrieval."
        ),
        "reference_residual": {
            "trades": len(residual),
            "mean_usd": float(residual.mean()),
            "median_usd": float(np.median(residual)),
        },
        "overlap": {
            "trades": overlap.height,
            "proxy_pnl_usd": float(overlap[PNL].sum()),
            "exact_pnl_usd": float(overlap[EXACT].sum()),
            "correlation": float(
                overlap.select(pl.corr(PNL, EXACT)).item()
            ),
        },
        "all_candidates": estimate(candidate, exact_reference, residual, 20260806),
        "test_months": {},
        "trailing20_gate_reset_each_month": estimate(
            gated_reset(candidate), exact_reference, residual, 20260807
        ),
    }
    for offset, split in enumerate(
        candidate["split"].unique().sort().to_list(), start=1
    ):
        report["test_months"][split] = estimate(
            candidate.filter(pl.col("split") == split),
            exact_reference,
            residual,
            20260810 + offset,
        )
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
