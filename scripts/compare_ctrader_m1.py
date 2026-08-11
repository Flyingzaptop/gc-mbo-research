from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from gc_mbo.binary import load_cadence, unpack_symbol


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
CTRADER = ROOT / "artifacts" / "ctrader" / "xauusd_m1_2025-08-05_2026-08-05.parquet"
OUTPUT = ROOT / "artifacts" / "ctrader" / "gc_vs_xauusd_m1_comparison.parquet"
REPORT = ROOT / "artifacts" / "ctrader" / "gc_vs_xauusd_m1_report.json"
PRICE_SCALE = 1e9


def aggregate_file(path: Path) -> pl.DataFrame:
    cadence = load_cadence(path)
    valid = (
        (cadence["book_valid"] == 1)
        & (cadence["bid_px"] > 0)
        & (cadence["ask_px"] > cadence["bid_px"])
    )
    cadence = cadence[valid]
    minute = cadence["ts"] // 60_000_000_000
    starts = np.r_[0, np.flatnonzero(minute[1:] != minute[:-1]) + 1]
    ends = np.r_[starts[1:] - 1, len(minute) - 1]
    bid = cadence["bid_px"].astype(np.float64) / PRICE_SCALE
    ask = cadence["ask_px"].astype(np.float64) / PRICE_SCALE
    mid = (bid + ask) / 2.0
    symbol_codes = cadence["symbol"][starts]
    names = {int(code): unpack_symbol(int(code)) for code in np.unique(symbol_codes)}

    data: dict[str, object] = {
        "minute_utc": minute[starts].astype(np.int64),
        "contract": [names[int(code)] for code in symbol_codes],
    }
    for name, values in (("bid", bid), ("ask", ask), ("mid", mid)):
        data[f"{name}_open"] = values[starts]
        data[f"{name}_high"] = np.maximum.reduceat(values, starts)
        data[f"{name}_low"] = np.minimum.reduceat(values, starts)
        data[f"{name}_close"] = values[ends]
    return pl.DataFrame(data)


def correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def finite(value: float | None) -> float | None:
    return None if value is None or not np.isfinite(value) else float(value)


def main() -> None:
    frames = []
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        frame = aggregate_file(path)
        frames.append(frame)
        print(f"Aggregated {path.name}: {frame.height:,} M1 rows")
    databento = pl.concat(frames).unique("minute_utc", keep="last").sort("minute_utc")
    ctrader = pl.read_parquet(CTRADER).drop("symbol")
    joined = databento.join(ctrader, on="minute_utc", how="inner").sort("minute_utc")
    joined = joined.with_columns(
        (pl.col("minute_utc") // 1440).alias("utc_day"),
        (pl.col("bid_close") - pl.col("close")).alias("raw_close_basis"),
    )
    daily_basis = joined.group_by("utc_day").agg(
        pl.col("raw_close_basis").median().alias("daily_basis")
    )
    joined = joined.join(daily_basis, on="utc_day", how="left")
    for side in ("bid", "mid", "ask"):
        for field in ("open", "high", "low", "close"):
            joined = joined.with_columns(
                (
                    pl.col(f"{side}_{field}")
                    - pl.col("daily_basis")
                    - pl.col(field)
                ).alias(f"{side}_{field}_error_adjusted")
            )
    joined.write_parquet(OUTPUT, compression="zstd")

    minute = joined["minute_utc"].to_numpy()
    contract = joined["contract"].to_numpy()
    db_close = joined["bid_close"].to_numpy()
    ct_close = joined["close"].to_numpy()
    consecutive = (np.diff(minute) == 1) & (contract[1:] == contract[:-1])
    db_change = np.diff(db_close)[consecutive]
    ct_change = np.diff(ct_close)[consecutive]
    nonflat = (db_change != 0) & (ct_change != 0)

    offset_correlations: dict[str, float | None] = {}
    db_returns = pl.DataFrame(
        {
            "minute_utc": minute[1:][consecutive],
            "db_change": db_change,
        }
    )
    ct_returns = pl.DataFrame(
        {
            "minute_utc": minute[1:][consecutive],
            "ct_change": ct_change,
        }
    )
    for offset in range(-2, 3):
        aligned = db_returns.join(
            ct_returns.with_columns((pl.col("minute_utc") + offset).alias("minute_utc")),
            on="minute_utc",
            how="inner",
        )
        offset_correlations[str(offset)] = finite(
            correlation(aligned["db_change"].to_numpy(), aligned["ct_change"].to_numpy())
        )

    error_metrics = {}
    for field in ("open", "high", "low", "close"):
        values = joined[f"bid_{field}_error_adjusted"].to_numpy()
        error_metrics[field] = {
            "mae_usd": float(np.mean(np.abs(values))),
            "p95_abs_usd": float(np.quantile(np.abs(values), 0.95)),
            "within_0_10_pct": float(np.mean(np.abs(values) <= 0.10) * 100),
            "within_0_50_pct": float(np.mean(np.abs(values) <= 0.50) * 100),
        }

    per_contract = []
    for name in sorted(set(contract)):
        subset = joined.filter(pl.col("contract") == name)
        per_contract.append(
            {
                "contract": str(name),
                "matched_minutes": subset.height,
                "median_raw_basis_usd": float(subset["raw_close_basis"].median()),
                "adjusted_close_mae_usd": float(
                    subset["bid_close_error_adjusted"].abs().mean()
                ),
            }
        )

    report = {
        "ctrader_bars": ctrader.height,
        "databento_minutes": databento.height,
        "matched_minutes": joined.height,
        "first_matched_minute_utc": int(minute[0]),
        "last_matched_minute_utc": int(minute[-1]),
        "minute_change_pairs": int(len(db_change)),
        "minute_change_correlation": finite(correlation(db_change, ct_change)),
        "direction_agreement_nonflat_pct": float(
            np.mean(np.sign(db_change[nonflat]) == np.sign(ct_change[nonflat])) * 100
        ),
        "minute_change_mae_usd": float(np.mean(np.abs(db_change - ct_change))),
        "return_correlation_by_ctrader_minute_offset": offset_correlations,
        "daily_basis_adjusted_bid_ohlc": error_metrics,
        "per_contract": per_contract,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
