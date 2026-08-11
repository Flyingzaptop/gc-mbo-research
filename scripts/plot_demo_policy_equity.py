from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
TRADES = ROOT / "artifacts/models/high_confidence_v1/exit_60s/ctrader_trades.parquet"
OUTPUT = ROOT / "artifacts/plots/demo-policy-equity-60s.png"


def main() -> None:
    trades = pl.read_parquet(TRADES).sort("entry_ts")
    times = trades["entry_ts"].to_numpy().astype("datetime64[ns]")
    pnl = trades["ctrader_net_pnl_usd"].to_numpy()
    bank = 1_000.0 + np.cumsum(pnl)
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    ax.step(times, bank, where="post", linewidth=2, color="#2767b1")
    ax.scatter(times, bank, c=np.where(pnl > 0, "#17844b", "#c73737"), s=40, zorder=3)
    ax.axhline(1_000.0, color="black", linewidth=0.8, alpha=0.6)
    for instant, label in (("2026-06-16", "June confirmation"), ("2026-07-01", "July test")):
        ax.axvline(np.datetime64(instant), color="#777777", linestyle="--", linewidth=1)
        ax.text(np.datetime64(instant), bank.min() - 0.5, label, rotation=90, va="top", ha="right")
    ax.set_title(
        "Demo policy: XGBoost + 3/3 LSTM, 60s exit, real BBO + exact "
        f"cTrader commission | PnL USD {pnl.sum():+.2f}"
    )
    ax.set_ylabel("Bank (USD)")
    ax.set_xlabel("Entry time (UTC)")
    ax.grid(alpha=0.22)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d", tz=mdates.UTC))
    fig.savefig(OUTPUT, dpi=170)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
