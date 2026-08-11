from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet"
OUTPUT = ROOT / "artifacts/plots/v2-v3-wait-floor-comparison.png"


def main() -> None:
    data = pl.read_parquet(SOURCE).sort("entry_ts")
    conservative = data.filter(pl.col("armed_wait_seconds") >= 120)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    for frame, label, color in (
        (data, "v2: wait >=30s", "#2878d0"),
        (conservative, "v3: wait >=120s", "#149447"),
    ):
        time = frame["entry_ts"].to_numpy().astype("datetime64[ns]")
        equity = 1_000 + np.cumsum(frame["ctrader_net_pnl_usd"].to_numpy())
        axes[0].step(time, equity, where="post", label=f"{label}: ${equity[-1]-1000:+.2f}", color=color)
    axes[0].axhline(1_000, color="black", lw=0.8, alpha=0.5)
    axes[0].set_title("Exact cTrader Ask→Bid walk-forward equity")
    axes[0].set_ylabel("Bank (USD), fixed 0.01 lot")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    splits = data["split"].unique().sort().to_list()
    x = np.arange(len(splits))
    width = 0.36
    base = [float(data.filter(pl.col("split") == split)["ctrader_net_pnl_usd"].sum()) for split in splits]
    wait = [float(conservative.filter(pl.col("split") == split)["ctrader_net_pnl_usd"].sum()) for split in splits]
    axes[1].bar(x - width / 2, base, width, label="v2 wait>=30s", color="#2878d0")
    axes[1].bar(x + width / 2, wait, width, label="v3 wait>=120s", color="#149447")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x, [split.replace("test_", "") for split in splits])
    axes[1].set_ylabel("Net PnL (USD)")
    axes[1].set_title("Held-out month PnL; v3 is post-hoc sensitivity")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=160)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
