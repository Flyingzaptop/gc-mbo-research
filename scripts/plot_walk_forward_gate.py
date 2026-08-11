from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
TRADES = (
    ROOT
    / "artifacts/models/walk_forward_consensus_v1/exact_test/ctrader_trades.parquet"
)
OUTPUT = ROOT / "artifacts/plots/walk-forward-shadow-gate.png"
WINDOW = 20


def main() -> None:
    frame = pl.read_parquet(TRADES).sort("entry_ts")
    pnl = frame["ctrader_net_pnl_usd"].to_numpy()
    allowed = np.asarray(
        [
            index >= WINDOW and pnl[index - WINDOW : index].sum() > 0
            for index in range(len(pnl))
        ]
    )
    raw = 1_000.0 + np.cumsum(pnl)
    gated = 1_000.0 + np.cumsum(np.where(allowed, pnl, 0.0))
    x = np.arange(len(frame))

    fig, (axis, gate_axis) = plt.subplots(
        2,
        1,
        figsize=(12, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1]},
    )
    axis.plot(x, raw, label="All shadow candidates", color="#9ca3af", lw=1.5)
    axis.plot(x, gated, label="Trailing-20 gate", color="#087f5b", lw=2.2)
    axis.axhline(1_000.0, color="#111827", lw=0.8, alpha=0.5)
    axis.set_ylabel("Bank (USD, 0.01 lot)")
    axis.set_title(
        "Exact expanding walk-forward: causal shadow gate (continuous across folds)"
    )
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left")

    gate_axis.fill_between(
        x,
        0,
        allowed.astype(int),
        step="mid",
        color="#20c997",
        alpha=0.75,
    )
    gate_axis.set_yticks([0, 1], ["blocked", "open"])
    gate_axis.set_xlabel("Chronological shadow candidate")
    gate_axis.set_ylim(-0.1, 1.1)
    gate_axis.grid(axis="x", alpha=0.2)

    splits = frame["split"].to_numpy()
    boundaries = np.flatnonzero(splits[1:] != splits[:-1]) + 1
    starts = np.r_[0, boundaries]
    for boundary in boundaries:
        axis.axvline(boundary, color="#334155", ls="--", lw=0.8, alpha=0.6)
        gate_axis.axvline(boundary, color="#334155", ls="--", lw=0.8, alpha=0.6)
    for start in starts:
        axis.text(
            start + 2,
            axis.get_ylim()[0] + 0.04 * np.ptp(axis.get_ylim()),
            str(splits[start]).replace("test_", ""),
            fontsize=9,
            color="#334155",
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=170)
    plt.close(fig)
    print(f"wrote={OUTPUT}")


if __name__ == "__main__":
    main()
