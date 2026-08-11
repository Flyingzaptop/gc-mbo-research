from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/plots/overnight-summary.png"
V2 = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet"
V3 = ROOT / "artifacts/models/wait120_vote8_v1/walk_forward_exact_trades.parquet"
TCN = ROOT / "artifacts/models/tcn_diversity_veto_v1"


def load(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path).sort("entry_ts")


def gate(frame: pl.DataFrame, window: int = 20) -> pl.DataFrame:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy()
    allowed = [
        index >= window and pnl[index - window : index].sum() > 0
        for index in range(len(pnl))
    ]
    return frame.filter(pl.Series("allowed", allowed))


def equity(ax, frame: pl.DataFrame, label: str, color: str) -> None:
    ts = frame["entry_ts"].to_numpy().astype("datetime64[ns]")
    pnl = frame["ctrader_net_pnl_usd"].to_numpy()
    ax.step(ts, np.cumsum(pnl), where="post", label=label, color=color, linewidth=2)


def monthly(frame: pl.DataFrame) -> dict[str, float]:
    values = {}
    for split, part in frame.partition_by("split", as_dict=True).items():
        key = split[0] if isinstance(split, tuple) else split
        values[str(key)] = float(part["ctrader_net_pnl_usd"].sum())
    return values


def main() -> None:
    v2 = load(V2)
    v2_gate = gate(v2)
    v3 = load(V3)
    tcn = pl.concat(
        [
            load(TCN / f"test_{month}/exact_trades.parquet")
            for month in (202602, 202604, 202606)
        ]
    ).sort("entry_ts")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    fig.suptitle("GC MBO → cTrader XAUUSD: overnight exact-BBO audit", fontsize=16)

    ax = axes[0, 0]
    equity(ax, v2, "v2 8/8 raw", "#2563eb")
    equity(ax, v2_gate, "v2 trailing-20 gate", "#16a34a")
    equity(ax, v3, "v3 wait≥120s raw", "#7c3aed")
    equity(ax, tcn, "TCN veto diagnostic", "#ea580c")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Early expanding walk-forward cumulative net PnL")
    ax.set_ylabel("Net PnL, USD (0.01 lot)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    months = ["test_202602", "test_202604", "test_202606"]
    labels = ["Feb", "Apr", "Jun"]
    series = [
        ("v2 raw", monthly(v2), "#2563eb"),
        ("v2 gate", monthly(v2_gate), "#16a34a"),
        ("v3 wait120", monthly(v3), "#7c3aed"),
        ("TCN veto", monthly(tcn), "#ea580c"),
    ]
    x = np.arange(len(months))
    width = 0.19
    for offset, (name, values, color) in enumerate(series):
        bars = ax.bar(
            x + (offset - 1.5) * width,
            [values.get(month, 0.0) for month in months],
            width,
            label=name,
            color=color,
        )
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_title("Early exact net PnL by unseen test month")
    ax.set_ylabel("USD")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    current_names = ["v1\n3/3", "v2\n8/8", "v3\n8/8 wait120"]
    current_pnl = [35.1260035, 25.94003125, 15.51623525]
    current_trades = [14, 11, 5]
    bars = ax.bar(current_names, current_pnl, color=["#64748b", "#2563eb", "#7c3aed"])
    for bar, pnl, trades in zip(bars, current_pnl, current_trades):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.7,
            f"${pnl:.2f}\n{trades} signals",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, 42)
    ax.set_ylabel("Raw shadow signal PnL, USD")
    ax.set_title("Current June/July exact BBO (gate-permitted trades: 0)")

    stress = json.loads(
        (ROOT / "artifacts/reports/candidate_slippage_stress.json").read_text(
            encoding="utf-8"
        )
    )
    ax = axes[1, 1]
    costs = np.array([0.0, 0.10, 0.25, 0.50, 1.00, 2.00])
    for key, label, color in (
        ("v2_walk_forward_raw_shadow", "v2 raw", "#2563eb"),
        (
            "v2_walk_forward_frozen_base_cost_gate_selection",
            "v2 frozen gate selection",
            "#16a34a",
        ),
        ("v3_walk_forward_raw_shadow", "v3 raw", "#7c3aed"),
    ):
        source = stress["datasets"].get(key, stress.get(key))
        pnl = [
            source["stress"][f"extra_${cost:.2f}_per_roundtrip"]["net_pnl_usd"]
            for cost in costs
        ]
        ax.plot(costs, pnl, marker="o", linewidth=2, label=label, color=color)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Extra adverse cost on top of spread + commission")
    ax.set_xlabel("Additional USD per 0.01-lot roundtrip")
    ax.set_ylabel("Early net PnL, USD")
    ax.legend(fontsize=9)

    fig.text(
        0.5,
        0.002,
        "Research/shadow only. Results are post-selection diagnostics, not a guarantee or authorization for live orders.",
        ha="center",
        fontsize=9,
        color="#991b1b",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=150)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
