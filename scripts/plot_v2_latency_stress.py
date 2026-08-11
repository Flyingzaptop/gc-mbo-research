from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/reports/v2_walk_forward_latency_stress.json"
SWEEP = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/metrics.json"
OUTPUT = ROOT / "artifacts/plots/v2-walk-forward-latency-stress.png"


def main() -> None:
    report = json.loads(SOURCE.read_text(encoding="utf-8"))
    sweep = json.loads(SWEEP.read_text(encoding="utf-8"))
    base = report["base_execution"]
    one = report["symmetric_latency"]["1000ms"]
    five = report["symmetric_latency"]["5000ms"]
    raw = [base["pnl_usd"], one["raw"]["pnl_usd"], five["raw"]["pnl_usd"]]
    gated = [
        sweep["vote8_preconfigured_trailing20_gate"]["continuous"]["pnl_usd"],
        one["continuous_trailing20_gate_using_delayed_outcomes"]["pnl_usd"],
        five["continuous_trailing20_gate_using_delayed_outcomes"]["pnl_usd"],
    ]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.subplots_adjust(bottom=0.16, top=0.82, wspace=0.18)
    x = np.arange(3)
    width = 0.36
    bars = axes[0].bar(x - width / 2, raw, width, label="raw shadow", color="#2563eb")
    axes[0].bar_label(bars, fmt="$%.1f", padding=3)
    bars = axes[0].bar(x + width / 2, gated, width, label="causal trailing-20 gate", color="#16a34a")
    axes[0].bar_label(bars, fmt="$%.1f", padding=3)
    axes[0].set_xticks(x, ["0s", "+1s", "+5s"])
    axes[0].set_ylabel("Net PnL, USD (0.01 lot)")
    axes[0].set_title("Total early walk-forward PnL")
    axes[0].legend()

    splits = ["test_202602", "test_202604", "test_202606"]
    labels = ["Feb", "Apr", "Jun"]
    scenarios = [
        ("0s", base["splits"], "#1d4ed8"),
        ("+1s", one["raw"]["splits"], "#60a5fa"),
        ("+5s", five["raw"]["splits"], "#94a3b8"),
    ]
    width = 0.25
    for offset, (name, values, color) in enumerate(scenarios):
        bars = axes[1].bar(
            x + (offset - 1) * width,
            [values[split]["pnl_usd"] for split in splits],
            width,
            label=name,
            color=color,
        )
        axes[1].bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Raw net PnL, USD")
    axes[1].set_title("Latency exposes regime dependence")
    axes[1].legend()
    fig.suptitle("v2 8/8 consensus: exact cTrader BID/ASK latency stress", fontsize=14)
    fig.text(
        0.5,
        0.025,
        "Historical shadow diagnostic; both entry and exit shifted equally. Not live authorization.",
        ha="center",
        fontsize=9,
        color="#991b1b",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=160)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
