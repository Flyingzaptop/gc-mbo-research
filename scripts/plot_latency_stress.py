from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


OUT = Path("artifacts/reports/fifo_latency_stress")


def frozen_plot() -> None:
    data = pd.read_csv(OUT / "frozen_ml_latency_summary_exact.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    colors = {0.5: "#1665ad", 1.0: "#d45f00"}
    for axis, split in zip(axes, ("june", "july")):
        block = data[data.split == split]
        for ttl, part in block.groupby("ttl_s"):
            part = part.sort_values("latency_ms")
            axis.plot(part.latency_ms, part.net_sum_usd, marker="o", lw=2, color=colors[ttl], label=f"TTL {ttl:g}s")
        axis.axhline(0, color="black", lw=0.8)
        axis.set_title(split.title())
        axis.set_xlabel("One-way latency (ms)")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Sequential net PnL (USD, 1 GC)")
    axes[1].legend()
    fig.suptitle("Frozen 100ms score / 30min hold: corrected FIFO latency stress")
    fig.tight_layout()
    fig.savefig(OUT / "frozen_ml_latency_net.png", dpi=160)
    plt.close(fig)


def trap_plot() -> None:
    data = pd.read_csv(OUT / "trap_taker_latency_summary.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for split, part in data.groupby("split"):
        part = part.sort_values("latency_ms")
        ax.plot(part.latency_ms, part.net_sum_usd, marker="o", lw=2, label=split.title())
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("One-way latency (ms)")
    ax.set_ylabel("Sequential net PnL (USD, 1 GC)")
    ax.set_title("Trap break+reclaim / survival 500ms / taker hold 30min")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "trap_taker_latency_net.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    frozen_plot()
    trap_plot()
