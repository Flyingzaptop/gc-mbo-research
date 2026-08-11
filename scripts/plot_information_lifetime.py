from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path("artifacts/reports/information_lifetime")


def plot_fixed() -> None:
    data = pd.read_csv(ROOT / "horizon_summary.csv")
    data = data[(data.group == "all") & data.split.isin(["june", "july"])]
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for split, color in [("june", "#1f77b4"), ("july", "#d62728")]:
        part = data[data.split == split].sort_values("horizon_s")
        axes[0].plot(part.horizon_s, part.ic, marker="o", label=split, color=color)
        axes[0].fill_between(part.horizon_s, part.ic_ci_low, part.ic_ci_high, alpha=0.16, color=color)
        axes[1].plot(part.horizon_s, part.net_ev_usd, marker="o", label=split, color=color)
        axes[1].fill_between(part.horizon_s, part.net_ev_ci_low, part.net_ev_ci_high, alpha=0.16, color=color)
    for axis in axes:
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xscale("log")
        axis.grid(True, alpha=0.25)
        axis.legend()
    axes[0].set_ylabel("Spearman IC")
    axes[0].set_title("Fixed 1s score: information decay (same event set at every H)")
    axes[1].set_ylabel("Executable net EV, USD / GC")
    axes[1].set_xlabel("Forward horizon, seconds (log scale)")
    figure.tight_layout()
    figure.savefig(ROOT / "fixed_score_decay.png", dpi=170)
    plt.close(figure)


def plot_trap() -> None:
    data = pd.read_csv(ROOT / "event_trap_lifetime.csv")
    figure, axis = plt.subplots(figsize=(11, 5))
    for split, color in [("train", "#555555"), ("june", "#1f77b4"), ("july", "#d62728")]:
        part = data[data.split == split].sort_values("horizon_s")
        axis.plot(part.horizon_s, part.net_ev_usd, marker="o", label=split, color=color)
        axis.fill_between(part.horizon_s, part.net_ev_ci_low, part.net_ev_ci_high, alpha=0.12, color=color)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xscale("log")
    axis.set_xlabel("Forward horizon, seconds (log scale)")
    axis.set_ylabel("Executable net EV, USD / GC")
    axis.set_title("Event-driven absorption/trap decay")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(ROOT / "event_trap_decay.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    plot_fixed()
    plot_trap()
