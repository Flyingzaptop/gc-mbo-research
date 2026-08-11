from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path("artifacts/reports/fifo_trap_v2")


def frozen_equity() -> None:
    blotter = pd.read_csv(ROOT / "frozen_ml_blotter.csv").sort_values("fill_ts")
    figure, axes = plt.subplots(2, 1, figsize=(11, 8))
    for axis, split in zip(axes, ["june", "july"]):
        for ttl, color in [(0.5, "#1f77b4"), (1.0, "#d62728")]:
            part = blotter[(blotter.split == split) & (blotter.ttl_s == ttl)].copy()
            axis.plot(range(1, len(part) + 1), part.net_usd.cumsum(), label=f"TTL {ttl:g}s", color=color)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(split.capitalize())
        axis.set_ylabel("Cumulative net USD / GC")
        axis.grid(True, alpha=0.25)
        axis.legend()
    axes[-1].set_xlabel("Sequential filled trade")
    figure.suptitle("Frozen 100ms maker signal, 30m post-fill hold — conservative FIFO")
    figure.tight_layout()
    figure.savefig(ROOT / "frozen_ml_equity.png", dpi=170)
    plt.close(figure)


def frozen_daily() -> None:
    daily = pd.read_csv(ROOT / "frozen_ml_daily.csv")
    daily = daily[daily.ttl_s == 0.5]
    figure, axes = plt.subplots(2, 1, figsize=(12, 7))
    for axis, split in zip(axes, ["june", "july"]):
        part = daily[daily.split == split]
        colors = ["#2ca02c" if value > 0 else "#d62728" for value in part.net_usd]
        axis.bar(part.day, part.net_usd, color=colors)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(split.capitalize())
        axis.set_ylabel("Daily net USD")
        axis.tick_params(axis="x", rotation=70)
        axis.grid(True, axis="y", alpha=0.2)
    figure.suptitle("Frozen candidate daily PnL — TTL 0.5s")
    figure.tight_layout()
    figure.savefig(ROOT / "frozen_ml_daily.png", dpi=170)
    plt.close(figure)


def trap_monthly() -> None:
    data = pd.read_csv(ROOT / "trap_v2_monthly.csv")
    data = data[(data.pattern == "break_reclaim") & (data.survival_ms == 500) & (data.horizon_s == 1800)]
    figure, axis = plt.subplots(figsize=(11, 5))
    colors = ["#2ca02c" if value > 0 else "#d62728" for value in data.net_sum_usd]
    axis.bar(data.month.astype(str), data.net_sum_usd, color=colors)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylabel("Monthly net USD / GC")
    axis.set_title("Exploratory trap-v2: break+reclaim, refill survival 500ms, taker hold 30m")
    axis.grid(True, axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(ROOT / "trap_v2_monthly.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    frozen_equity()
    frozen_daily()
    trap_monthly()
