from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from gc_mbo.binary import load_cadence, unpack_symbol


ROOT = Path(__file__).resolve().parents[1]
SOURCE = next((ROOT / "artifacts" / "features").glob("*20260701-20260730*.cadence.bin.zst"))
OUTPUT = ROOT / "artifacts" / "plots" / "vwap"
WINDOW_SECONDS = 10 * 60
STARTS = (
    "2026-07-07T20:19:55",
    "2026-07-15T20:47:42",
    "2026-07-23T16:55:51",
)


def utc_ns(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1_000_000_000)


def crossings(ts: np.ndarray, lhs: np.ndarray, rhs: np.ndarray) -> tuple[list[datetime], list[float]]:
    delta = lhs - rhs
    indices = np.flatnonzero(delta[1:] * delta[:-1] < 0) + 1
    times: list[datetime] = []
    prices: list[float] = []
    for i in indices:
        d0, d1 = float(delta[i - 1]), float(delta[i])
        alpha = -d0 / (d1 - d0)
        cross_ns = float(ts[i - 1]) + alpha * float(int(ts[i]) - int(ts[i - 1]))
        price = float(rhs[i - 1]) + alpha * float(rhs[i] - rhs[i - 1])
        times.append(datetime.fromtimestamp(cross_ns / 1e9, tz=UTC))
        prices.append(price)
    return times, prices


def rolling_vwap(cadence: np.ndarray, seconds: int) -> np.ndarray:
    volume = cadence["trade_buy"].astype(np.float64) + cadence["trade_sell"]
    notional = cadence["trade_notional"].astype(np.float64)
    cumulative_volume = np.concatenate(([0.0], np.cumsum(volume)))
    cumulative_notional = np.concatenate(([0.0], np.cumsum(notional)))
    rolling_volume = cumulative_volume[seconds:] - cumulative_volume[:-seconds]
    rolling_notional = cumulative_notional[seconds:] - cumulative_notional[:-seconds]
    result = np.full(len(cadence), np.nan)
    result[seconds - 1 :] = np.divide(
        rolling_notional,
        rolling_volume,
        out=np.full(len(rolling_volume), np.nan),
        where=rolling_volume > 0,
    )
    return result / 1e9


def main() -> None:
    cadence = load_cadence(SOURCE)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for old_plot in OUTPUT.glob("vwap-fragment-*.png"):
        old_plot.unlink()
    vwap_1m = rolling_vwap(cadence, 60)
    vwap_5m = rolling_vwap(cadence, 300)

    for number, start_text in enumerate(STARTS, 1):
        start = int(np.searchsorted(cadence["ts"], utc_ns(start_text)))
        rows = cadence[start : start + WINDOW_SECONDS]
        history = cadence[start - 300 : start + WINDOW_SECONDS]
        if (
            len(rows) != WINDOW_SECONDS
            or len(history) != WINDOW_SECONDS + 300
            or np.any(np.diff(history["ts"].astype(np.int64)) != 1_000_000_000)
        ):
            raise ValueError(f"Non-contiguous window at {start_text}")

        ts = rows["ts"].astype(np.int64)
        time = [datetime.fromtimestamp(int(value) / 1e9, tz=UTC) for value in ts]
        bid = rows["bid_px"].astype(np.float64) / 1e9
        ask = rows["ask_px"].astype(np.float64) / 1e9
        one_minute = vwap_1m[start : start + WINDOW_SECONDS]
        five_minutes = vwap_5m[start : start + WINDOW_SECONDS]
        if not np.isfinite(one_minute).all() or not np.isfinite(five_minutes).all():
            raise ValueError(f"Missing VWAP in window at {start_text}")

        one_bid_time, one_bid_price = crossings(ts, one_minute, bid)
        one_ask_time, one_ask_price = crossings(ts, one_minute, ask)
        five_bid_time, five_bid_price = crossings(ts, five_minutes, bid)
        five_ask_time, five_ask_price = crossings(ts, five_minutes, ask)
        symbol = unpack_symbol(int(rows["symbol"][0]))

        fig, ax = plt.subplots(figsize=(15, 7.5), dpi=160)
        ax.step(time, bid, where="post", color="#1976d2", linewidth=1.15, label="Bid")
        ax.step(time, ask, where="post", color="#ef6c00", linewidth=1.15, label="Ask")
        ax.plot(time, one_minute, color="#2e7d32", linewidth=1.8, label="VWAP 1m")
        ax.plot(time, five_minutes, color="#6a1b9a", linewidth=2.0, label="VWAP 5m")
        ax.scatter(
            one_bid_time,
            one_bid_price,
            s=42,
            marker="o",
            facecolors="none",
            edgecolors="#d81b60",
            linewidths=1.4,
            zorder=5,
            label="1m × Bid",
        )
        ax.scatter(
            one_ask_time,
            one_ask_price,
            s=48,
            marker="x",
            color="#d81b60",
            linewidths=1.5,
            zorder=5,
            label="1m × Ask",
        )
        ax.scatter(
            five_bid_time,
            five_bid_price,
            s=48,
            marker="^",
            facecolors="none",
            edgecolors="#00838f",
            linewidths=1.4,
            zorder=5,
            label="5m × Bid",
        )
        ax.scatter(
            five_ask_time,
            five_ask_price,
            s=58,
            marker="+",
            color="#00838f",
            linewidths=1.6,
            zorder=5,
            label="5m × Ask",
        )

        finish = datetime.fromtimestamp(int(ts[-1]) / 1e9, tz=UTC)
        ax.set_title(
            f"{symbol}: reconstructed BBO and rolling VWAP (1m / 5m)\n"
            f"{time[0]:%Y-%m-%d %H:%M:%S} — {finish:%H:%M:%S} UTC"
        )
        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel("GC price (USD/oz)")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=UTC))
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.2f}")
        ax.grid(True, color="#b0b0b0", alpha=0.28, linewidth=0.7)
        ax.legend(loc="best", frameon=True, ncols=4)
        ax.margins(x=0.005, y=0.06)
        fig.subplots_adjust(left=0.08, right=0.985, bottom=0.12, top=0.86)
        output = OUTPUT / f"vwap-fragment-{number}-{start_text[:10]}.png"
        fig.savefig(output)
        plt.close(fig)
        print(
            f"{output} | 1m_bid={len(one_bid_time)} 1m_ask={len(one_ask_time)} "
            f"5m_bid={len(five_bid_time)} 5m_ask={len(five_ask_time)}"
        )


if __name__ == "__main__":
    main()
