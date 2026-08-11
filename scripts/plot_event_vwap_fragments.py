from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from gc_mbo.binary import EVENT_DTYPE, MAGIC_EVENT, iter_zstd_records, unpack_symbol


ROOT = Path(__file__).resolve().parents[1]
SOURCE = next((ROOT / "artifacts" / "features").glob("*20260701-20260730*.events.bin.zst"))
OUTPUT = ROOT / "artifacts" / "plots" / "vwap-event"
WINDOW_SECONDS = 10 * 60
VWAP_SECONDS = 5 * 60
STARTS = (
    "2026-07-07T20:19:55",
    "2026-07-15T20:47:42",
    "2026-07-23T16:55:51",
)


def utc_ns(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1e9)


def load_windows() -> list[np.ndarray]:
    ranges = [
        (utc_ns(start) - VWAP_SECONDS * 1_000_000_000,
         utc_ns(start) + WINDOW_SECONDS * 1_000_000_000)
        for start in STARTS
    ]
    selected: list[list[np.ndarray]] = [[] for _ in ranges]
    for chunk in iter_zstd_records(SOURCE, EVENT_DTYPE, MAGIC_EVENT):
        if int(chunk["effective_ts"][-1]) < ranges[0][0]:
            continue
        if int(chunk["effective_ts"][0]) >= ranges[-1][1]:
            break
        ts = chunk["ts_event"]
        for index, (lower, upper) in enumerate(ranges):
            mask = (ts >= lower) & (ts < upper)
            if np.any(mask):
                selected[index].append(chunk[mask])
    windows = []
    for parts in selected:
        if not parts:
            raise RuntimeError("No event data found for a requested window")
        events = np.concatenate(parts)
        windows.append(events[np.argsort(events["ts_event"], kind="stable")])
    return windows


def rolling_trade_vwap(events: np.ndarray, query_ts: np.ndarray) -> np.ndarray:
    is_trade = (
        (events["action"] == ord("T"))
        & (events["price"] > 0)
        & (events["size"] > 0)
    )
    trades = events[is_trade]
    trade_ts = trades["ts_event"].astype(np.int64)
    volume = trades["size"].astype(np.float64)
    notional = trades["price"].astype(np.float64) * volume
    cumulative_volume = np.r_[0.0, np.cumsum(volume)]
    cumulative_notional = np.r_[0.0, np.cumsum(notional)]
    lower = np.searchsorted(
        trade_ts, query_ts.astype(np.int64) - VWAP_SECONDS * 1_000_000_000, side="right"
    )
    upper = np.searchsorted(trade_ts, query_ts, side="right")
    rolling_volume = cumulative_volume[upper] - cumulative_volume[lower]
    rolling_notional = cumulative_notional[upper] - cumulative_notional[lower]
    return np.divide(
        rolling_notional,
        rolling_volume,
        out=np.full(len(query_ts), np.nan),
        where=rolling_volume > 0,
    ) / 1e9


def crossings(
    ts: np.ndarray, mid: np.ndarray, vwap: np.ndarray
) -> tuple[list[datetime], list[float]]:
    delta = mid - vwap
    finite = np.isfinite(delta)
    indices = np.flatnonzero(
        finite[1:]
        & finite[:-1]
        & (((delta[1:] * delta[:-1]) < 0) | ((delta[1:] == 0) & (delta[:-1] != 0)))
    ) + 1
    times: list[datetime] = []
    prices: list[float] = []
    for i in indices:
        if delta[i] == 0:
            cross_ns = float(ts[i])
            price = float(mid[i])
        else:
            d0, d1 = float(delta[i - 1]), float(delta[i])
            alpha = -d0 / (d1 - d0)
            cross_ns = float(ts[i - 1]) + alpha * float(int(ts[i]) - int(ts[i - 1]))
            price = float(mid[i - 1]) + alpha * float(mid[i] - mid[i - 1])
        times.append(datetime.fromtimestamp(cross_ns / 1e9, tz=UTC))
        prices.append(price)
    return times, prices


def main() -> None:
    plt.rcParams["path.simplify"] = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for old_plot in OUTPUT.glob("event-vwap-fragment-*.png"):
        old_plot.unlink()

    for number, (start_text, events) in enumerate(zip(STARTS, load_windows()), 1):
        start_ns = utc_ns(start_text)
        end_ns = start_ns + WINDOW_SECONDS * 1_000_000_000
        valid = (
            (events["ts_event"] >= start_ns)
            & (events["ts_event"] < end_ns)
            & (events["book_valid"] == 1)
            & (events["bid_px"] > 0)
            & (events["ask_px"] > events["bid_px"])
        )
        rows = events[valid]
        ts = rows["ts_event"].astype(np.int64)
        mid = (rows["bid_px"].astype(np.float64) + rows["ask_px"]) / 2e9
        vwap = rolling_trade_vwap(events, ts)
        cross_time, cross_price = crossings(ts, mid, vwap)
        time = [datetime.fromtimestamp(int(value) / 1e9, tz=UTC) for value in ts]
        symbol = unpack_symbol(int(rows["symbol"][0]))

        fig, ax = plt.subplots(figsize=(15, 7.5), dpi=160)
        ax.step(time, mid, where="post", color="#1976d2", linewidth=1.05, label="Mid price")
        ax.step(time, vwap, where="post", color="#6a1b9a", linewidth=1.9, label="VWAP 5m")
        ax.scatter(
            cross_time,
            cross_price,
            s=52,
            marker="o",
            facecolors="none",
            edgecolors="#d81b60",
            linewidths=1.5,
            zorder=5,
            label="Crossing",
        )
        finish = datetime.fromtimestamp(int(ts[-1]) / 1e9, tz=UTC)
        ax.set_title(
            f"{symbol}: event-by-event mid price and rolling VWAP (5m)\n"
            f"{time[0]:%Y-%m-%d %H:%M:%S.%f} - {finish:%H:%M:%S.%f} UTC"
        )
        ax.set_xlabel("Exchange event time (UTC)")
        ax.set_ylabel("GC price (USD/oz)")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=UTC))
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.2f}")
        ax.grid(True, color="#b0b0b0", alpha=0.28, linewidth=0.7)
        ax.legend(loc="best", frameon=True)
        ax.margins(x=0.005, y=0.06)
        fig.subplots_adjust(left=0.08, right=0.985, bottom=0.12, top=0.86)
        output = OUTPUT / f"event-vwap-fragment-{number}-{start_text[:10]}.png"
        fig.savefig(output)
        plt.close(fig)
        trade_count = int(np.sum((events["ts_event"] >= start_ns) & (events["ts_event"] < end_ns) & (events["action"] == ord("T"))))
        print(
            f"{output} | events={len(rows):,} trades={trade_count:,} crossings={len(cross_time)}"
        )


if __name__ == "__main__":
    main()
