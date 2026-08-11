from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb

from gc_mbo.binary import load_cadence
from gc_mbo.vwap_entry import (
    NS_SECOND,
    PRICE_SCALE,
    ROUND_TRIP_COMMISSION_USD,
    _rolling_sum,
    _segments,
    build_candidates,
    select_first_entries,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "features"
MODEL_DIR = ROOT / "artifacts" / "models" / "vwap_entry_xgb_v4_ctrader_timing"
OUTPUT = ROOT / "artifacts" / "plots" / "model-trades-v4-ctrader-timing"
THRESHOLD = 0.9877398692965513


def raw_mid_vwap(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = load_cadence(path)
    ts = rows["ts"].astype(np.int64)
    segment_start, _ = _segments(ts, rows["symbol"])
    bid = rows["bid_px"].astype(np.float64) / PRICE_SCALE
    ask = rows["ask_px"].astype(np.float64) / PRICE_SCALE
    mid = (bid + ask) * 0.5
    volume = rows["trade_buy"].astype(np.float64) + rows["trade_sell"].astype(np.float64)
    notional = rows["trade_notional"].astype(np.float64)
    rolling_volume = _rolling_sum(volume, 300, segment_start)
    rolling_notional = _rolling_sum(notional, 300, segment_start)
    vwap = np.divide(
        rolling_notional,
        rolling_volume,
        out=np.full(len(rows), np.nan),
        where=rolling_volume > 0,
    ) / PRICE_SCALE
    return ts, mid, vwap


def evenly_spaced(selected: np.ndarray, count: int = 10) -> np.ndarray:
    positions = np.rint(np.linspace(0, len(selected) - 1, count)).astype(np.int64)
    return selected[positions]


def plot_trade(
    split: str,
    number: int,
    candidate_index: int,
    candidates,
    scores: np.ndarray,
    raw_ts: np.ndarray,
    raw_mid: np.ndarray,
    raw_vwap: np.ndarray,
) -> dict:
    episode = candidates.episode[candidate_index]
    episode_left = int(np.searchsorted(candidates.episode, episode, side="left"))
    episode_right = int(np.searchsorted(candidates.episode, episode, side="right"))
    entry_ts = int(candidates.ts[candidate_index])
    exit_ts = int(candidates.ts[episode_right - 1] + NS_SECOND)
    plot_start = int(candidates.ts[episode_left] - 90 * NS_SECOND)
    plot_end = exit_ts + 30 * NS_SECOND
    raw_left = int(np.searchsorted(raw_ts, plot_start, side="left"))
    raw_right = int(np.searchsorted(raw_ts, plot_end, side="right"))
    close_raw = min(int(np.searchsorted(raw_ts, exit_ts)), len(raw_ts) - 1)

    times = raw_ts[raw_left:raw_right].astype("datetime64[ns]")
    score_times = candidates.ts[episode_left:episode_right].astype("datetime64[ns]")
    entry_time = np.datetime64(entry_ts, "ns")
    exit_time = np.datetime64(exit_ts, "ns")
    direction = int(candidates.direction[candidate_index])
    side = "LONG" if direction == 1 else "SHORT"
    gross_move = direction * (
        float(candidates.exit_px[candidate_index]) - float(candidates.entry_px[candidate_index])
    )
    pnl = gross_move - ROUND_TRIP_COMMISSION_USD
    duration = (exit_ts - entry_ts) / NS_SECOND

    fig, (ax_price, ax_score) = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    ax_price.plot(times, raw_mid[raw_left:raw_right], label="Mid", linewidth=1.0, color="#2878d0")
    ax_price.plot(times, raw_vwap[raw_left:raw_right], label="VWAP 5m", linewidth=1.4, color="#7a3db8")
    ax_price.axvspan(entry_time, exit_time, color="#808080", alpha=0.08)
    ax_price.scatter(
        [entry_time],
        [candidates.entry_px[candidate_index]],
        marker="^" if direction == 1 else "v",
        s=90,
        color="#149447",
        edgecolor="black",
        linewidth=0.5,
        zorder=5,
        label=f"Open {side}",
    )
    ax_price.scatter(
        [exit_time],
        [candidates.exit_px[candidate_index]],
        marker="X",
        s=90,
        color="#d63b3b",
        edgecolor="black",
        linewidth=0.5,
        zorder=5,
        label="Close: crossing",
    )
    ax_price.set_ylabel("XAUUSD proxy (USD/oz)")
    ax_price.grid(alpha=0.22)
    ax_price.legend(loc="best", ncol=4)
    ax_price.set_title(
        f"{split.upper()} #{number:02d} | {side} | PnL ${pnl:+.2f} | "
        f"hold {duration:.0f}s | entry score {scores[candidate_index]:.4f}"
    )

    episode_scores = scores[episode_left:episode_right]
    ax_score.plot(score_times, episode_scores, linewidth=1.0, color="#df7b16", label="Raw timing score")
    ax_score.axhline(THRESHOLD, color="#b21f35", linestyle="--", linewidth=1.2, label=f"Threshold {THRESHOLD:.4f}")
    ax_score.axvline(entry_time, color="#149447", linewidth=1.0)
    ax_score.axvline(exit_time, color="#d63b3b", linewidth=1.0)
    ax_score.scatter([entry_time], [scores[candidate_index]], s=55, color="#149447", zorder=5)
    ax_score.set_ylabel("P(profitable)")
    ax_score.set_xlabel("Time (UTC)")
    ax_score.set_ylim(0.0, 1.02)
    ax_score.grid(alpha=0.22)
    ax_score.legend(loc="best", ncol=2)
    ax_score.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M:%S", tz=mdates.UTC))

    output = OUTPUT / f"{split}-trade-{number:02d}.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return {
        "split": split,
        "number": number,
        "path": str(output),
        "entry_ts": entry_ts,
        "exit_ts": exit_ts,
        "direction": side,
        "entry_score": float(scores[candidate_index]),
        "duration_seconds": float(duration),
        "pnl_usd": float(pnl),
        "close_mid_from_raw": float(raw_mid[close_raw]),
    }


def process_split(split: str, month: int, path: Path, booster: xgb.Booster) -> list[dict]:
    candidates = build_candidates(path, month)
    scores = booster.inplace_predict(
        candidates.features,
        iteration_range=(0, booster.best_iteration + 1),
    )
    selected = select_first_entries(candidates, scores, THRESHOLD)
    chosen = evenly_spaced(selected)
    raw_ts, raw_mid, raw_vwap = raw_mid_vwap(path)
    return [
        plot_trade(split, number, int(index), candidates, scores, raw_ts, raw_mid, raw_vwap)
        for number, index in enumerate(chosen, 1)
    ]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    booster = xgb.Booster()
    booster.load_model(MODEL_DIR / "model.ubj")
    booster.set_param({"device": "cuda"})
    june = DATA / "glbx-mdp3-20260601-20260630.mbo.dbn.zst.cadence.bin.zst"
    july = DATA / "glbx-mdp3-20260701-20260730.mbo.dbn.zst.cadence.bin.zst"
    manifest = process_split("june", 202606, june, booster)
    manifest.extend(process_split("july", 202607, july, booster))
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "images": len(manifest)}, indent=2))


if __name__ == "__main__":
    main()
