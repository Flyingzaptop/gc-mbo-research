from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from gc_mbo.binary import load_cadence
from gc_mbo.vwap_entry import PRICE_SCALE, build_candidates


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "features"
MODEL_DIR = ROOT / "artifacts" / "models" / "horizon_entry_xgb_v1"
OUTPUT = MODEL_DIR / "final_policy"
HORIZON_SECONDS = 120
THRESHOLD = 0.9955478833402909
BEST_ITERATION = 333
STOP_LOSS_USD = 12.5
TAKE_PROFIT_USD = None
PROXY_ALL_IN_COST_USD = 0.30


def first_entries(candidates, scores: np.ndarray) -> np.ndarray:
    qualifying = np.flatnonzero(
        (scores >= THRESHOLD) & (candidates.retrace_ticks >= 1.0)
    )
    episodes = candidates.episode[qualifying]
    return qualifying[np.r_[True, episodes[1:] != episodes[:-1]]]


def process(split: str, month: int, filename: str, booster: xgb.Booster) -> tuple[dict, pl.DataFrame]:
    path = DATA / filename
    candidates = build_candidates(path, month)
    rows = load_cadence(path)
    mid = (
        rows["bid_px"].astype(np.float64) + rows["ask_px"].astype(np.float64)
    ) / (2 * PRICE_SCALE)
    scores = booster.inplace_predict(
        candidates.features, iteration_range=(0, BEST_ITERATION + 1)
    )
    selected = first_entries(candidates, scores)
    records: list[dict] = []
    for index in selected:
        raw_entry = int(candidates.raw_index[index])
        raw_end = min(raw_entry + HORIZON_SECONDS, int(candidates.crossing_index[index]))
        path_return = (
            candidates.direction[index]
            * (mid[raw_entry : raw_end + 1] - candidates.entry_mid[index])
        )
        stop = np.flatnonzero(path_return <= -STOP_LOSS_USD)
        take = (
            np.flatnonzero(path_return >= TAKE_PROFIT_USD)
            if TAKE_PROFIT_USD is not None
            else np.empty(0, dtype=np.int64)
        )
        stop_offset = int(stop[0]) if len(stop) else 10**9
        take_offset = int(take[0]) if len(take) else 10**9
        if stop_offset < take_offset:
            exit_offset = stop_offset
            exit_reason = "stop_loss"
        elif take_offset < stop_offset:
            exit_offset = take_offset
            exit_reason = "take_profit"
        else:
            exit_offset = raw_end - raw_entry
            exit_reason = (
                "vwap_cross" if raw_end == int(candidates.crossing_index[index]) else "horizon"
            )
        raw_exit = raw_entry + exit_offset
        gross = float(
            candidates.direction[index] * (mid[raw_exit] - candidates.entry_mid[index])
        )
        records.append(
            {
                "split": split,
                "episode": int(candidates.episode[index]),
                "direction": int(candidates.direction[index]),
                "entry_ts": int(candidates.ts[index]),
                "exit_ts": int(rows["ts"][raw_exit]),
                "hold_seconds": int((int(rows["ts"][raw_exit]) - int(candidates.ts[index])) / 1e9),
                "entry_mid_databento": float(candidates.entry_mid[index]),
                "exit_mid_databento": float(mid[raw_exit]),
                "gross_proxy_pnl_usd": gross,
                "proxy_pnl_usd": gross - PROXY_ALL_IN_COST_USD,
                "exit_reason": exit_reason,
                "model_score": float(scores[index]),
                "retrace_ticks": float(candidates.retrace_ticks[index]),
                "armed_wait_seconds": float(candidates.armed_wait_seconds[index]),
            }
        )
    frame = pl.DataFrame(records).sort("entry_ts")
    pnl = frame["proxy_pnl_usd"].to_numpy()
    positive = float(pnl[pnl > 0].sum())
    negative = float(-pnl[pnl < 0].sum())
    result = {
        "trades": len(frame),
        "proxy_pnl_usd": float(pnl.sum()),
        "final_bank": float(1_000 + pnl.sum()),
        "win_rate_pct": float((pnl > 0).mean() * 100),
        "average_pnl_usd": float(pnl.mean()),
        "profit_factor": positive / negative if negative else None,
        "median_hold_seconds": float(frame["hold_seconds"].median()),
        "median_wait_seconds": float(frame["armed_wait_seconds"].median()),
        "exit_reasons": frame.group_by("exit_reason").len().to_dicts(),
    }
    return result, frame


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    booster = xgb.Booster()
    booster.load_model(MODEL_DIR / "model_120s.ubj")
    splits = [
        (
            "june",
            202606,
            "glbx-mdp3-20260601-20260630.mbo.dbn.zst.cadence.bin.zst",
        ),
        (
            "july",
            202607,
            "glbx-mdp3-20260701-20260730.mbo.dbn.zst.cadence.bin.zst",
        ),
    ]
    report = {
        "entry_model": "120s XGBoost classifier",
        "threshold": THRESHOLD,
        "minimum_retrace_ticks": 1,
        "stop_loss_usd": STOP_LOSS_USD,
        "take_profit_usd": TAKE_PROFIT_USD,
        "fallback_exit": "first VWAP crossing or 120 seconds",
        "proxy_all_in_cost_usd": PROXY_ALL_IN_COST_USD,
        "splits": {},
    }
    for split, month, filename in splits:
        result, frame = process(split, month, filename, booster)
        report["splits"][split] = result
        frame.write_parquet(OUTPUT / f"{split}_trades.parquet")
    (OUTPUT / "proxy_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
