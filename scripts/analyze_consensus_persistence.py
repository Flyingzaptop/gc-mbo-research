from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import xgboost as xgb

from gc_mbo.context_lstm import ContextLSTM
from walk_forward_consensus import FOLDS, load_month, m1_horizon_pnl, predict, stats


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/models/walk_forward_consensus_v1"
EXTRA = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1"
OUTPUT = ROOT / "artifacts/reports/consensus_persistence_diagnostic.json"
CANDIDATES = ROOT / "artifacts/models/persistence_wait120_diagnostic/candidates.parquet"
NS_MINUTE = 60_000_000_000
EXTRA_SEEDS = (242, 243, 244, 245, 246)
PERSISTENCE = (1, 2, 3)
WAIT_FLOORS = (30, 60, 90, 120)


def load_scores(month: int, test_month: int) -> tuple[list[np.ndarray], list[float]]:
    data = load_month(month)
    base_dir = BASE / f"test_{test_month}"
    extra_dir = EXTRA / f"test_{test_month}"
    metrics = json.loads((base_dir / "metrics.json").read_text(encoding="utf-8"))
    thresholds = [float(value) for value in metrics["thresholds"]]

    booster = xgb.Booster()
    booster.load_model(base_dir / "xgb.ubj")
    best = int(booster.best_iteration) + 1
    scores = [
        booster.inplace_predict(data.static, iteration_range=(0, best))
    ]
    device = torch.device("cuda")
    for seed in (142, 143, 144):
        actual = seed + test_month
        model = ContextLSTM(data.sequence.shape[2], data.static.shape[1]).to(device)
        model.load_state_dict(
            torch.load(base_dir / f"lstm_seed{actual}.pt", map_location=device, weights_only=True)
        )
        scores.append(predict(model, data, device))
        del model
    for seed in EXTRA_SEEDS:
        actual = seed + test_month
        threshold = json.loads(
            (extra_dir / f"lstm_seed{actual}.json").read_text(encoding="utf-8")
        )["threshold"]
        thresholds.append(float(threshold))
        model = ContextLSTM(data.sequence.shape[2], data.static.shape[1]).to(device)
        model.load_state_dict(
            torch.load(extra_dir / f"lstm_seed{actual}.pt", map_location=device, weights_only=True)
        )
        scores.append(predict(model, data, device))
        del model
    torch.cuda.empty_cache()
    return scores, thresholds


def select(data, approved: np.ndarray, persistence: int, wait_floor: int) -> np.ndarray:
    eligible = approved & (data.direction == 1) & (data.wait >= wait_floor)
    runs = np.zeros(len(eligible), dtype=np.int16)
    for index in np.flatnonzero(eligible):
        contiguous = (
            index > 0
            and eligible[index - 1]
            and data.episode[index - 1] == data.episode[index]
            and data.ts[index] - data.ts[index - 1] == NS_MINUTE
        )
        runs[index] = runs[index - 1] + 1 if contiguous else 1
    qualifying = np.flatnonzero(runs >= persistence)
    kept: list[int] = []
    used_episodes: set[int] = set()
    position_exit = -1
    for index in qualifying:
        episode = int(data.episode[index])
        entry = int(data.ts[index])
        if episode in used_episodes or entry < position_exit:
            continue
        used_episodes.add(episode)
        kept.append(int(index))
        position_exit = entry + NS_MINUTE
    return np.asarray(kept, dtype=np.int64)


def main() -> None:
    folds = []
    candidate_frames = []
    aggregate = {
        f"p{p}_wait{w}": [] for p in PERSISTENCE for w in WAIT_FLOORS
    }
    for _, _, test_month in FOLDS:
        data = load_month(test_month)
        scores, thresholds = load_scores(test_month, test_month)
        approved = np.logical_and.reduce(
            [score >= threshold for score, threshold in zip(scores, thresholds)]
        )
        pnl = m1_horizon_pnl(data, 60)
        policies = {}
        for persistence in PERSISTENCE:
            for wait in WAIT_FLOORS:
                key = f"p{persistence}_wait{wait}"
                chosen = select(data, approved, persistence, wait)
                result = stats(pnl[chosen])
                policies[key] = result
                aggregate[key].append(result)
                if key == "p1_wait120":
                    candidate_frames.append(
                        pl.DataFrame(
                            {
                                "split": np.repeat(f"test_{test_month}", len(chosen)),
                                "entry_ts": data.ts[chosen],
                                "exit_ts": data.ts[chosen] + NS_MINUTE,
                                "direction": data.direction[chosen],
                                "episode": data.episode[chosen],
                                "armed_wait_seconds": data.wait[chosen],
                                "m1_60s_proxy_pnl_usd": pnl[chosen],
                            }
                        )
                    )
        folds.append({"test_month": test_month, "policies": policies})
        del data, scores
        gc.collect()
        torch.cuda.empty_cache()
        print(f"completed test={test_month}", flush=True)

    overall = {}
    for key, values in aggregate.items():
        overall[key] = {
            "trades": sum(row["trades"] for row in values),
            "proxy_pnl_usd": sum(row["pnl_usd"] for row in values),
            "positive_test_months": sum(row["pnl_usd"] > 0 for row in values),
            "months": values,
        }
    report = {
        "warning": (
            "Post-hoc M1 proxy diagnostic. Persistence and wait settings were inspected "
            "after seeing the test folds; no row is a release candidate without new exact "
            "BBO and prospective validation."
        ),
        "definition": (
            "All XGBoost + 8 LSTM scores must remain above their frozen fold thresholds "
            "for P consecutive one-minute decisions in the same VWAP episode."
        ),
        "folds": folds,
        "overall": overall,
    }
    CANDIDATES.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(candidate_frames).sort("entry_ts").write_parquet(CANDIDATES)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
