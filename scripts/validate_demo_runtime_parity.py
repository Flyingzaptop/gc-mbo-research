from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import xgboost as xgb

from gc_mbo.consensus_policy import CausalLstmVoteGate
from gc_mbo.context_lstm import ContextLSTM
from train_context_lstm import CACHE, MonthData, predict


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts/models"
DEFAULT_CONFIG = ROOT / "configs/demo_policy_v1.json"
DEFAULT_EXPECTED = MODELS / "high_confidence_v1/exit_60s/ctrader_trades.parquet"
DEFAULT_OUTPUT = ROOT / "artifacts/reports/demo_runtime_parity.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--expected-trades", type=Path, default=DEFAULT_EXPECTED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_month(month: int) -> MonthData:
    archive = np.load(CACHE / f"{month}.npz")
    return MonthData(
        *(archive[name] for name in ("sequence", "static", "pnl", "ts", "exit_ts", "direction", "episode", "retrace", "wait"))
    )


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda")
    xgb_model = xgb.Booster()
    xgb_model.load_model(ROOT / config["xgboost"]["model_path"])
    lstm_models = []
    thresholds = []
    for item in config["context_lstm"]:
        path = ROOT / item["model_path"]
        threshold = float(item["threshold"])
        model = ContextLSTM().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()
        lstm_models.append(model)
        thresholds.append(threshold)

    actual_rows = []
    for month in (202606, 202607):
        data = load_month(month)
        xgb_score = xgb_model.inplace_predict(
            data.static,
            iteration_range=(0, int(config["xgboost"]["best_iteration"]) + 1),
        )
        lstm_score = [predict(model, data, device) for model in lstm_models]
        gate = CausalLstmVoteGate(
            float(config["xgboost"]["threshold"]),
            tuple(thresholds),
            int(config["minimum_lstm_votes"]),
        )
        position_exit = -1
        for index in range(len(data.ts)):
            if data.direction[index] != 1:
                continue
            scores = (
                float(xgb_score[index]),
                *(float(values[index]) for values in lstm_score),
            )
            agreed = gate.observe(int(data.episode[index]), scores)
            if (
                not agreed
                or data.wait[index] < config["minimum_armed_wait_seconds"]
            ):
                continue
            entry_ts = int(data.ts[index])
            if entry_ts < position_exit:
                continue
            position_exit = entry_ts + int(config["exit_seconds"]) * 1_000_000_000
            actual_rows.append((entry_ts, int(data.direction[index])))

    expected = (
        pl.read_parquet(args.expected_trades)
        .select("entry_ts", "direction")
        .sort("entry_ts")
    )
    actual = pl.DataFrame(actual_rows, schema=["entry_ts", "direction"], orient="row").sort(
        "entry_ts"
    )
    expected_set = set(expected.iter_rows())
    actual_set = set(actual.iter_rows())
    report = {
        "expected_entries": expected.height,
        "runtime_entries": actual.height,
        "exact_match": expected_set == actual_set,
        "missing_from_runtime": sorted(expected_set - actual_set),
        "unexpected_runtime_entries": sorted(actual_set - expected_set),
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["exact_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
