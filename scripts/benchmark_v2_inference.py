from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from gc_mbo.context_lstm import ContextLSTMEnsemble
from walk_forward_consensus import load_month


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/demo_policy_v2_8seed.json"
OUTPUT = ROOT / "artifacts/reports/v2_inference_benchmark.json"


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    data = load_month(202607)
    ensemble = ContextLSTMEnsemble(
        [ROOT / item["model_path"] for item in config["context_lstm"]],
        [item["threshold"] for item in config["context_lstm"]],
        device="cuda",
    )
    sequence = data.sequence[0].astype(np.float32)
    static = data.static[0]
    for _ in range(10):
        ensemble.scores(sequence, static)
    calls = 100
    start = time.perf_counter()
    for _ in range(calls):
        ensemble.scores(sequence, static)
    report = {
        "device": "cuda",
        "lstm_models": len(config["context_lstm"]),
        "warmup_calls": 10,
        "measured_calls": calls,
        "mean_milliseconds_per_decision_row": (time.perf_counter() - start)
        * 1_000.0
        / calls,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
