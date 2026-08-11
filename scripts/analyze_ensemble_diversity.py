from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from gc_mbo.context_lstm import ContextLSTM
from train_context_lstm import predict
from walk_forward_consensus import FOLDS, load_month
from walk_forward_lstm_seed_sweep import EXTRA_SEEDS


ROOT = Path(__file__).resolve().parents[1]
WF_BASE = ROOT / "artifacts/models/walk_forward_consensus_v1"
WF_EXTRA = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1"
OUTPUT = ROOT / "artifacts/reports/lstm_ensemble_diversity.json"


def load_scores(data, paths: list[Path]) -> np.ndarray:
    device = torch.device("cuda")
    scores = []
    for path in paths:
        model = ContextLSTM(data.sequence.shape[2], data.static.shape[1]).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        scores.append(predict(model, data, device))
        del model
        torch.cuda.empty_cache()
    return np.vstack(scores)


def summarize(scores: np.ndarray, thresholds: np.ndarray) -> dict:
    correlation = np.corrcoef(scores)
    off_diagonal = correlation[np.triu_indices(len(scores), 1)]
    qualifies = scores >= thresholds[:, None]
    disagreements = []
    for left in range(len(scores)):
        for right in range(left + 1, len(scores)):
            disagreements.append(float(np.mean(qualifies[left] != qualifies[right])))
    eigenvalues = np.maximum(np.linalg.eigvalsh(correlation), 0.0)
    probabilities = eigenvalues / eigenvalues.sum()
    effective_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities + 1e-15))))
    return {
        "rows": scores.shape[1],
        "pairwise_score_correlation": {
            "min": float(off_diagonal.min()),
            "median": float(np.median(off_diagonal)),
            "max": float(off_diagonal.max()),
        },
        "pairwise_binary_disagreement": {
            "min": float(np.min(disagreements)),
            "median": float(np.median(disagreements)),
            "max": float(np.max(disagreements)),
        },
        "qualification_rate": [float(np.mean(row)) for row in qualifies],
        "correlation_effective_rank_out_of_8": effective_rank,
    }


def main() -> None:
    config = json.loads(
        (ROOT / "configs/demo_policy_v2_8seed.json").read_text(encoding="utf-8")
    )
    current_data = load_month(202607)
    current_paths = [ROOT / row["model_path"] for row in config["context_lstm"]]
    current_thresholds = np.asarray([row["threshold"] for row in config["context_lstm"]])
    result = {
        "warning": (
            "Correlation diagnostic only. Eight independently initialized models share "
            "architecture, training data and targets; vote count is not eight independent tests."
        ),
        "current_202607": summarize(
            load_scores(current_data, current_paths), current_thresholds
        ),
        "walk_forward": {},
    }

    for _, _, test_month in FOLDS:
        data = load_month(test_month)
        base_dir = WF_BASE / f"test_{test_month}"
        extra_dir = WF_EXTRA / f"test_{test_month}"
        base_metrics = json.loads((base_dir / "metrics.json").read_text(encoding="utf-8"))
        paths = [
            base_dir / f"lstm_seed{seed + test_month}.pt"
            for seed in (142, 143, 144)
        ]
        thresholds = list(map(float, base_metrics["thresholds"][1:]))
        for seed in EXTRA_SEEDS:
            actual = seed + test_month
            paths.append(extra_dir / f"lstm_seed{actual}.pt")
            thresholds.append(
                float(
                    json.loads(
                        (extra_dir / f"lstm_seed{actual}.json").read_text(
                            encoding="utf-8"
                        )
                    )["threshold"]
                )
            )
        result["walk_forward"][f"test_{test_month}"] = summarize(
            load_scores(data, paths), np.asarray(thresholds)
        )

    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
