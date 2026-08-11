from __future__ import annotations

import gc
import json
from collections import deque
from pathlib import Path

import numpy as np
import polars as pl
import torch

from gc_mbo.context_lstm import ContextLSTM
from walk_forward_consensus import (
    CACHE,
    FOLDS,
    TARGET_CLIP,
    first_crossings,
    load_month,
    m1_horizon_pnl,
    predict,
    stats,
    train_lstm,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/models/walk_forward_consensus_v1"
OUTPUT = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1"
EXACT = BASE / "exact_test/ctrader_trades.parquet"
EXTRA_SEEDS = (242, 243, 244, 245, 246)
VOTE_LEVELS = (3, 4, 5, 6, 7, 8)


def exact_stats(frame: pl.DataFrame) -> dict:
    return stats(frame["ctrader_net_pnl_usd"].to_numpy())


def indices_for_base(
    data, trades: pl.DataFrame, split: str
) -> np.ndarray:
    rows = trades.filter(pl.col("split") == split)
    lookup = {
        (int(ts), int(episode)): index
        for index, (ts, episode) in enumerate(zip(data.ts, data.episode))
    }
    return np.asarray(
        [
            lookup[(int(row["entry_ts"]), int(row["episode"]))]
            for row in rows.iter_rows(named=True)
        ],
        dtype=np.int64,
    )


def run_fold(train_end: int, validation_month: int, test_month: int) -> dict:
    fold_base = BASE / f"test_{test_month}"
    fold_output = OUTPUT / f"test_{test_month}"
    fold_output.mkdir(parents=True, exist_ok=True)
    train = [
        load_month(month)
        for month in range(202510, train_end + 1)
        if (CACHE / f"{month}.npz").is_file()
    ]
    validation = load_month(validation_month)
    test = load_month(test_month)
    train_sequence = np.concatenate([month.sequence for month in train])
    train_static = np.concatenate([month.static for month in train])
    train_y = np.clip(
        np.concatenate([month.pnl for month in train]), -TARGET_CLIP, TARGET_CLIP
    )
    del train
    gc.collect()
    start = np.datetime64(
        f"{validation_month // 100:04d}-{validation_month % 100:02d}-01", "ns"
    ).astype(np.int64)
    calibration = validation.ts < start + 15 * 86_400_000_000_000
    models = []
    for seed in EXTRA_SEEDS:
        actual_seed = seed + test_month
        threshold_file = fold_output / f"lstm_seed{actual_seed}.json"
        result = train_lstm(
            train_sequence,
            train_static,
            train_y,
            validation,
            validation.pnl,
            test,
            calibration,
            fold_output,
            actual_seed,
        )
        threshold_file.write_text(
            json.dumps({"threshold": result.threshold}) + "\n", encoding="utf-8"
        )
        models.append(result)

    base = pl.read_parquet(fold_base / "selected_trades.parquet")
    base_cal = indices_for_base(validation, base, "calibration")
    base_conf = indices_for_base(validation, base, "confirmation")
    base_test = indices_for_base(test, base, "test")
    masks = [
        calibration & (validation.direction == 1),
        (~calibration) & (validation.direction == 1),
        test.direction == 1,
    ]
    datasets = [validation, validation, test]
    score_arrays = [
        [model.validation for model in models],
        [model.validation for model in models],
        [model.test for model in models],
    ]
    selected_sets = []
    for data, mask, scores in zip(datasets, masks, score_arrays):
        selected_sets.append(
            [
                set(
                    map(
                        int,
                        first_crossings(data, score, model.threshold, mask),
                    )
                )
                for model, score in zip(models, scores)
            ]
        )
    pnl_validation = m1_horizon_pnl(validation, 60)
    pnl_test = m1_horizon_pnl(test, 60)
    exact = pl.read_parquet(EXACT).filter(
        pl.col("split") == f"test_{test_month}"
    )
    levels = {}
    for votes in VOTE_LEVELS:
        extra_required = max(0, votes - 3)

        def keep(base_indices: np.ndarray, sets: list[set[int]]) -> np.ndarray:
            return np.asarray(
                [
                    index
                    for index in base_indices
                    if sum(int(index) in chosen for chosen in sets)
                    >= extra_required
                ],
                dtype=np.int64,
            )

        cal = keep(base_cal, selected_sets[0])
        conf = keep(base_conf, selected_sets[1])
        test_indices = keep(base_test, selected_sets[2])
        selected_exact = pl.DataFrame(
            {
                "entry_ts": test.ts[test_indices],
                "direction": test.direction[test_indices],
            }
        ).join(exact, on=["entry_ts", "direction"], how="inner")
        if selected_exact.height != len(test_indices):
            raise RuntimeError("seed-sweep selection is not a subset of exact base")
        levels[str(votes)] = {
            "calibration_proxy": stats(pnl_validation[cal]),
            "confirmation_proxy": stats(pnl_validation[conf]),
            "test_proxy": stats(pnl_test[test_indices]),
            "test_exact": exact_stats(selected_exact),
        }
    report = {
        "train_end": train_end,
        "validation_month": validation_month,
        "test_month": test_month,
        "policy": "Original 3/3 LSTM strict entries retained only when total votes reach N of 8 seeds; XGBoost remains mandatory.",
        "extra_thresholds": [model.threshold for model in models],
        "vote_levels": levels,
    }
    (fold_output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    del train_sequence, train_static, train_y, validation, test, models
    gc.collect()
    torch.cuda.empty_cache()
    return report


def materialize_vote8(
    train_end: int, validation_month: int, test_month: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    del train_end
    validation = load_month(validation_month)
    test = load_month(test_month)
    fold_base = BASE / f"test_{test_month}"
    fold_output = OUTPUT / f"test_{test_month}"
    base = pl.read_parquet(fold_base / "selected_trades.parquet")
    base_conf = indices_for_base(validation, base, "confirmation")
    base_test = indices_for_base(test, base, "test")
    start = np.datetime64(
        f"{validation_month // 100:04d}-{validation_month % 100:02d}-01", "ns"
    ).astype(np.int64)
    confirmation = validation.ts >= start + 15 * 86_400_000_000_000
    device = torch.device("cuda")
    validation_sets = []
    test_sets = []
    for seed in EXTRA_SEEDS:
        actual_seed = seed + test_month
        threshold = json.loads(
            (fold_output / f"lstm_seed{actual_seed}.json").read_text(
                encoding="utf-8"
            )
        )["threshold"]
        model = ContextLSTM(test.sequence.shape[2], test.static.shape[1]).to(device)
        model.load_state_dict(
            torch.load(
                fold_output / f"lstm_seed{actual_seed}.pt",
                map_location=device,
                weights_only=True,
            )
        )
        validation_score = predict(model, validation, device)
        test_score = predict(model, test, device)
        validation_sets.append(
            set(
                map(
                    int,
                    first_crossings(
                        validation,
                        validation_score,
                        float(threshold),
                        confirmation & (validation.direction == 1),
                    ),
                )
            )
        )
        test_sets.append(
            set(
                map(
                    int,
                    first_crossings(
                        test,
                        test_score,
                        float(threshold),
                        test.direction == 1,
                    ),
                )
            )
        )
        del model
    kept = np.asarray(
        [
            index
            for index in base_test
            if all(int(index) in chosen for chosen in test_sets)
        ],
        dtype=np.int64,
    )
    exact = pl.read_parquet(EXACT).filter(
        pl.col("split") == f"test_{test_month}"
    )
    result = pl.DataFrame(
        {"entry_ts": test.ts[kept], "direction": test.direction[kept]}
    ).join(exact, on=["entry_ts", "direction"], how="inner")
    if result.height != len(kept):
        raise RuntimeError("8/8 entries are not an exact subset")
    kept_conf = np.asarray(
        [
            index
            for index in base_conf
            if all(int(index) in chosen for chosen in validation_sets)
        ],
        dtype=np.int64,
    )
    validation_pnl = m1_horizon_pnl(validation, 60)
    confirmation_frame = pl.DataFrame(
        {
            "entry_ts": validation.ts[kept_conf],
            "shadow_pnl_usd": validation_pnl[kept_conf],
        }
    ).sort("entry_ts")
    del validation, test
    gc.collect()
    torch.cuda.empty_cache()
    return result, confirmation_frame


def gated_stats(frame: pl.DataFrame, *, reset_each_month: bool) -> dict:
    groups = (
        [
            frame.filter(pl.col("split") == split).sort("entry_ts")
            for split in frame["split"].unique().sort().to_list()
        ]
        if reset_each_month
        else [frame.sort("entry_ts")]
    )
    live = []
    for group in groups:
        pnl = group["ctrader_net_pnl_usd"].to_numpy()
        allowed = [
            index >= 20 and pnl[index - 20 : index].sum() > 0
            for index in range(len(pnl))
        ]
        live.append(group.filter(pl.Series("allowed", allowed)))
    selected = pl.concat(live)
    return {
        "shadow_candidates": frame.height,
        "live_trades": selected.height,
        **stats(selected["ctrader_net_pnl_usd"].to_numpy()),
        "test_months": {
            split: stats(
                selected.filter(pl.col("split") == split)[
                    "ctrader_net_pnl_usd"
                ].to_numpy()
            )
            for split in frame["split"].unique().sort().to_list()
            if selected.filter(pl.col("split") == split).height
        },
    }


def confirmation_seeded_gate_stats(
    fold_materialized: list[tuple[pl.DataFrame, pl.DataFrame]],
) -> dict:
    live_parts = []
    diagnostics = []
    for test, confirmation in fold_materialized:
        history: deque[float] = deque(maxlen=20)
        for pnl in confirmation["shadow_pnl_usd"]:
            history.append(float(pnl))
        allowed = []
        for pnl in test.sort("entry_ts")["ctrader_net_pnl_usd"]:
            allowed.append(len(history) == 20 and sum(history) > 0)
            history.append(float(pnl))
        live = test.sort("entry_ts").filter(pl.Series("allowed", allowed))
        live_parts.append(live)
        diagnostics.append(
            {
                "test_split": test["split"][0],
                "confirmation_shadow_observations": confirmation.height,
                "confirmation_proxy_pnl_usd": float(
                    confirmation["shadow_pnl_usd"].sum()
                ),
                "live_trades": live.height,
                **stats(live["ctrader_net_pnl_usd"].to_numpy()),
            }
        )
    all_live = pl.concat(live_parts)
    return {
        "live_trades": all_live.height,
        **stats(all_live["ctrader_net_pnl_usd"].to_numpy()),
        "folds": diagnostics,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reports = []
    for fold in FOLDS:
        metrics = OUTPUT / f"test_{fold[2]}" / "metrics.json"
        if metrics.is_file():
            reports.append(json.loads(metrics.read_text(encoding="utf-8")))
        else:
            reports.append(run_fold(*fold))
    overall = {}
    for votes in VOTE_LEVELS:
        key = str(votes)
        rows = [report["vote_levels"][key]["test_exact"] for report in reports]
        overall[key] = {
            "trades": sum(row["trades"] for row in rows),
            "net_pnl_usd": sum(row["pnl_usd"] for row in rows),
            "positive_test_months": sum(row["pnl_usd"] > 0 for row in rows),
            "test_months": rows,
        }
    fold_materialized = [materialize_vote8(*fold) for fold in FOLDS]
    vote8 = pl.concat([item[0] for item in fold_materialized]).sort("entry_ts")
    vote8.write_parquet(OUTPUT / "vote8_exact_trades.parquet")
    result = {
        "warning": "Post-hoc seed-sweep diagnostic. Vote level must not be selected from these test results.",
        "folds": reports,
        "overall_exact": overall,
        "vote8_preconfigured_trailing20_gate": {
            "continuous": gated_stats(vote8, reset_each_month=False),
            "reset_each_test_month": gated_stats(
                vote8, reset_each_month=True
            ),
            "seeded_with_validation_confirmation_proxy": (
                confirmation_seeded_gate_stats(fold_materialized)
            ),
        },
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
