from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gc_mbo.context_gru import ContextGRU
from walk_forward_consensus import (
    FOLDS,
    TARGET_CLIP,
    first_crossings,
    load_month,
    m1_horizon_pnl,
    stats,
    tune_threshold,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/models/gru_diversity_veto_v1"
WF_VOTE8 = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet"
CURRENT_VOTE8 = ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet"
SEED = 806
ARCHITECTURE_DESCRIPTION = (
    "ContextGRU, seed 806, same causal inputs and 120s target"
)


def predict(model: ContextGRU, data, device: torch.device) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(data.sequence), torch.from_numpy(data.static)),
        batch_size=2_048,
        shuffle=False,
        pin_memory=True,
    )
    output = []
    model.eval()
    with torch.inference_mode():
        for sequence, static in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                score = model(
                    sequence.to(device, dtype=torch.float32, non_blocking=True),
                    static.to(device, non_blocking=True),
                )
            output.append(score.float().cpu().numpy())
    return np.concatenate(output)


def train_model(train_months: list, validation, calibration: np.ndarray, output: Path):
    train_sequence = np.concatenate([month.sequence for month in train_months])
    train_static = np.concatenate([month.static for month in train_months])
    train_y = np.clip(np.concatenate([month.pnl for month in train_months]), -TARGET_CLIP, TARGET_CLIP)
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    model = ContextGRU(train_sequence.shape[2], train_static.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_sequence),
            torch.from_numpy(train_static),
            torch.from_numpy(train_y),
        ),
        batch_size=1_024,
        shuffle=True,
        pin_memory=True,
        num_workers=0,
    )
    checkpoint = output / "model.pt"
    best = float("inf")
    bad = 0
    history = []
    target = np.clip(validation.pnl[calibration], -TARGET_CLIP, TARGET_CLIP)
    for epoch in range(1, 16):
        model.train()
        for sequence, static, y in loader:
            optimizer.zero_grad(set_to_none=True)
            sequence = sequence.to(device, dtype=torch.float32, non_blocking=True)
            static = static.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                estimate = model(sequence, static)
                loss = nn.functional.huber_loss(estimate, y, delta=1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        score = predict(model, validation, device)
        error = score[calibration] - target
        val_loss = float(
            np.mean(np.where(np.abs(error) < 1, 0.5 * error**2, np.abs(error) - 0.5))
        )
        history.append({"epoch": epoch, "calibration_huber": val_loss})
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best - 1e-5:
            best = val_loss
            bad = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad += 1
        if bad >= 4:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    del loader, optimizer, scaler, train_sequence, train_static, train_y
    gc.collect()
    torch.cuda.empty_cache()
    return model, history


def row_indices(data, rows: pl.DataFrame) -> np.ndarray:
    lookup = {
        (int(ts), int(episode)): index
        for index, (ts, episode) in enumerate(zip(data.ts, data.episode))
    }
    return np.asarray(
        [lookup[(int(row["entry_ts"]), int(row["episode"]))] for row in rows.iter_rows(named=True)],
        dtype=np.int64,
    )


def keep_exact(data, score, threshold: float, mask: np.ndarray, exact: pl.DataFrame) -> pl.DataFrame:
    crossings = set(
        map(
            int,
            first_crossings(data, score, threshold, mask & (data.direction == 1)),
        )
    )
    indices = row_indices(data, exact)
    return exact.filter(pl.Series("gru_agrees", [int(index) in crossings for index in indices]))


def run_case(name: str, train_end: int, validation_month: int, test_month: int, exact: pl.DataFrame) -> dict:
    output = OUTPUT / name
    output.mkdir(parents=True, exist_ok=True)
    train = [
        load_month(month)
        for month in range(202510, train_end + 1)
        if (ROOT / f"artifacts/cache/context_lstm/{month}.npz").is_file()
    ]
    validation = load_month(validation_month)
    test = load_month(test_month)
    start = np.datetime64(
        f"{validation_month // 100:04d}-{validation_month % 100:02d}-01", "ns"
    ).astype(np.int64)
    calibration = validation.ts < start + 15 * 86_400_000_000_000
    model, history = train_model(train, validation, calibration, output)
    device = torch.device("cuda")
    validation_score = predict(model, validation, device)
    test_score = predict(model, test, device)
    threshold = tune_threshold(validation, validation_score, calibration, validation.pnl)

    if name == "current":
        cal_exact = exact.filter(pl.col("split") == "june_calibration")
        conf_exact = exact.filter(pl.col("split") == "june_confirmation")
        test_exact = exact.filter(pl.col("split") == "july")
        kept = [
            keep_exact(validation, validation_score, threshold, calibration, cal_exact),
            keep_exact(validation, validation_score, threshold, ~calibration, conf_exact),
            keep_exact(test, test_score, threshold, np.ones(len(test.ts), dtype=bool), test_exact),
        ]
    else:
        kept = [
            keep_exact(test, test_score, threshold, np.ones(len(test.ts), dtype=bool), exact)
        ]
    combined = pl.concat(kept).sort("entry_ts")
    combined.write_parquet(output / "exact_trades.parquet")
    report = {
        "name": name,
        "train_end": train_end,
        "validation_month": validation_month,
        "test_month": test_month,
        "threshold": threshold,
        "history": history,
        "exact": stats(combined["ctrader_net_pnl_usd"].to_numpy()),
        "splits": {
            split: stats(
                combined.filter(pl.col("split") == split)["ctrader_net_pnl_usd"].to_numpy()
            )
            for split in combined["split"].unique().sort().to_list()
        },
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    del train, validation, test, model
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reports = []
    wf_exact = pl.read_parquet(WF_VOTE8)
    for train_end, validation_month, test_month in FOLDS:
        split = f"test_{test_month}"
        reports.append(
            run_case(
                split,
                train_end,
                validation_month,
                test_month,
                wf_exact.filter(pl.col("split") == split),
            )
        )
    reports.append(
        run_case(
            "current",
            202605,
            202606,
            202607,
            pl.read_parquet(CURRENT_VOTE8),
        )
    )
    early = [report for report in reports if report["name"] != "current"]
    result = {
        "warning": "Post-hoc architecture-diversity veto diagnostic; not prospective selection.",
        "architecture": ARCHITECTURE_DESCRIPTION,
        "walk_forward_exact": {
            "trades": sum(row["exact"]["trades"] for row in early),
            "pnl_usd": sum(row["exact"]["pnl_usd"] for row in early),
            "positive_test_months": sum(row["exact"]["pnl_usd"] > 0 for row in early),
        },
        "cases": reports,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
