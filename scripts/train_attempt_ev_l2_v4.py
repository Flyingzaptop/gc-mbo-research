from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import cupy as cp
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score

from audit_fifo_trap_v2 import FEATURES, feature_matrix
from gc_mbo.attempt_ev import (
    ACTION_HORIZON_INDEX,
    ACTION_HORIZONS,
    ACTION_SIDE_INDEX,
    ACTION_SIDES,
    HORIZON_SECONDS,
    LATENCIES_MS,
    TTL_NS,
    AttemptMonth,
    action_design,
    fill_design,
    load_attempt_month,
    select_action,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "reports" / "attempt_ev_l2_v4"
MODEL_DIR = OUT / "models"
CACHE = OUT / "cache"
MONTHS = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605, 202606, 202607]
OOF_MONTHS = [202601, 202602, 202603, 202604, 202605]
TRAIN_FINAL = MONTHS[:8]
DEV_MONTHS = [202606, 202607]
ACTION_COUNT = len(ACTION_SIDES)
DIRECT_ROUNDS = 120
CONDITIONAL_ROUNDS = 160
FILL_ROUNDS = 120


REGRESSION_PARAMS = {
    "objective": "regression_l2",
    "metric": "l2",
    "learning_rate": 0.04,
    "num_leaves": 31,
    "max_depth": 7,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 2.0,
    "max_bin": 63,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 0,
    "seed": 173,
    "feature_fraction_seed": 173,
    "bagging_seed": 173,
}
FILL_PARAMS = {
    **REGRESSION_PARAMS,
    "objective": "binary",
    "metric": "binary_logloss",
    "min_data_in_leaf": 500,
}
DIRECT_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "device": "cuda",
    "max_bin": 63,
    "eta": 0.04,
    "max_depth": 7,
    "min_child_weight": 500.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "lambda": 2.0,
    "seed": 173,
    "nthread": 4,
}


class DirectMemmapIter(xgb.DataIter):
    def __init__(self, x: np.memmap, y: np.memmap, rows: int, batch_rows: int = 250_000):
        super().__init__(cache_prefix=None, release_data=True, on_host=True, min_cache_page_bytes=0)
        self.x = x
        self.y = y
        self.rows = rows
        self.batch_rows = batch_rows
        self.cursor = 0
        self.current_x: cp.ndarray | None = None
        self.current_y: cp.ndarray | None = None

    def reset(self) -> None:
        self.cursor = 0

    def next(self, input_data) -> bool:
        if self.cursor >= self.rows:
            return False
        stop = min(self.cursor + self.batch_rows, self.rows)
        self.current_x = cp.asarray(self.x[self.cursor:stop])
        self.current_y = cp.asarray(self.y[self.cursor:stop])
        input_data(data=self.current_x, label=self.current_y)
        self.cursor = stop
        return True


@dataclass
class FillBundle:
    model: lgb.Booster
    calibration_coef: float
    calibration_intercept: float
    training_base_rate: float
    raw_calibration_rows: int

    def calibrated(self, raw_probability: np.ndarray) -> np.ndarray:
        clipped = np.clip(raw_probability, 1e-6, 1.0 - 1e-6)
        return expit(self.calibration_intercept + self.calibration_coef * logit(clipped))


def load_inputs() -> tuple[dict[int, np.ndarray], np.ndarray, dict[int, AttemptMonth]]:
    features: dict[int, np.ndarray] = {}
    schema: np.ndarray | None = None
    attempts: dict[int, AttemptMonth] = {}
    for month in MONTHS:
        x, columns = feature_matrix(month)
        if schema is None:
            schema = columns
        elif not np.array_equal(schema, columns):
            raise RuntimeError(f"feature schema mismatch in {month}")
        features[month] = x
        attempts[month] = load_attempt_month(FEATURES, OUT, month)
        if len(x) != attempts[month].n_samples:
            raise RuntimeError(f"feature/target row mismatch in {month}")
    assert schema is not None
    return features, schema, attempts


def build_direct_cache(
    features: dict[int, np.ndarray], schema: np.ndarray, attempts: dict[int, AttemptMonth]
) -> tuple[np.memmap, dict[int, np.memmap], dict[int, tuple[int, int]], dict[str, object]]:
    CACHE.mkdir(parents=True, exist_ok=True)
    width = features[TRAIN_FINAL[0]].shape[1] + 2
    rows = sum(len(features[month]) * ACTION_COUNT for month in TRAIN_FINAL)
    design_path = CACHE / "direct_design_train.f32"
    target_paths = {latency: CACHE / f"direct_target_L{latency}.f32" for latency in LATENCIES_MS}
    metadata_path = CACHE / "direct_cache.json"
    expected = {
        "months": TRAIN_FINAL,
        "rows": rows,
        "width": width,
        "action_order": [
            {"side": int(side), "horizon_s": int(horizon)}
            for side, horizon in zip(ACTION_SIDES, ACTION_HORIZONS)
        ],
        "features": schema.tolist(),
    }
    cache_valid = False
    if metadata_path.exists() and design_path.exists() and all(path.exists() for path in target_paths.values()):
        observed = json.loads(metadata_path.read_text(encoding="utf-8"))
        cache_valid = observed == expected
        cache_valid &= design_path.stat().st_size == rows * width * 4
        cache_valid &= all(path.stat().st_size == rows * 4 for path in target_paths.values())
    boundaries: dict[int, tuple[int, int]] = {}
    cursor = 0
    for month in TRAIN_FINAL:
        size = len(features[month]) * ACTION_COUNT
        boundaries[month] = (cursor, cursor + size)
        cursor += size
    if not cache_valid:
        design = np.memmap(design_path, mode="w+", dtype="float32", shape=(rows, width))
        targets = {
            latency: np.memmap(path, mode="w+", dtype="float32", shape=(rows,))
            for latency, path in target_paths.items()
        }
        cursor = 0
        for month in TRAIN_FINAL:
            x = features[month]
            for start in range(0, len(x), 5_000):
                stop = min(start + 5_000, len(x))
                block = action_design(x[start:stop])
                design[cursor : cursor + len(block)] = block
                for latency in LATENCIES_MS:
                    values = attempts[month].action_target(latency)[start:stop].reshape(-1)
                    targets[latency][cursor : cursor + len(block)] = values
                cursor += len(block)
            print(f"direct cache {month}: {cursor:,}/{rows:,}", flush=True)
        design.flush()
        for values in targets.values():
            values.flush()
        metadata_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
        del design, targets
        gc.collect()
    design = np.memmap(design_path, mode="r", dtype="float32", shape=(rows, width))
    targets = {
        latency: np.memmap(path, mode="r", dtype="float32", shape=(rows,))
        for latency, path in target_paths.items()
    }
    return design, targets, boundaries, expected


def fill_training(
    months: list[int], latency: int, features: dict[int, np.ndarray], attempts: dict[int, AttemptMonth]
) -> tuple[np.ndarray, np.ndarray]:
    total = 2 * sum(len(features[month]) for month in months)
    width = features[months[0]].shape[1] + 1
    x_out = np.empty((total, width), dtype=np.float32)
    y_out = np.empty(total, dtype=np.uint8)
    cursor = 0
    for month in months:
        block = fill_design(features[month])
        size = len(block)
        x_out[cursor : cursor + size] = block
        y_out[cursor : cursor + size] = attempts[month].fill(latency).reshape(-1)
        cursor += size
    return x_out, y_out


def conditional_training(
    months: list[int], latency: int, features: dict[int, np.ndarray], attempts: dict[int, AttemptMonth]
) -> tuple[np.ndarray, np.ndarray]:
    counts = [int(attempts[month].fill(latency).sum()) * len(HORIZON_SECONDS) for month in months]
    total = sum(counts)
    width = features[months[0]].shape[1] + 2
    x_out = np.empty((total, width), dtype=np.float32)
    y_out = np.empty(total, dtype=np.float32)
    cursor = 0
    horizon_context = np.log1p(HORIZON_SECONDS) / np.log1p(300.0)
    for month in months:
        fill = attempts[month].fill(latency)
        net = attempts[month].net[latency]
        for side_index, side in enumerate((1, -1)):
            index = np.flatnonzero(fill[:, side_index])
            size = len(index) * len(HORIZON_SECONDS)
            if size == 0:
                continue
            block = np.empty((len(index), len(HORIZON_SECONDS), width), dtype=np.float32)
            block[:, :, :-2] = features[month][index, None, :]
            block[:, :, -2] = side
            block[:, :, -1] = horizon_context[None, :]
            x_out[cursor : cursor + size] = block.reshape(size, width)
            y_out[cursor : cursor + size] = net[index, side_index, :].reshape(-1)
            cursor += size
    if cursor != total:
        raise RuntimeError(f"conditional row mismatch {cursor}/{total}")
    return x_out, y_out


def train_fill_model(x: np.ndarray, y: np.ndarray) -> lgb.Booster:
    dataset = lgb.Dataset(x, label=y, free_raw_data=True)
    return lgb.train(FILL_PARAMS, dataset, num_boost_round=FILL_ROUNDS)


def fit_fill_bundle(
    train_months: list[int], latency: int, features: dict[int, np.ndarray], attempts: dict[int, AttemptMonth]
) -> FillBundle:
    calibration_month = train_months[-1]
    base_months = train_months[:-1]
    x_base, y_base = fill_training(base_months, latency, features, attempts)
    calibration_source = train_fill_model(x_base, y_base)
    del x_base, y_base
    x_cal, y_cal = fill_training([calibration_month], latency, features, attempts)
    raw_cal = calibration_source.predict(x_cal)
    calibration = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
    calibration.fit(logit(np.clip(raw_cal, 1e-6, 1 - 1e-6)).reshape(-1, 1), y_cal)
    del calibration_source, x_cal, raw_cal
    gc.collect()
    x_all, y_all = fill_training(train_months, latency, features, attempts)
    final = train_fill_model(x_all, y_all)
    base_rate = float(y_all.mean())
    rows = int(len(y_cal))
    del x_all, y_all, y_cal
    gc.collect()
    return FillBundle(
        model=final,
        calibration_coef=float(calibration.coef_[0, 0]),
        calibration_intercept=float(calibration.intercept_[0]),
        training_base_rate=base_rate,
        raw_calibration_rows=rows,
    )


def fit_conditional(
    train_months: list[int], latency: int, features: dict[int, np.ndarray], attempts: dict[int, AttemptMonth]
) -> tuple[lgb.Booster, np.ndarray, int]:
    x, y = conditional_training(train_months, latency, features, attempts)
    means = np.zeros(ACTION_COUNT, dtype=np.float64)
    cursor = 0
    for side_index in range(2):
        for horizon_index in range(len(HORIZON_SECONDS)):
            values = []
            for month in train_months:
                mask = attempts[month].fill(latency)[:, side_index]
                values.append(attempts[month].net[latency][mask, side_index, horizon_index])
            joined = np.concatenate(values) if values else np.array([], dtype=np.float32)
            means[cursor] = float(joined.mean()) if len(joined) else 0.0
            cursor += 1
    rows = len(y)
    dataset = lgb.Dataset(x, label=y, free_raw_data=True)
    model = lgb.train(REGRESSION_PARAMS, dataset, num_boost_round=CONDITIONAL_ROUNDS)
    del x, y
    gc.collect()
    return model, means, rows


def direct_action_means(
    train_months: list[int], latency: int, attempts: dict[int, AttemptMonth]
) -> np.ndarray:
    total = np.zeros(ACTION_COUNT, dtype=np.float64)
    count = 0
    for month in train_months:
        values = attempts[month].action_target(latency)
        total += values.sum(axis=0, dtype=np.float64)
        count += len(values)
    return total / max(count, 1)


def predict_eval(
    base: np.ndarray,
    direct_model: xgb.Booster,
    fill_bundle: FillBundle,
    conditional_model: lgb.Booster,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fill_x = fill_design(base)
    raw_fill = fill_bundle.model.predict(fill_x).reshape(len(base), 2)
    calibrated_fill = fill_bundle.calibrated(raw_fill)
    del fill_x
    direct = np.empty((len(base), ACTION_COUNT), dtype=np.float32)
    conditional = np.empty_like(direct)
    for start in range(0, len(base), 10_000):
        stop = min(start + 10_000, len(base))
        design = action_design(base[start:stop])
        # XGBoost transfers this small inference chunk to the GPU internally.  Using a
        # CuPy output here would require a full local CUDA toolkit just to compile the
        # output-copy kernel; training itself remains GPU external-memory.
        direct[start:stop] = direct_model.inplace_predict(design).reshape(
            stop - start, ACTION_COUNT
        )
        conditional[start:stop] = conditional_model.predict(design).reshape(stop - start, ACTION_COUNT)
    return direct, conditional, raw_fill, calibrated_fill


def outcome_arrays(target: AttemptMonth) -> dict[str, np.ndarray]:
    candidates = target.candidates.sort_values("candidate_id")
    ids = candidates.candidate_id.to_numpy(dtype=np.int64)
    if not np.array_equal(ids, np.arange(len(candidates), dtype=np.int64)):
        raise RuntimeError(f"candidate ids are not contiguous for {target.month}")
    outcomes = target.outcomes.sort_values(["candidate_id", "horizon_s"])
    expected_horizons = np.tile(HORIZON_SECONDS, len(candidates))
    if not np.array_equal(outcomes.horizon_s.to_numpy(), expected_horizons):
        raise RuntimeError(f"outcome ordering mismatch for {target.month}")
    return {
        "fill_ts": candidates.fill_ts.to_numpy(dtype=np.uint64),
        "entry_raw": candidates.entry_raw.to_numpy(dtype=np.int64),
        "exit_ts": outcomes.exit_ts.to_numpy(dtype=np.uint64).reshape(-1, len(HORIZON_SECONDS)),
        "exit_raw": outcomes.exit_raw.to_numpy(dtype=np.int64).reshape(-1, len(HORIZON_SECONDS)),
        "net": outcomes.net_usd.to_numpy(dtype=np.float64).reshape(-1, len(HORIZON_SECONDS)),
        "mfe": outcomes.exact_mfe_usd.to_numpy(dtype=np.float64).reshape(-1, len(HORIZON_SECONDS)),
        "mae": outcomes.exact_mae_usd.to_numpy(dtype=np.float64).reshape(-1, len(HORIZON_SECONDS)),
        "reason": outcomes.exit_reason.to_numpy().reshape(-1, len(HORIZON_SECONDS)),
    }


def simulate_sequential(
    phase: str,
    scheme: str,
    latency: int,
    target: AttemptMonth,
    chosen: np.ndarray,
    predicted_score: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, object]]:
    lookup = outcome_arrays(target)
    candidate_matrix = target.candidate_id[latency]
    arrival = target.arrival_ts[latency]
    next_free = 0
    attempts_count = no_fills = skipped_busy = 0
    records: list[dict[str, object]] = []
    for sample in np.flatnonzero(chosen >= 0):
        now = int(arrival[sample])
        if now < next_free:
            skipped_busy += 1
            continue
        action = int(chosen[sample])
        side_index = int(ACTION_SIDE_INDEX[action])
        horizon_index = int(ACTION_HORIZON_INDEX[action])
        side = int(ACTION_SIDES[action])
        horizon_s = int(ACTION_HORIZONS[action])
        attempts_count += 1
        candidate_id = int(candidate_matrix[sample, side_index])
        if candidate_id < 0:
            no_fills += 1
            next_free = now + TTL_NS + latency * 1_000_000
            continue
        fill_ts = int(lookup["fill_ts"][candidate_id])
        exit_ts = int(lookup["exit_ts"][candidate_id, horizon_index])
        next_free = exit_ts
        day = pd.Timestamp(fill_ts, unit="ns", tz="UTC").strftime("%Y-%m-%d")
        week = pd.Timestamp(fill_ts, unit="ns", tz="UTC").strftime("%G-W%V")
        records.append(
            {
                "group_id": f"{phase}_{scheme}_L{latency}",
                "phase": phase,
                "scheme": scheme,
                "month": target.month,
                "latency_ms": latency,
                "sample_index": int(sample),
                "signal_ts": int(target.signal_ts[latency][sample]),
                "arrival_ts": now,
                "fill_ts": fill_ts,
                "exit_ts": exit_ts,
                "side": side,
                "side_name": "long" if side > 0 else "short",
                "horizon_s": horizon_s,
                "candidate_id": candidate_id,
                "predicted_attempt_ev_usd": float(predicted_score[sample]),
                "entry_raw": int(lookup["entry_raw"][candidate_id]),
                "exit_raw": int(lookup["exit_raw"][candidate_id, horizon_index]),
                "net_usd": float(lookup["net"][candidate_id, horizon_index]),
                "exact_mfe_usd": float(lookup["mfe"][candidate_id, horizon_index]),
                "exact_mae_usd": float(lookup["mae"][candidate_id, horizon_index]),
                "exit_reason": str(lookup["reason"][candidate_id, horizon_index]),
                "day": day,
                "week": week,
            }
        )
    ledger = pd.DataFrame(records)
    if len(ledger):
        pnl = ledger.net_usd.to_numpy()
        equity = np.cumsum(pnl)
        peaks = np.maximum.accumulate(np.r_[0.0, equity])[1:]
        daily = ledger.groupby("day").net_usd.sum()
        positive = daily[daily > 0]
        total = float(pnl.sum())
        summary = {
            "fills": int(len(ledger)),
            "net_sum_usd": total,
            "net_ev_per_fill_usd": float(pnl.mean()),
            "win_rate": float((pnl > 0).mean()),
            "positive_day_rate": float((daily > 0).mean()),
            "closed_trade_max_drawdown_usd": float((equity - peaks).min()),
            "worst_exact_mae_usd": float(ledger.exact_mae_usd.min()),
            "top5_day_profit_share": float(daily.nlargest(5).sum() / total) if total > 0 else np.nan,
            "max_positive_day_share": float(positive.max() / positive.sum()) if len(positive) else np.nan,
        }
    else:
        summary = {
            "fills": 0,
            "net_sum_usd": 0.0,
            "net_ev_per_fill_usd": np.nan,
            "win_rate": np.nan,
            "positive_day_rate": np.nan,
            "closed_trade_max_drawdown_usd": 0.0,
            "worst_exact_mae_usd": np.nan,
            "top5_day_profit_share": np.nan,
            "max_positive_day_share": np.nan,
        }
    summary.update(
        {
            "phase": phase,
            "scheme": scheme,
            "month": target.month,
            "latency_ms": latency,
            "positive_sample_decisions": int((chosen >= 0).sum()),
            "no_trade_samples": int((chosen < 0).sum()),
            "attempts": attempts_count,
            "no_fills": no_fills,
            "skipped_busy": skipped_busy,
        }
    )
    return ledger, summary


def decision_frame(
    phase: str,
    scheme: str,
    target: AttemptMonth,
    latency: int,
    chosen: np.ndarray,
    score: np.ndarray,
) -> pd.DataFrame:
    actual = target.action_target(latency)
    row = np.arange(len(chosen))
    selected_actual = np.zeros(len(chosen), dtype=np.float32)
    active = chosen >= 0
    selected_actual[active] = actual[row[active], chosen[active]]
    side = np.zeros(len(chosen), dtype=np.int8)
    horizon = np.zeros(len(chosen), dtype=np.int16)
    side[active] = ACTION_SIDES[chosen[active]]
    horizon[active] = ACTION_HORIZONS[chosen[active]]
    return pd.DataFrame(
        {
            "phase": phase,
            "scheme": scheme,
            "month": target.month,
            "latency_ms": latency,
            "sample_index": row.astype(np.int32),
            "signal_ts": target.signal_ts[latency],
            "arrival_ts": target.arrival_ts[latency],
            "action_index": chosen,
            "side": side,
            "horizon_s": horizon,
            "predicted_attempt_ev_usd": score,
            "realized_attempt_target_usd": selected_actual,
            "no_trade": (~active).astype(np.uint8),
        }
    )


def append_diagnostics(
    phase: str,
    month: int,
    latency: int,
    target: AttemptMonth,
    raw_fill: np.ndarray,
    calibrated_fill: np.ndarray,
    conditional: np.ndarray,
    conditional_means: np.ndarray,
    fill_base_rate: float,
    fill_rows: list[pd.DataFrame],
    conditional_rows: list[pd.DataFrame],
) -> None:
    fill_actual = target.fill(latency)
    n = target.n_samples
    fill_rows.append(
        pd.DataFrame(
            {
                "phase": phase,
                "month": month,
                "latency_ms": latency,
                "sample_index": np.repeat(np.arange(n, dtype=np.int32), 2),
                "side": np.tile(np.array([1, -1], dtype=np.int8), n),
                "actual_fill": fill_actual.reshape(-1).astype(np.uint8),
                "raw_probability": raw_fill.reshape(-1),
                "calibrated_probability": calibrated_fill.reshape(-1),
                "training_base_rate": fill_base_rate,
            }
        )
    )
    mask = np.repeat(fill_actual[:, :, None], len(HORIZON_SECONDS), axis=2).reshape(-1)
    actual = target.action_target(latency).reshape(-1)[mask]
    predicted = conditional.reshape(-1)[mask]
    action = np.tile(np.arange(ACTION_COUNT), n)[mask]
    conditional_rows.append(
        pd.DataFrame(
            {
                "phase": phase,
                "month": month,
                "latency_ms": latency,
                "side": ACTION_SIDES[action],
                "horizon_s": ACTION_HORIZONS[action],
                "actual_net_usd": actual,
                "predicted_net_usd": predicted,
                "constant_train_action_mean_usd": conditional_means[action],
            }
        )
    )


def train_direct_from_dataset(dataset: xgb.QuantileDMatrix, labels: np.ndarray) -> xgb.Booster:
    dataset.set_label(labels)
    return xgb.train(DIRECT_PARAMS, dataset, num_boost_round=DIRECT_ROUNDS, verbose_eval=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    features, schema, attempts = load_inputs()
    design, direct_targets, boundaries, cache_metadata = build_direct_cache(features, schema, attempts)
    (OUT / "feature_schema.json").write_text(
        json.dumps(
            {
                "base_features": schema.tolist(),
                "fill_extra": ["side"],
                "regression_extras": ["side", "log1p_horizon_scaled"],
                "direct_cache": cache_metadata,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    fill_diagnostics: list[pd.DataFrame] = []
    conditional_diagnostics: list[pd.DataFrame] = []
    selection_frames: list[pd.DataFrame] = []
    ledgers: list[pd.DataFrame] = []
    policy_summaries: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    direct_fit_rows: list[dict[str, object]] = []

    phases = [("walk_forward", month, [value for value in TRAIN_FINAL if value < month]) for month in OOF_MONTHS]
    phases.append(("frozen", 0, TRAIN_FINAL))
    for phase, eval_marker, train_months in phases:
        train_end = boundaries[train_months[-1]][1]
        direct_iterator = DirectMemmapIter(
            design,
            direct_targets[LATENCIES_MS[0]],
            train_end,
        )
        direct_dataset = xgb.QuantileDMatrix(
            direct_iterator,
            max_bin=DIRECT_PARAMS["max_bin"],
            nthread=DIRECT_PARAMS["nthread"],
        )
        eval_months = [eval_marker] if phase == "walk_forward" else DEV_MONTHS
        for latency in LATENCIES_MS:
            print(
                f"{phase} L{latency}: train {train_months[0]}..{train_months[-1]} "
                f"({train_end:,} direct rows)",
                flush=True,
            )
            direct_model = train_direct_from_dataset(
                direct_dataset, np.asarray(direct_targets[latency][:train_end])
            )
            fill_bundle = fit_fill_bundle(train_months, latency, features, attempts)
            conditional_model, conditional_means, conditional_training_rows = fit_conditional(
                train_months, latency, features, attempts
            )
            action_means = direct_action_means(train_months, latency, attempts)
            direct_fit_rows.append(
                {
                    "phase": phase,
                    "eval_months": ",".join(map(str, eval_months)),
                    "latency_ms": latency,
                    "train_months": ",".join(map(str, train_months)),
                    "direct_training_rows": train_end,
                    "fill_training_rows": 2 * sum(len(features[m]) for m in train_months),
                    "conditional_training_rows": conditional_training_rows,
                    "fill_calibration_rows": fill_bundle.raw_calibration_rows,
                }
            )
            if phase == "frozen":
                direct_model.save_model(str(MODEL_DIR / f"direct_attempt_l2_L{latency}.json"))
                fill_bundle.model.save_model(str(MODEL_DIR / f"fill_L{latency}.txt"))
                conditional_model.save_model(str(MODEL_DIR / f"conditional_pnl_l2_L{latency}.txt"))
                (MODEL_DIR / f"fill_calibration_L{latency}.json").write_text(
                    json.dumps(
                        {
                            "method": "causal_platt_last_training_month",
                            "coef": fill_bundle.calibration_coef,
                            "intercept": fill_bundle.calibration_intercept,
                            "training_base_rate": fill_bundle.training_base_rate,
                            "train_months": train_months,
                            "calibration_month": train_months[-1],
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                feature_names = schema.tolist() + ["side", "log1p_horizon_scaled"]
                gain = direct_model.get_score(importance_type="gain")
                weight = direct_model.get_score(importance_type="weight")
                importance = pd.DataFrame(
                    {
                        "feature": feature_names,
                        "gain": [float(gain.get(f"f{i}", 0.0)) for i in range(len(feature_names))],
                        "splits": [float(weight.get(f"f{i}", 0.0)) for i in range(len(feature_names))],
                    }
                ).sort_values("gain", ascending=False)
                importance.to_csv(OUT / f"direct_feature_importance_L{latency}.csv", index=False)
            for eval_month in eval_months:
                direct_pred, conditional_pred, raw_fill, calibrated_fill = predict_eval(
                    features[eval_month], direct_model, fill_bundle, conditional_model
                )
                append_diagnostics(
                    phase,
                    eval_month,
                    latency,
                    attempts[eval_month],
                    raw_fill,
                    calibrated_fill,
                    conditional_pred,
                    conditional_means,
                    fill_bundle.training_base_rate,
                    fill_diagnostics,
                    conditional_diagnostics,
                )
                predictions = {
                    "direct_l2": direct_pred,
                    "two_part_l2": conditional_pred
                    * np.repeat(calibrated_fill, len(HORIZON_SECONDS), axis=1),
                    "constant_action_mean": np.broadcast_to(
                        action_means[None, :], direct_pred.shape
                    ),
                }
                policy_summaries.append(
                    {
                        "phase": phase,
                        "scheme": "no_trade",
                        "month": eval_month,
                        "latency_ms": latency,
                        "positive_sample_decisions": 0,
                        "no_trade_samples": attempts[eval_month].n_samples,
                        "attempts": 0,
                        "no_fills": 0,
                        "skipped_busy": 0,
                        "fills": 0,
                        "net_sum_usd": 0.0,
                        "net_ev_per_fill_usd": np.nan,
                        "win_rate": np.nan,
                        "positive_day_rate": np.nan,
                        "closed_trade_max_drawdown_usd": 0.0,
                        "worst_exact_mae_usd": np.nan,
                        "top5_day_profit_share": np.nan,
                        "max_positive_day_share": np.nan,
                    }
                )
                for scheme, prediction in predictions.items():
                    chosen, score = select_action(np.asarray(prediction))
                    ledger, summary = simulate_sequential(
                        phase, scheme, latency, attempts[eval_month], chosen, score
                    )
                    if len(ledger):
                        ledgers.append(ledger)
                    policy_summaries.append(summary)
                    if phase == "frozen":
                        selection_frames.append(
                            decision_frame(
                                phase,
                                scheme,
                                attempts[eval_month],
                                latency,
                                chosen,
                                score,
                            )
                        )
                fold_rows.append(
                    {
                        "phase": phase,
                        "eval_month": eval_month,
                        "latency_ms": latency,
                        "train_months": train_months,
                        "direct_action_means": action_means.tolist(),
                        "conditional_action_means": conditional_means.tolist(),
                        "fill_base_rate": fill_bundle.training_base_rate,
                        "fill_calibration_coef": fill_bundle.calibration_coef,
                        "fill_calibration_intercept": fill_bundle.calibration_intercept,
                    }
                )
                del direct_pred, conditional_pred, raw_fill, calibrated_fill, predictions
                gc.collect()
            del direct_model, fill_bundle, conditional_model
            gc.collect()
        del direct_dataset, direct_iterator
        gc.collect()

    fill_frame = pd.concat(fill_diagnostics, ignore_index=True)
    conditional_frame = pd.concat(conditional_diagnostics, ignore_index=True)
    ledger_frame = pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()
    selection_frame = pd.concat(selection_frames, ignore_index=True)
    fill_frame.to_parquet(OUT / "fill_diagnostics.parquet", index=False)
    conditional_frame.to_parquet(OUT / "conditional_l2_diagnostics.parquet", index=False)
    ledger_frame.to_csv(OUT / "policy_trade_ledger.csv", index=False)
    selection_frame.to_parquet(OUT / "frozen_sample_decisions.parquet", index=False)
    pd.DataFrame(policy_summaries).to_csv(OUT / "policy_summary_by_month.csv", index=False)
    pd.DataFrame(direct_fit_rows).to_csv(OUT / "training_rows.csv", index=False)
    (OUT / "folds.json").write_text(json.dumps(fold_rows, indent=2) + "\n", encoding="utf-8")
    print(
        f"saved diagnostics: fill={len(fill_frame):,}, conditional={len(conditional_frame):,}, "
        f"trades={len(ledger_frame):,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
