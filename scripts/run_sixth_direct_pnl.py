from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from gc_mbo.sixth_cache import (
    CANDIDATE_DTYPE,
    CANDIDATE_MAGIC,
    EPISODE_DTYPE,
    EPISODE_MAGIC,
    build_features,
    episode_day_weights,
    load_zstd_rows,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
REPORTS = ROOT / "artifacts/reports"
MODEL_DIR = ROOT / "artifacts/models/sixth_direct_pnl"
MONTHS = (202606, 202607)
SEEDS = (41, 43, 47, 53, 59)
BLOCKS = {"B0": 15, "B2": 37}
THRESHOLD = 0.02
NS_SECOND = 1_000_000_000
PARAMS = {
    "n_estimators": 180,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.82,
    "colsample_bytree": 0.82,
    "reg_lambda": 4.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "device": "cuda",
    "n_jobs": 4,
}


def cadence_path(month: int) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.cadence.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(f"cadence path for {month}: {paths}")
    return paths[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_month(month: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    candidate_path = FEATURES / f"sixth_{month}.candidates.bin.zst"
    episode_path = FEATURES / f"sixth_{month}.episodes.bin.zst"
    candidates = load_zstd_rows(candidate_path, CANDIDATE_DTYPE, CANDIDATE_MAGIC)
    episodes = load_zstd_rows(episode_path, EPISODE_DTYPE, EPISODE_MAGIC)
    feature_path = FEATURES / f"sixth_{month}.features.npz"
    if feature_path.exists():
        saved = np.load(feature_path)
        X = saved["X"]
    else:
        X, cadence_index = build_features(candidates, cadence_path(month))
        np.savez_compressed(feature_path, X=X, cadence_index=cadence_index)
    if len(X) != len(candidates):
        raise RuntimeError("feature/candidate length mismatch")
    episode_end = episodes["end"][candidates["episode"]]
    episode_reason = episodes["reason"][candidates["episode"]]
    scheduled_safe = (episode_reason != 2) | (candidates["decision_ts"] + 30 * NS_SECOND <= episode_end)
    data = {name: candidates[name] for name in candidates.dtype.names if not name.startswith("_")}
    data["X"] = X
    data["scheduled_safe"] = scheduled_safe
    return data, episodes


def combine() -> tuple[dict[str, np.ndarray], np.ndarray]:
    parts: list[dict[str, np.ndarray]] = []
    episode_parts = []
    offset = 0
    for month in MONTHS:
        data, episodes = load_month(month)
        data["episode"] = data["episode"].astype(np.int64) + offset
        adjusted = episodes.copy()
        adjusted["episode"] = adjusted["episode"].astype(np.uint32) + offset
        parts.append(data)
        episode_parts.append(adjusted)
        offset += len(episodes)
    keys = parts[0].keys()
    return {key: np.concatenate([part[key] for part in parts]) for key in keys}, np.concatenate(episode_parts)


def folds(days: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    unique = np.unique(days)
    output = []
    for start in range(14, len(unique), 7):
        validation = unique[start : start + 7]
        if len(validation) == 0:
            break
        output.append((unique[:start], validation))
    if len(output) < 5:
        raise RuntimeError(f"only {len(output)} rolling-origin folds")
    return output


def fit_oof(data: dict[str, np.ndarray], block: str, split) -> tuple[np.ndarray, list[dict]]:
    end = BLOCKS[block]
    prediction = np.full(len(data["pnl"]), np.nan, dtype=np.float32)
    logs = []
    executed = data["executed"] == 1
    weights = episode_day_weights(data["episode"], data["day"], executed)
    for number, (train_days, validation_days) in enumerate(split, 1):
        train = executed & np.isin(data["day"], train_days)
        validation = np.isin(data["day"], validation_days)
        models = []
        fold_predictions = []
        for seed in SEEDS:
            model = xgb.XGBRegressor(**PARAMS, random_state=seed)
            model.fit(data["X"][train, :end], data["pnl"][train], sample_weight=weights[train], verbose=False)
            fold_predictions.append(model.predict(data["X"][validation, :end]))
            models.append(model)
        prediction[validation] = np.mean(fold_predictions, axis=0)
        valid_exec = validation & executed
        rmse = float(np.sqrt(np.average((prediction[valid_exec] - data["pnl"][valid_exec]) ** 2, weights=weights[valid_exec])))
        logs.append({"fold": number, "train_days": train_days.tolist(), "validation_days": validation_days.tolist(), "weighted_rmse": rmse})
    return prediction, logs


def affine_calibration(raw: np.ndarray, y: np.ndarray, weight: np.ndarray, use: np.ndarray) -> tuple[float, float]:
    x = raw[use].astype(np.float64)
    target = y[use].astype(np.float64)
    w = weight[use].astype(np.float64)
    design = np.column_stack([np.ones(len(x)), x])
    root = np.sqrt(w)
    coefficient = np.linalg.lstsq(design * root[:, None], target * root, rcond=None)[0]
    return float(coefficient[0]), float(coefficient[1])


def first_trade_policy(data, score: np.ndarray, available: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    signal = available & data["scheduled_safe"] & (data["executed"] == 1) & (score > threshold)
    index = np.flatnonzero(signal)
    if len(index) == 0:
        return index
    episode = data["episode"][index]
    return index[np.r_[True, episode[1:] != episode[:-1]]]


def policy_metrics(data, episodes, chosen: np.ndarray, available_days: np.ndarray) -> dict:
    pnl = data["pnl"][chosen]
    validation_episode = np.isin(episodes["day"], available_days)
    denominator = int(np.sum(validation_episode))
    return {
        "trades": int(len(chosen)),
        "days_with_trades": int(len(np.unique(data["day"][chosen]))) if len(chosen) else 0,
        "total_pnl_usd": float(np.sum(pnl)),
        "mean_pnl_usd": float(np.mean(pnl)) if len(pnl) else 0.0,
        "win_rate_pct": float(100 * np.mean(pnl > 0)) if len(pnl) else 0.0,
        "original_master_episodes": denominator,
        "pnl_per_original_episode_usd": float(np.sum(pnl) / max(denominator, 1)),
        "coverage_pct": float(100 * len(chosen) / max(denominator, 1)),
    }


def fixed_coverage(data, score, available, episodes, levels=(0.5, 1, 2, 5)) -> dict:
    output = {}
    valid = available & data["scheduled_safe"] & (data["executed"] == 1) & np.isfinite(score)
    index = np.flatnonzero(valid)
    candidate_episode = data["episode"][index]
    starts = np.r_[0, np.flatnonzero(candidate_episode[1:] != candidate_episode[:-1]) + 1]
    episode_max = np.maximum.reduceat(score[index], starts)
    denominator = int(np.sum(np.isin(episodes["day"], np.unique(data["day"][available]))))
    for coverage in levels:
        count = min(max(int(np.ceil(denominator * coverage / 100)), 1), len(episode_max))
        threshold = float(np.partition(episode_max, len(episode_max) - count)[len(episode_max) - count])
        chosen = first_trade_policy(data, score, available, np.nextafter(threshold, -np.inf))
        output[f"{coverage:g}%"] = {"score_threshold": threshold, **policy_metrics(data, episodes, chosen, np.unique(data["day"][available]))}
    return output


def oracle_coverage(data, available, episodes, levels=(0.5, 1, 2, 5)) -> dict:
    valid = available & data["scheduled_safe"] & (data["executed"] == 1)
    index = np.flatnonzero(valid)
    candidate_episode = data["episode"][index]
    starts = np.r_[0, np.flatnonzero(candidate_episode[1:] != candidate_episode[:-1]) + 1]
    ends = np.r_[starts[1:], len(index)]
    best = np.asarray([group[np.argmax(data["pnl"][group])] for group in (index[left:right] for left, right in zip(starts, ends, strict=True))])
    best = best[data["pnl"][best] > 0]
    order = best[np.argsort(data["pnl"][best])[::-1]]
    denominator = int(np.sum(np.isin(episodes["day"], np.unique(data["day"][available]))))
    output = {}
    for coverage in levels:
        count = min(max(int(np.ceil(denominator * coverage / 100)), 1), len(order))
        chosen = np.sort(order[:count])
        output[f"{coverage:g}%"] = policy_metrics(data, episodes, chosen, np.unique(data["day"][available]))
    return output


def bootstrap(data, episodes, chosen_b0, chosen_b2, oof_days, repetitions=10_000) -> dict:
    days = np.unique(oof_days)
    day_index = {int(day): i for i, day in enumerate(days)}
    pnl0 = np.zeros(len(days)); pnl2 = np.zeros(len(days)); trades2 = np.zeros(len(days)); episode_count = np.zeros(len(days))
    for idx in chosen_b0: pnl0[day_index[int(data["day"][idx])]] += data["pnl"][idx]
    for idx in chosen_b2:
        pos = day_index[int(data["day"][idx])]; pnl2[pos] += data["pnl"][idx]; trades2[pos] += 1
    for day, count in zip(*np.unique(episodes["day"][np.isin(episodes["day"], days)], return_counts=True)):
        episode_count[day_index[int(day)]] = count
    draw = np.random.default_rng(20260807).integers(0, len(days), size=(repetitions, len(days)))
    sample_pnl2 = pnl2[draw].sum(axis=1); sample_trades = trades2[draw].sum(axis=1); sample_episodes = episode_count[draw].sum(axis=1)
    pnl_trade = sample_pnl2 / np.maximum(sample_trades, 1); pnl_episode = sample_pnl2 / np.maximum(sample_episodes, 1)
    paired = (pnl2 - pnl0)[draw].sum(axis=1)
    return {
        "repetitions": repetitions,
        "one_sided_95_lower_pnl_per_trade": float(np.quantile(pnl_trade, 0.05)),
        "one_sided_95_lower_pnl_per_original_episode": float(np.quantile(pnl_episode, 0.05)),
        "one_sided_95_lower_total_pnl_b2_minus_b0": float(np.quantile(paired, 0.05)),
    }


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    data, episodes = combine()
    split = folds(data["day"])
    oof_days = np.concatenate([validation for _, validation in split])
    available = np.isin(data["day"], oof_days)
    executed = data["executed"] == 1
    weight = episode_day_weights(data["episode"], data["day"], executed)
    results = {}
    predictions = {}
    chosen = {}
    for block in BLOCKS:
        raw, fold_log = fit_oof(data, block, split)
        calibration_use = available & executed & np.isfinite(raw)
        intercept, slope = affine_calibration(raw, data["pnl"], weight, calibration_use)
        calibrated = intercept + slope * raw
        selected = first_trade_policy(data, calibrated, available)
        predictions[block] = calibrated; chosen[block] = selected
        quantile_values = calibrated[available & data["scheduled_safe"] & np.isfinite(calibrated)]
        results[block] = {
            "folds": fold_log,
            "calibration": {"intercept": intercept, "slope": slope},
            "score": {
                "max": float(np.max(quantile_values)),
                "p99": float(np.quantile(quantile_values, 0.99)),
                "p99_9": float(np.quantile(quantile_values, 0.999)),
                "p99_99": float(np.quantile(quantile_values, 0.9999)),
                "count_gt_0": int(np.sum(quantile_values > 0)),
                "count_gt_0_02": int(np.sum(quantile_values > THRESHOLD)),
            },
            "policy": policy_metrics(data, episodes, selected, oof_days),
            "fixed_coverage": fixed_coverage(data, calibrated, available, episodes),
        }
    random_score = np.random.default_rng(20260808).standard_normal(len(data["pnl"]))
    diagnostics = {
        "random": fixed_coverage(data, random_score, available, episodes),
        "selective_oracle": oracle_coverage(data, available, episodes),
    }
    eligible_episode = np.unique(data["episode"])
    eligible_pct = float(100 * len(eligible_episode) / len(episodes))
    boot = bootstrap(data, episodes, chosen["B0"], chosen["B2"], oof_days)
    failure_reasons = []
    if results["B2"]["score"]["max"] <= THRESHOLD: failure_reasons.append("max calibrated OOF EV <= $0.02")
    if results["B2"]["policy"]["trades"] == 0: failure_reasons.append("B2 policy opened zero trades")
    if results["B2"]["policy"]["total_pnl_usd"] <= 0: failure_reasons.append("B2 OOF total PnL <= 0")
    if results["B2"]["policy"]["total_pnl_usd"] <= results["B0"]["policy"]["total_pnl_usd"]: failure_reasons.append("B2 OOF total PnL <= B0")
    if eligible_pct < 1: failure_reasons.append("eligible master episode coverage < 1%")
    report = {
        "protocol": "configs/sixth_protocol.yaml",
        "status": "DEVELOPMENT FAIL" if failure_reasons else "DEVELOPMENT PASS — future holdout required",
        "failure_reasons": failure_reasons,
        "samples": {"candidates": len(data["pnl"]), "executed_candidates": int(np.sum(executed)), "master_episodes": len(episodes), "eligible_episode_pct": eligible_pct, "oof_days": len(np.unique(oof_days))},
        "blocks": results,
        "diagnostics": diagnostics,
        "bootstrap": boot,
        "limitations": ["June and July are development-only and already studied", "GC BBO capacity proxy is not cTrader XAUUSD execution", "No future untouched holdout has been opened"],
    }
    (REPORTS / "sixth_oof_development.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    frame = pd.DataFrame({"decision_ts": data["decision_ts"], "episode": data["episode"], "day": data["day"], "executed": data["executed"], "pnl": data["pnl"], "oof": available, "prediction_b0": predictions["B0"], "prediction_b2": predictions["B2"]})
    frame.to_parquet(MODEL_DIR / "oof_predictions.parquet", index=False)
    (REPORTS / "sixth_model_params.json").write_text(json.dumps({"blocks": BLOCKS, "seeds": SEEDS, "params": PARAMS, "threshold": THRESHOLD}, indent=2) + "\n", encoding="utf-8")
    feature_manifest = {str(month): {name: {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path), "bytes": path.stat().st_size} for name, path in {
        "candidates": FEATURES / f"sixth_{month}.candidates.bin.zst", "episodes": FEATURES / f"sixth_{month}.episodes.bin.zst", "features": FEATURES / f"sixth_{month}.features.npz"}.items()} for month in MONTHS}
    (REPORTS / "sixth_feature_manifest.json").write_text(json.dumps(feature_manifest, indent=2) + "\n", encoding="utf-8")
    lines = ["# Experiment 6 — direct executable 8t/4t OOF", "", f"Status: **{report['status']}**", "", f"Candidates: `{len(data['pnl']):,}`; executed: `{int(np.sum(executed)):,}`; master episodes: `{len(episodes):,}`; eligible episode coverage: `{eligible_pct:.2f}%`.", "", "| Block | Trades | Total PnL | PnL/trade | Coverage | Max EV |", "|---|---:|---:|---:|---:|---:|"]
    for block in BLOCKS:
        p = results[block]["policy"]; s = results[block]["score"]
        lines.append(f"| {block} | {p['trades']} | ${p['total_pnl_usd']:.2f} | ${p['mean_pnl_usd']:.4f} | {p['coverage_pct']:.3f}% | ${s['max']:.4f} |")
    lines.extend(["", "## Frozen stop conditions", ""] + ([f"- {reason}" for reason in failure_reasons] if failure_reasons else ["- None triggered; future untouched holdout is required."]) + ["", "## Bootstrap", "", f"- B2 PnL/trade one-sided 95% lower bound: `${boot['one_sided_95_lower_pnl_per_trade']:.4f}`", f"- B2−B0 total-PnL one-sided 95% lower bound: `${boot['one_sided_95_lower_total_pnl_b2_minus_b0']:.2f}`", "", "## Limits", "", *[f"- {item}" for item in report["limitations"]]])
    (REPORTS / "sixth_oof_development.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "failure_reasons": failure_reasons, "B0": results["B0"]["policy"], "B2": results["B2"]["policy"], "bootstrap": boot}, indent=2))


if __name__ == "__main__":
    main()
