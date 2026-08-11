from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from gc_mbo.seventh_l3 import emit_adjudication_and_context, load_l3, orphan_quarantine, sha256
from gc_mbo.sixth_cache import (
    CANDIDATE_DTYPE, CANDIDATE_MAGIC, EPISODE_DTYPE, EPISODE_MAGIC,
    episode_day_weights, load_zstd_rows,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
REPORTS = ROOT / "artifacts/reports"
MODEL_DIR = ROOT / "artifacts/models/seventh_l3_ranking"
MONTHS = (202606, 202607)
SEEDS = (41, 43, 47, 53, 59)
NS_SECOND = 1_000_000_000
PARAMS = dict(
    n_estimators=180, max_depth=6, learning_rate=0.05, subsample=0.82,
    colsample_bytree=0.82, reg_lambda=4.0, objective="binary:logistic",
    eval_metric="logloss", tree_method="hist", device="cuda", n_jobs=4,
    scale_pos_weight=1,
)


def load_all():
    parts, episode_parts, audits = [], [], {}
    offset = 0
    for month in MONTHS:
        c = load_zstd_rows(FEATURES / f"sixth_{month}.candidates.bin.zst", CANDIDATE_DTYPE, CANDIDATE_MAGIC)
        e = load_zstd_rows(FEATURES / f"sixth_{month}.episodes.bin.zst", EPISODE_DTYPE, EPISODE_MAGIC)
        x2 = np.load(FEATURES / f"sixth_{month}.features.npz")["X"].astype(np.float32)
        l3 = load_l3(FEATURES / f"seventh7r_{month}.l3.bin.zst")
        audit = json.loads((REPORTS / f"seventh7r_{month}_replay_audit.json").read_text(encoding="utf-8"))
        audits[month] = audit
        if not (len(c) == len(x2) == len(l3)):
            raise RuntimeError(f"row mismatch {month}: {len(c)}/{len(x2)}/{len(l3)}")
        q = orphan_quarantine(c["decision_ts"], audit)
        episode = c["episode"].astype(np.int64) + offset
        episode_end = e["end"][c["episode"]]
        reason = e["reason"][c["episode"]]
        scheduled_safe = (reason != 2) | (c["decision_ts"] + 30 * NS_SECOND <= episode_end)
        parts.append(dict(
            decision_ts=c["decision_ts"], episode=episode, day=c["day"],
            executed=c["executed"], pnl=c["pnl"], X2=x2, L3=l3,
            quarantine=q, scheduled_safe=scheduled_safe,
        ))
        adjusted = e.copy(); adjusted["episode"] = adjusted["episode"].astype(np.uint32) + offset
        episode_parts.append(adjusted); offset += len(e)
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    return data, np.concatenate(episode_parts), audits


def rolling_folds(days):
    unique = np.unique(days)
    folds = []
    for start in range(15, len(unique), 5):
        calibration = unique[start - 5:start]
        validation = unique[start:start + 5]
        if len(validation): folds.append((unique[:start - 5], calibration, validation))
    if len(folds) < 5: raise RuntimeError(f"only {len(folds)} folds")
    return folds


def score_threshold(data, episodes, score, days, coverage):
    eligible = (np.isin(data["day"], days) & (data["executed"] == 1)
                & data["scheduled_safe"] & ~data["quarantine"] & np.isfinite(score))
    idx = np.flatnonzero(eligible)
    if not len(idx): return np.inf
    ep = data["episode"][idx]
    starts = np.r_[0, np.flatnonzero(ep[1:] != ep[:-1]) + 1]
    maxima = np.maximum.reduceat(score[idx], starts)
    denominator = int(np.sum(np.isin(episodes["day"], days)))
    count = min(max(int(round(denominator * coverage / 100)), 1), len(maxima))
    return float(np.partition(maxima, len(maxima) - count)[len(maxima) - count])


def choose(data, score, days, threshold):
    eligible = (np.isin(data["day"], days) & (data["executed"] == 1)
                & data["scheduled_safe"] & ~data["quarantine"]
                & np.isfinite(score) & (score >= threshold))
    idx = np.flatnonzero(eligible)
    if not len(idx): return idx
    ep = data["episode"][idx]
    return idx[np.r_[True, ep[1:] != ep[:-1]]]


def metrics(data, episodes, chosen, days):
    pnl = data["pnl"][chosen].astype(np.float64)
    denominator = int(np.sum(np.isin(episodes["day"], days)))
    by_day = {int(day): float(pnl[data["day"][chosen] == day].sum()) for day in np.unique(data["day"][chosen])}
    positive = [v for v in by_day.values() if v > 0]
    total = float(pnl.sum())
    best = max(by_day.values(), default=0.0)
    return dict(
        trades=int(len(chosen)), days_with_trades=len(by_day), total_pnl_usd=total,
        pnl_per_trade_usd=float(pnl.mean()) if len(pnl) else 0.0,
        win_rate_pct=float(100 * np.mean(pnl > 0)) if len(pnl) else 0.0,
        original_master_episodes=denominator,
        coverage_pct=float(100 * len(chosen) / max(denominator, 1)),
        pnl_after_best_day_usd=total - best,
        max_positive_day_share=float(max(positive) / sum(positive)) if positive else 1.0,
        pnl_by_day=by_day,
    )


def bootstrap(data, episodes, chosen2, chosen3, days, reps=10_000):
    unique = np.unique(days); pos = {int(d): i for i, d in enumerate(unique)}
    p2 = np.zeros(len(unique)); p3 = np.zeros(len(unique)); n3 = np.zeros(len(unique))
    for i in chosen2: p2[pos[int(data["day"][i])]] += data["pnl"][i]
    for i in chosen3:
        j = pos[int(data["day"][i])]; p3[j] += data["pnl"][i]; n3[j] += 1
    draw = np.random.default_rng(20260807).integers(0, len(unique), size=(reps, len(unique)))
    pnl3 = p3[draw].sum(1); trades3 = n3[draw].sum(1); delta = (p3 - p2)[draw].sum(1)
    return dict(repetitions=reps,
        one_sided_95_lower_b3_pnl_per_trade=float(np.quantile(pnl3 / np.maximum(trades3, 1), 0.05)),
        one_sided_95_lower_b3_minus_b2_total_pnl=float(np.quantile(delta, 0.05)))


def main():
    REPORTS.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    data, episodes, audits = load_all()
    adjudication = emit_adjudication_and_context(ROOT, audits)
    quarantine_rows = int(data["quarantine"].sum())
    affected_episodes = int(len(np.unique(data["episode"][data["quarantine"]])))
    total_fill = sum(a["total_fill_size"] for a in audits.values())
    orphan_fill = sum(a["orphan_fill_size"] for a in audits.values())
    quality = dict(
        state_audit_pass=all(a["implementation_pass"] for a in audits.values()),
        missing_cancel=sum(a["missing_cancel"] for a in audits.values()),
        missing_modify=sum(a["missing_modify"] for a in audits.values()),
        depth_mismatches=sum(a["f_last_l1_mismatches"] + a["cadence_l1_mismatches"] + a["cadence_l5_mismatches"] + a["cadence_l10_mismatches"] for a in audits.values()),
        unintended_trade_fill_mutations=sum(a["trade_fill_book_mutations"] for a in audits.values()),
        nonfinite_features=sum(a["nonfinite_features"] for a in audits.values()),
        adjudication_rows=len(adjudication), valid_missing_fill_rows=int(adjudication["book_valid"].sum()),
        true_orphan_records=int(sum(a["orphan_fill_count"] for a in audits.values())),
        total_fill_volume=int(total_fill), true_orphan_fill_volume=int(orphan_fill),
        true_orphan_fill_volume_pct=float(100 * orphan_fill / total_fill),
        excluded_candidate_rows=quarantine_rows,
        excluded_candidate_pct=float(100 * quarantine_rows / len(data["pnl"])),
        affected_master_episodes=affected_episodes,
        affected_master_episode_pct=float(100 * affected_episodes / len(episodes)),
    )
    limits = (quality["state_audit_pass"] and quality["missing_cancel"] == 0 and quality["missing_modify"] == 0
              and quality["depth_mismatches"] == 0 and quality["unintended_trade_fill_mutations"] == 0
              and quality["nonfinite_features"] == 0 and quality["excluded_candidate_pct"] <= 1
              and quality["affected_master_episode_pct"] <= .1 and quality["true_orphan_fill_volume_pct"] <= .01)
    quality["modeling_allowed"] = bool(limits)
    (REPORTS / "candidate_quarantine_manifest.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    combined_audit = {"protocol": "configs/seventh_protocol_v2.yaml", "quality": quality, "months": audits}
    (REPORTS / "replay_audit_v2.json").write_text(json.dumps(combined_audit, indent=2) + "\n", encoding="utf-8")
    paths = [FEATURES / f"sixth_{m}.features.npz" for m in MONTHS] + [FEATURES / f"seventh7r_{m}.l3.bin.zst" for m in MONTHS]
    feature_manifest = {str(p.relative_to(ROOT)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in paths}
    (REPORTS / "feature_manifest_v2.json").write_text(json.dumps(feature_manifest, indent=2) + "\n", encoding="utf-8")
    if not limits:
        raise RuntimeError(f"7R data-quality stop: {quality}")

    x2 = data.pop("X2"); l3 = data.pop("L3"); x3 = np.concatenate([x2, l3], axis=1)
    target = data["pnl"] > 0.02; executed = data["executed"] == 1
    weights = episode_day_weights(data["episode"], data["day"], executed)
    folds = rolling_folds(episodes["day"]); oof_days = np.concatenate([v for _, _, v in folds])
    results, predictions, chosen_primary, diagnostic_chosen = {}, {}, {}, {}
    for name, X in (("B2", x2), ("B3_L3", x3)):
        pred = np.full(len(target), np.nan, np.float32); selected = []; logs = []
        diag = {level: [] for level in (.5, 2.0, 5.0)}
        for fold_no, (train_days, calibration_days, validation_days) in enumerate(folds, 1):
            train = executed & ~data["quarantine"] & np.isin(data["day"], train_days)
            calibration = np.isin(data["day"], calibration_days)
            validation = np.isin(data["day"], validation_days)
            calibration_score = np.zeros(calibration.sum(), np.float32)
            validation_score = np.zeros(validation.sum(), np.float32)
            for seed in SEEDS:
                model = xgb.XGBClassifier(**PARAMS, random_state=seed)
                model.fit(X[train], target[train].astype(np.uint8), sample_weight=weights[train], verbose=False)
                calibration_score += model.predict_proba(X[calibration])[:, 1] / len(SEEDS)
                validation_score += model.predict_proba(X[validation])[:, 1] / len(SEEDS)
            fold_score = np.full(len(target), np.nan, np.float32)
            fold_score[calibration] = calibration_score; fold_score[validation] = validation_score
            pred[validation] = validation_score
            threshold = score_threshold(data, episodes, fold_score, calibration_days, 1.0)
            pick = choose(data, fold_score, validation_days, threshold); selected.extend(pick.tolist())
            for level in diag:
                t = score_threshold(data, episodes, fold_score, calibration_days, level)
                diag[level].extend(choose(data, fold_score, validation_days, t).tolist())
            logs.append(dict(fold=fold_no, train_days=train_days.tolist(), calibration_days=calibration_days.tolist(), validation_days=validation_days.tolist(), threshold=threshold, validation_trades=len(pick)))
        chosen = np.asarray(selected, dtype=np.int64); predictions[name] = pred; chosen_primary[name] = chosen
        diagnostic_chosen[name] = {str(k): np.asarray(v, dtype=np.int64) for k, v in diag.items()}
        results[name] = {"folds": logs, "primary_1pct": metrics(data, episodes, chosen, oof_days),
                         "diagnostics": {f"{k:g}%": metrics(data, episodes, np.asarray(v, dtype=np.int64), oof_days) for k, v in diag.items()}}
    boot = bootstrap(data, episodes, chosen_primary["B2"], chosen_primary["B3_L3"], oof_days)
    p = results["B3_L3"]["primary_1pct"]
    delta = p["total_pnl_usd"] - results["B2"]["primary_1pct"]["total_pnl_usd"]
    checks = {
        "b3_total_pnl_positive": p["total_pnl_usd"] > 0,
        "b3_pnl_trade_lower95_positive": boot["one_sided_95_lower_b3_pnl_per_trade"] > 0,
        "b3_minus_b2_lower95_positive": boot["one_sided_95_lower_b3_minus_b2_total_pnl"] > 0,
        "at_least_500_trades": p["trades"] >= 500,
        "trades_at_least_15_days": p["days_with_trades"] >= 15,
        "coverage_0_5_to_1_5pct": .5 <= p["coverage_pct"] <= 1.5,
        "positive_after_best_day_removed": p["pnl_after_best_day_usd"] > 0,
        "max_positive_day_share_le_35pct": p["max_positive_day_share"] <= .35,
    }
    report = dict(protocol="configs/seventh_protocol_v2.yaml", status="DEVELOPMENT PASS — future holdout required" if all(checks.values()) else "DEVELOPMENT FAIL",
                  quality=quality, samples={"candidates": len(target), "executed": int(executed.sum()), "positive_label_rate_pct": float(100 * target[executed].mean()), "oof_days": len(np.unique(oof_days))},
                  blocks=results, b3_minus_b2_total_pnl_usd=delta, bootstrap=boot, pass_checks=checks,
                  limitations=["June and July are development-only and already studied", "GC BBO proxy is not cTrader XAUUSD execution", "No future untouched holdout has been opened"])
    (REPORTS / "seventh7r_oof_development.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(dict(decision_ts=data["decision_ts"], episode=data["episode"], day=data["day"], executed=data["executed"], quarantine=data["quarantine"], pnl=data["pnl"], score_b2=predictions["B2"], score_b3_l3=predictions["B3_L3"])).to_parquet(MODEL_DIR / "oof_predictions.parquet", index=False)
    lines = ["# Experiment 7R — true-L3 positive-tail ranking", "", f"Status: **{report['status']}**", "", "| Block | Trades | PnL | PnL/trade | Coverage | Days |", "|---|---:|---:|---:|---:|---:|"]
    for name in ("B2", "B3_L3"):
        m = results[name]["primary_1pct"]; lines.append(f"| {name} | {m['trades']} | ${m['total_pnl_usd']:.2f} | ${m['pnl_per_trade_usd']:.4f} | {m['coverage_pct']:.3f}% | {m['days_with_trades']} |")
    lines += ["", f"B3−B2 total PnL: `${delta:.2f}`.", "", "## Frozen pass checks", ""] + [f"- {'PASS' if ok else 'FAIL'} — {name}" for name, ok in checks.items()]
    (REPORTS / "seventh7r_oof_development.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "quality": quality, "B2": results["B2"]["primary_1pct"], "B3_L3": p, "delta": delta, "bootstrap": boot, "checks": checks}, indent=2))


if __name__ == "__main__": main()
