from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from gc_mbo.vwap_entry import SIDE_RESOLVED_VWAP, build_candidates
from train_horizon_regressor import first_entries, month_from_path, simulation, tune_threshold
from train_minute_boundary_regressor import DATA, augmented_features, boundary_mask, m1_outcome


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get(
    "WALK_FORWARD_OUTPUT",
    ROOT / "artifacts" / "models" / "minute_boundary_walk_forward",
))
HORIZON = int(os.environ.get("WALK_FORWARD_HORIZON", "120"))
VWAP_FEATURE_SEMANTICS = os.environ.get(
    "VWAP_FEATURE_SEMANTICS", SIDE_RESOLVED_VWAP
)
TARGET_CLIP_USD = 8.0
FOLDS = (
    (202512, 202601, 202602),
    (202602, 202603, 202604),
    (202604, 202605, 202606),
)


def eligible(candidates, pnl):
    hour = (candidates.ts.astype(np.int64) // 3_600_000_000_000) % 24
    return boundary_mask(candidates) & np.isfinite(pnl) & (candidates.retrace_ticks >= 1) & (hour <= 15)


def run_fold(files, train_end, validation_month, test_month):
    xs, ys, names = [], [], None
    for path in files:
        month = month_from_path(path)
        if month > train_end:
            continue
        print(json.dumps({"fold": test_month, "stage": "train_features", "month": month}), flush=True)
        c = build_candidates(path, month, feature_semantics=VWAP_FEATURE_SEMANTICS); x, names = augmented_features(c); pnl, _ = m1_outcome(c, HORIZON)
        mask = boundary_mask(c) & np.isfinite(pnl) & (c.retrace_ticks >= 1)
        xs.append(x[mask]); ys.append(np.clip(pnl[mask], -TARGET_CLIP_USD, TARGET_CLIP_USD))
        del c, x, pnl, mask; gc.collect()
    x_train, y_train = np.concatenate(xs), np.concatenate(ys); del xs, ys
    val_path = next(p for p in files if month_from_path(p) == validation_month)
    val = build_candidates(val_path, validation_month, feature_semantics=VWAP_FEATURE_SEMANTICS); val_x, _ = augmented_features(val); val_pnl, _ = m1_outcome(val, HORIZON)
    valid = eligible(val, val_pnl)
    month_start_ns = np.datetime64(f"{validation_month // 100:04d}-{validation_month % 100:02d}-01", "ns").astype(np.int64)
    cut = month_start_ns + 15 * 86_400_000_000_000
    cal, conf = valid & (val.ts < cut), valid & (val.ts >= cut)
    dtrain = xgb.QuantileDMatrix(x_train, label=y_train, feature_names=list(names), max_bin=256)
    dval = xgb.QuantileDMatrix(val_x[cal], label=np.clip(val_pnl[cal], -TARGET_CLIP_USD, TARGET_CLIP_USD), feature_names=list(names), max_bin=256, ref=dtrain)
    params = {"objective":"reg:squarederror","eval_metric":"rmse","tree_method":"hist","device":"cuda","max_bin":256,"max_depth":7,"min_child_weight":30,"eta":0.035,"subsample":0.8,"colsample_bytree":0.85,"lambda":8.0,"alpha":0.5,"seed":100+test_month%100}
    booster = xgb.train(params,dtrain,num_boost_round=1200,evals=[(dval,"cal")],early_stopping_rounds=80,verbose_eval=100)
    end = int(booster.best_iteration)+1; score=booster.inplace_predict(val_x,iteration_range=(0,end)); threshold,_=tune_threshold(val,val_pnl,score,cal)
    cal_sel=first_entries(val,score,threshold,cal);conf_sel=first_entries(val,score,threshold,conf)
    del x_train,y_train,dtrain,dval,val_x;gc.collect()
    test_path=next(p for p in files if month_from_path(p)==test_month);test=build_candidates(test_path,test_month,feature_semantics=VWAP_FEATURE_SEMANTICS);test_x,_=augmented_features(test);test_pnl,_=m1_outcome(test,HORIZON);test_valid=eligible(test,test_pnl);test_score=booster.inplace_predict(test_x,iteration_range=(0,end));test_sel=first_entries(test,test_score,threshold,test_valid)
    pl.DataFrame({"split":np.repeat(f"test_{test_month}",len(test_sel)),"entry_ts":test.ts[test_sel],"exit_ts":test.ts[test_sel]+HORIZON*1_000_000_000,"direction":test.direction[test_sel],"m1_proxy_pnl_usd":test_pnl[test_sel],"model_score":test_score[test_sel],"episode":test.episode[test_sel],"retrace_ticks":test.retrace_ticks[test_sel],"armed_wait_seconds":test.armed_wait_seconds[test_sel]}).write_parquet(OUTPUT/f"test_{test_month}_trades.parquet")
    return {"train_end":train_end,"validation_month":validation_month,"test_month":test_month,"best_iteration":end-1,"threshold":threshold,"calibration":simulation(val_pnl,cal_sel),"confirmation":simulation(val_pnl,conf_sel),"test":simulation(test_pnl,test_sel)}


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);files=sorted(DATA.glob("*.cadence.bin.zst"));reports=[]
    for fold in FOLDS:
        reports.append(run_fold(files,*fold));gc.collect()
    report={"model":"expanding-window XGBoost walk-forward","feature_semantics":VWAP_FEATURE_SEMANTICS,"fixed_policy":{"horizon_seconds":HORIZON,"allowed_utc_hours":"00:00 through 15:59"},"folds":reports}
    (OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))


if __name__=="__main__":main()
