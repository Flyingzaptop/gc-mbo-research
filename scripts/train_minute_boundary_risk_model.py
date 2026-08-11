from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from gc_mbo.vwap_entry import build_candidates
from train_horizon_regressor import first_entries, month_from_path, simulation, tune_threshold
from train_minute_boundary_regressor import (
    DATA,
    JUNE_CUT_NS,
    augmented_features,
    boundary_mask,
    m1_outcome,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "models" / "minute_boundary_xgb_v6_risk"
HORIZON = 120
TAIL_USD = -2.0


def eligible(candidates, pnl: np.ndarray) -> np.ndarray:
    hour = (candidates.ts.astype(np.int64) // 3_600_000_000_000) % 24
    return boundary_mask(candidates) & np.isfinite(pnl) & (candidates.retrace_ticks >= 1.0) & (hour <= 15)


def train_head(name, labels, x_train, val_x, val_mask, val_labels, names, seed):
    positives = max(float(labels.sum()), 1.0)
    dtrain = xgb.QuantileDMatrix(x_train, label=labels, feature_names=list(names), max_bin=256)
    dval = xgb.QuantileDMatrix(val_x[val_mask], label=val_labels, feature_names=list(names), max_bin=256, ref=dtrain)
    params = {
        "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "device": "cuda",
        "max_bin": 256, "max_depth": 7, "min_child_weight": 35, "eta": 0.035,
        "subsample": 0.8, "colsample_bytree": 0.85, "lambda": 6.0, "alpha": 0.4,
        "scale_pos_weight": float((len(labels) - positives) / positives), "seed": seed,
    }
    booster = xgb.train(params, dtrain, num_boost_round=1000, evals=[(dval, "cal")], early_stopping_rounds=70, verbose_eval=100)
    booster.save_model(OUTPUT / f"{name}.ubj")
    return booster, int(booster.best_iteration) + 1


def frame(c, pnl, exit_ts, score, selected, split):
    split_values = np.repeat(split, len(selected)) if isinstance(split, str) else split
    return pl.DataFrame({
        "split": split_values, "entry_ts": c.ts[selected], "exit_ts": exit_ts[selected],
        "direction": c.direction[selected], "m1_proxy_pnl_usd": pnl[selected],
        "model_score": score[selected], "episode": c.episode[selected],
        "retrace_ticks": c.retrace_ticks[selected], "armed_wait_seconds": c.armed_wait_seconds[selected],
    })


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA.glob("*.cadence.bin.zst"))
    train_files = [p for p in files if month_from_path(p) <= 202605]
    validation_file = next(p for p in files if month_from_path(p) == 202606)
    test_file = next(p for p in files if month_from_path(p) == 202607)
    xs, pnls, names = [], [], None
    for path in train_files:
        month = month_from_path(path); print(json.dumps({"stage":"features","month":month}),flush=True)
        c=build_candidates(path,month); x,names=augmented_features(c); pnl,_=m1_outcome(c,HORIZON)
        mask=boundary_mask(c)&np.isfinite(pnl)&(c.retrace_ticks>=1.0); xs.append(x[mask]);pnls.append(pnl[mask])
        del c,x,pnl,mask;gc.collect()
    x_train=np.concatenate(xs);train_pnl=np.concatenate(pnls);del xs,pnls
    val=build_candidates(validation_file,202606);val_x,_=augmented_features(val);val_pnl,val_exit=m1_outcome(val,HORIZON)
    valid=eligible(val,val_pnl);cal=valid&(val.ts<JUNE_CUT_NS);conf=valid&(val.ts>=JUNE_CUT_NS)
    win_model,win_iter=train_head("win",(train_pnl>0).astype(np.float32),x_train,val_x,cal,(val_pnl[cal]>0).astype(np.float32),names,211)
    tail_model,tail_iter=train_head("tail",(train_pnl<TAIL_USD).astype(np.float32),x_train,val_x,cal,(val_pnl[cal]<TAIL_USD).astype(np.float32),names,223)
    win=win_model.inplace_predict(val_x,iteration_range=(0,win_iter));tail=tail_model.inplace_predict(val_x,iteration_range=(0,tail_iter))
    choices=[]
    for penalty in (0.0,0.25,0.5,0.75,1.0,1.5,2.0,3.0):
        score=win-penalty*tail;threshold,grid=tune_threshold(val,val_pnl,score,cal);sel=first_entries(val,score,threshold,cal)
        choices.append((simulation(val_pnl,sel)["pnl_usd"],penalty,threshold,grid))
    _,penalty,threshold,grid=max(choices,key=lambda x:x[0]);score=win-penalty*tail
    cal_sel=first_entries(val,score,threshold,cal);conf_sel=first_entries(val,score,threshold,conf)
    selected=np.r_[cal_sel,conf_sel];split=np.where(val.ts[selected]<JUNE_CUT_NS,"june_calibration","june_confirmation")
    frame(val,val_pnl,val_exit,score,selected,split).write_parquet(OUTPUT/"june_selected_trades.parquet")
    test=build_candidates(test_file,202607);test_x,_=augmented_features(test);test_pnl,test_exit=m1_outcome(test,HORIZON);test_valid=eligible(test,test_pnl)
    win_test=win_model.inplace_predict(test_x,iteration_range=(0,win_iter));tail_test=tail_model.inplace_predict(test_x,iteration_range=(0,tail_iter));test_score=win_test-penalty*tail_test
    test_sel=first_entries(test,test_score,threshold,test_valid);frame(test,test_pnl,test_exit,test_score,test_sel,"july").write_parquet(OUTPUT/"july_selected_trades.parquet")
    report={"model":"win probability minus tail-loss probability","tail_usd":TAIL_USD,"penalty":penalty,"threshold":threshold,"best_iterations":{"win":win_iter,"tail":tail_iter},"june_calibration":simulation(val_pnl,cal_sel),"june_confirmation":simulation(val_pnl,conf_sel),"july_test":simulation(test_pnl,test_sel),"threshold_grid":grid}
    (OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k!="threshold_grid"},indent=2))


if __name__ == "__main__": main()
