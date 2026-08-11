from __future__ import annotations

import gc, json
from pathlib import Path
import numpy as np
import xgboost as xgb

from gc_mbo.vwap_entry import build_candidates
from train_horizon_regressor import first_entries, month_from_path, simulation, tune_threshold
from train_minute_boundary_regressor import DATA, JUNE_CUT_NS, augmented_features, boundary_mask, m1_outcome

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"artifacts"/"models"/"minute_boundary_window_ablation"
STARTS=(202510,202601,202603,202604,202605)

def eligible(c,pnl):
    hour=(c.ts.astype(np.int64)//3_600_000_000_000)%24
    return boundary_mask(c)&np.isfinite(pnl)&(c.retrace_ticks>=1)&(hour<=15)

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);files=sorted(DATA.glob("*.cadence.bin.zst"));monthly={};names=None
    for path in files:
        m=month_from_path(path)
        if m>202605:continue
        print(json.dumps({"stage":"features","month":m}),flush=True);c=build_candidates(path,m);x,names=augmented_features(c);pnl,_=m1_outcome(c,120);mask=boundary_mask(c)&np.isfinite(pnl)&(c.retrace_ticks>=1);monthly[m]=(x[mask],np.clip(pnl[mask],-8,8));del c,x,pnl;gc.collect()
    vp=next(p for p in files if month_from_path(p)==202606);v=build_candidates(vp,202606);vx,_=augmented_features(v);vpnl,_=m1_outcome(v,120);ve=eligible(v,vpnl);cal=ve&(v.ts<JUNE_CUT_NS);conf=ve&(v.ts>=JUNE_CUT_NS)
    tp=next(p for p in files if month_from_path(p)==202607);t=build_candidates(tp,202607);tx,_=augmented_features(t);tpnl,_=m1_outcome(t,120);te=eligible(t,tpnl)
    reports={};predictions=[]
    for start in STARTS:
        months=[m for m in monthly if start<=m<=202605];xt=np.concatenate([monthly[m][0] for m in months]);yt=np.concatenate([monthly[m][1] for m in months]);dt=xgb.QuantileDMatrix(xt,label=yt,feature_names=list(names),max_bin=256);dv=xgb.QuantileDMatrix(vx[cal],label=np.clip(vpnl[cal],-8,8),feature_names=list(names),max_bin=256,ref=dt)
        params={"objective":"reg:squarederror","eval_metric":"rmse","tree_method":"hist","device":"cuda","max_bin":256,"max_depth":7,"min_child_weight":30,"eta":.035,"subsample":.8,"colsample_bytree":.85,"lambda":8.,"alpha":.5,"seed":start%1000}
        print(json.dumps({"stage":"train","start":start,"rows":len(yt)}),flush=True);b=xgb.train(params,dt,num_boost_round=1200,evals=[(dv,"cal")],early_stopping_rounds=80,verbose_eval=100);end=b.best_iteration+1;b.save_model(OUTPUT/f"model_{start}.ubj");vs=b.inplace_predict(vx,iteration_range=(0,end));ts=b.inplace_predict(tx,iteration_range=(0,end));thr,_=tune_threshold(v,vpnl,vs,cal);cs=first_entries(v,vs,thr,cal);fs=first_entries(v,vs,thr,conf);js=first_entries(t,ts,thr,te);reports[start]={"train_months":months,"best_iteration":int(b.best_iteration),"threshold":thr,"calibration":simulation(vpnl,cs),"confirmation":simulation(vpnl,fs),"test":simulation(tpnl,js)};predictions.append((start,vs,ts));del xt,yt,dt,dv,b;gc.collect()
    # Equal-weight ensemble across history windows.
    vs=np.mean([x[1] for x in predictions],axis=0);ts=np.mean([x[2] for x in predictions],axis=0);thr,_=tune_threshold(v,vpnl,vs,cal);cs=first_entries(v,vs,thr,cal);fs=first_entries(v,vs,thr,conf);js=first_entries(t,ts,thr,te)
    report={"windows":reports,"equal_weight_ensemble":{"threshold":thr,"calibration":simulation(vpnl,cs),"confirmation":simulation(vpnl,fs),"test":simulation(tpnl,js)}};(OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))

if __name__=="__main__":main()
