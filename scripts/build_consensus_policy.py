from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import polars as pl

ROOT=Path(__file__).resolve().parents[1]
XGB=ROOT/"artifacts"/"models"/"minute_boundary_xgb_v4"/"final_policy"/"ctrader_trades.parquet"
LSTM=ROOT/"artifacts"/"models"/"minute_boundary_lstm_v1"/"ctrader"/"ctrader_trades.parquet"
OUTPUT=ROOT/"artifacts"/"models"/"minute_boundary_consensus_v1"
KEYS=["entry_ts","exit_ts","direction"]

def stats(frame):
    p=frame["ctrader_net_pnl_usd"].to_numpy();path=1000+np.cumsum(p);peak=np.maximum.accumulate(np.r_[1000,path])[:-1];pos=p[p>0].sum();neg=-p[p<0].sum();return {"trades":len(p),"net_pnl_usd":float(p.sum()),"final_bank":float(path[-1]),"win_rate_pct":float((p>0).mean()*100),"average_pnl_usd":float(p.mean()),"profit_factor":float(pos/neg),"max_drawdown_pct":float(np.max((peak-path)/peak)*100)}

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);x=pl.read_parquet(XGB);l=pl.read_parquet(LSTM).select(KEYS).unique();c=x.join(l,on=KEYS,how="inner").sort("entry_ts");c.write_parquet(OUTPUT/"ctrader_trades.parquet");c.select([col for col in c.columns if not col.startswith("ctrader_") and not col.endswith("_age_ms")]).write_parquet(OUTPUT/"selected_trades.parquet");report={"policy":"trade only when XGBoost and ContextLSTM independently select same minute/direction","overall":stats(c),"splits":{s:stats(c.filter(pl.col("split")==s)) for s in c["split"].unique().sort().to_list()}};(OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))

if __name__=="__main__":main()
