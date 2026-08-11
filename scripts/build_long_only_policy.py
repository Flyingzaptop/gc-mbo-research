from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import polars as pl

from gc_mbo.backtest import keep_non_overlapping_positions

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"artifacts"/"models"/"minute_boundary_xgb_v4"/"final_policy"
OUTPUT=ROOT/"artifacts"/"models"/"long_only_xgb_v1"

def stats(d):
    p=d["ctrader_net_pnl_usd"].to_numpy();path=1000+np.cumsum(p);peak=np.maximum.accumulate(np.r_[1000,path])[:-1];pos=p[p>0].sum();neg=-p[p<0].sum();return {"trades":len(p),"net_pnl_usd":float(p.sum()),"final_bank":float(path[-1]),"win_rate_pct":float((p>0).mean()*100),"average_pnl_usd":float(p.mean()),"profit_factor":float(pos/neg),"max_drawdown_pct":float(np.max((peak-path)/peak)*100)}

def scenario(path):
    d=pl.read_parquet(path).filter(pl.col("direction")==1).sort("entry_ts");d=keep_non_overlapping_positions(d);return d,{"overall":stats(d),"splits":{s:stats(d.filter(pl.col('split')==s)) for s in d['split'].unique().sort().to_list()}}

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);base,base_m=scenario(SOURCE/"ctrader_trades.parquet");s1,m1=scenario(SOURCE/"latency_1000ms"/"ctrader_trades.parquet");s2,m2=scenario(SOURCE/"latency_2000ms"/"ctrader_trades.parquet");s5,m5=scenario(SOURCE/"latency_5000ms"/"ctrader_trades.parquet");base.write_parquet(OUTPUT/"ctrader_trades.parquet");s1.write_parquet(OUTPUT/"latency_1000ms_trades.parquet");s2.write_parquet(OUTPUT/"latency_2000ms_trades.parquet");s5.write_parquet(OUTPUT/"latency_5000ms_trades.parquet");base.select([c for c in base.columns if not c.startswith('ctrader_') and not c.endswith('_age_ms')]).write_parquet(OUTPUT/"selected_trades.parquet");report={"policy":"XGBoost minute-boundary policy, LONG signals only","base":base_m,"latency_1000ms":m1,"latency_2000ms":m2,"latency_5000ms":m5};(OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))

if __name__=="__main__":main()
