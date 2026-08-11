from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import polars as pl

from gc_mbo.backtest import keep_non_overlapping_positions

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"artifacts"/"models"
OUTPUT=BASE/"high_confidence_v1"
KEYS=["entry_ts","exit_ts","direction"]

def stats(frame):
    p=frame["ctrader_net_pnl_usd"].to_numpy();path=1000+np.cumsum(p);peak=np.maximum.accumulate(np.r_[1000,path])[:-1];pos=p[p>0].sum();neg=-p[p<0].sum();return {"trades":len(p),"net_pnl_usd":float(p.sum()),"final_bank":float(path[-1]),"win_rate_pct":float((p>0).mean()*100),"average_pnl_usd":float(p.mean()),"profit_factor":float(pos/neg),"max_drawdown_pct":float(np.max((peak-path)/peak)*100)}

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);seed=pl.read_parquet(BASE/"minute_boundary_lstm_v1"/"seed_consensus_ctrader_trades.parquet").select(KEYS);x=keep_non_overlapping_positions(pl.read_parquet(BASE/"minute_boundary_xgb_v4"/"final_policy"/"ctrader_trades.parquet").join(seed,on=KEYS).sort("entry_ts"));lat=keep_non_overlapping_positions(pl.read_parquet(BASE/"minute_boundary_xgb_v4"/"final_policy"/"latency_1000ms"/"ctrader_trades.parquet").join(seed,on=KEYS).sort("entry_ts"));lat2=keep_non_overlapping_positions(pl.read_parquet(BASE/"minute_boundary_xgb_v4"/"final_policy"/"latency_2000ms"/"ctrader_trades.parquet").join(seed,on=KEYS).sort("entry_ts"));lat5=keep_non_overlapping_positions(pl.read_parquet(BASE/"minute_boundary_xgb_v4"/"final_policy"/"latency_5000ms"/"ctrader_trades.parquet").join(seed,on=KEYS).sort("entry_ts"));x.write_parquet(OUTPUT/"ctrader_trades.parquet");lat.write_parquet(OUTPUT/"latency_1000ms_trades.parquet");lat2.write_parquet(OUTPUT/"latency_2000ms_trades.parquet");lat5.write_parquet(OUTPUT/"latency_5000ms_trades.parquet");x.select([c for c in x.columns if not c.startswith("ctrader_") and not c.endswith("_age_ms")]).write_parquet(OUTPUT/"selected_trades.parquet");report={"policy":"trade only when XGBoost and three independently initialized ContextLSTM models select same minute/direction","execution":"real cTrader BID/ASK plus exact $25 per $1m notional per side commission; fixed 0.01 lot = 1 oz; 120-second exit; one position at a time","base":{"overall":stats(x),"splits":{s:stats(x.filter(pl.col('split')==s)) for s in x['split'].unique().sort().to_list()}},"latency_1000ms":{"overall":stats(lat),"splits":{s:stats(lat.filter(pl.col('split')==s)) for s in lat['split'].unique().sort().to_list()}},"latency_2000ms":{"overall":stats(lat2),"splits":{s:stats(lat2.filter(pl.col('split')==s)) for s in lat2['split'].unique().sort().to_list()}},"latency_5000ms":{"overall":stats(lat5),"splits":{s:stats(lat5.filter(pl.col('split')==s)) for s in lat5['split'].unique().sort().to_list()}}};(OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))

if __name__=="__main__":main()
