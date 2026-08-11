from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xgboost as xgb

from gc_mbo.binary import load_cadence
from gc_mbo.vwap_entry import NS_SECOND, PRICE_SCALE, _rolling_sum, _segments, build_candidates
from train_horizon_regressor import month_from_path
from train_minute_boundary_regressor import DATA, OUTPUT as MODEL_DIR, augmented_features


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "plots" / "final-policy-trades"
TRADES = MODEL_DIR / "final_policy" / "ctrader_trades.parquet"
THRESHOLD = -0.07151313793438445


def mid_vwap(path: Path):
    rows=load_cadence(path);ts=rows["ts"].astype(np.int64);start,_=_segments(ts,rows["symbol"])
    mid=(rows["bid_px"].astype(np.float64)+rows["ask_px"].astype(np.float64))/(2*PRICE_SCALE)
    vol=rows["trade_buy"].astype(np.float64)+rows["trade_sell"].astype(np.float64);notional=rows["trade_notional"].astype(np.float64)
    rv=_rolling_sum(vol,300,start);rn=_rolling_sum(notional,300,start);vwap=np.divide(rn,rv,out=np.full(len(rows),np.nan),where=rv>0)/PRICE_SCALE
    return ts,mid,vwap


def choose(frame: pl.DataFrame, count=10):
    if len(frame)<=count:return frame
    idx=np.unique(np.rint(np.linspace(0,len(frame)-1,count)).astype(int))
    return frame[idx]


def process(split, month, trades, model, output, count, close_label):
    path=next(p for p in DATA.glob("*.cadence.bin.zst") if month_from_path(p)==month);c=build_candidates(path,month);x,_=augmented_features(c);score=model.inplace_predict(x,iteration_range=(0,15));raw_ts,mid,vwap=mid_vwap(path);manifest=[]
    for number,row in enumerate(choose(trades, count).iter_rows(named=True),1):
        hits=np.flatnonzero((c.ts==row["entry_ts"])&(c.episode==row["episode"]));
        if not len(hits):continue
        ci=int(hits[0]);ep=c.episode[ci];left=int(np.searchsorted(c.episode,ep,"left"));right=int(np.searchsorted(c.episode,ep,"right"));entry=int(row["entry_ts"]);exit_ts=int(row["exit_ts"]);plot_left=int(np.searchsorted(raw_ts,entry-90*NS_SECOND));plot_right=int(np.searchsorted(raw_ts,exit_ts+30*NS_SECOND,"right"));ei=min(int(np.searchsorted(raw_ts,entry)),len(raw_ts)-1);xi=min(int(np.searchsorted(raw_ts,exit_ts)),len(raw_ts)-1);direction=int(row["direction"]);side="LONG" if direction>0 else "SHORT"
        fig,(a,b)=plt.subplots(2,1,figsize=(14,8),sharex=True,gridspec_kw={"height_ratios":[2.2,1]},constrained_layout=True)
        times=raw_ts[plot_left:plot_right].astype("datetime64[ns]");a.plot(times,mid[plot_left:plot_right],label="GC mid",lw=1,color="#2878d0");a.plot(times,vwap[plot_left:plot_right],label="GC VWAP 5m",lw=1.4,color="#7a3db8");a.axvspan(np.datetime64(entry,"ns"),np.datetime64(exit_ts,"ns"),color="#808080",alpha=.08);a.scatter([np.datetime64(entry,"ns")],[mid[ei]],marker="^" if direction>0 else "v",s=90,color="#149447",edgecolor="black",lw=.5,zorder=5,label=f"Open {side}");a.scatter([np.datetime64(exit_ts,"ns")],[mid[xi]],marker="X",s=90,color="#d63b3b",edgecolor="black",lw=.5,zorder=5,label=close_label);a.set_ylabel("GC price (USD/oz)");a.grid(alpha=.22);a.legend(loc="best",ncol=4);a.set_title(f"{split.upper()} #{number:02d} | {side} | exact cTrader PnL ${row['ctrader_net_pnl_usd']:+.2f} | score {row['model_score']:.4f}")
        st=c.ts[left:right].astype("datetime64[ns]");b.plot(st,score[left:right],color="#df7b16",lw=1,label="Raw expected-PnL score");b.axhline(THRESHOLD,color="#b21f35",ls="--",lw=1.2,label=f"Threshold {THRESHOLD:.4f}");b.axvline(np.datetime64(entry,"ns"),color="#149447",lw=1);b.axvline(np.datetime64(exit_ts,"ns"),color="#d63b3b",lw=1);b.scatter([np.datetime64(entry,"ns")],[score[ci]],s=55,color="#149447",zorder=5);b.set_ylabel("Model score");b.set_xlabel("Time (UTC)");b.grid(alpha=.22);b.legend(loc="best",ncol=2);b.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M:%S",tz=mdates.UTC))
        out=output/f"{split}-trade-{number:02d}.png";fig.savefig(out,dpi=150);plt.close(fig);manifest.append({"split":split,"number":number,"path":str(out),"entry_ts":entry,"exit_ts":exit_ts,"direction":side,"score":float(row["model_score"]),"exact_pnl_usd":float(row["ctrader_net_pnl_usd"])})
    return manifest


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--trades",type=Path,default=TRADES);parser.add_argument("--output",type=Path,default=OUTPUT);parser.add_argument("--count",type=int,default=10);parser.add_argument("--close-label",default="Close 120s");args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True);trades=pl.read_parquet(args.trades).sort("entry_ts");model=xgb.Booster();model.load_model(MODEL_DIR/"model_120s.ubj");manifest=[];manifest+=process("june",202606,trades.filter(pl.col("split").str.starts_with("june")),model,args.output,args.count,args.close_label);manifest+=process("july",202607,trades.filter(pl.col("split")=="july"),model,args.output,args.count,args.close_label);(args.output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8");print(json.dumps({"output":str(args.output),"images":len(manifest)}))


if __name__=="__main__":main()
