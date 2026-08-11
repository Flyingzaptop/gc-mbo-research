from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/"artifacts"/"models"
OUTPUT=ROOT/"artifacts"/"plots"/"policy-equity-comparison.png"
SERIES={
    "XGBoost all directions, 120s":MODELS/"minute_boundary_xgb_v4"/"final_policy"/"ctrader_trades.parquet",
    "XGBoost long-only, 120s":MODELS/"long_only_xgb_v1"/"ctrader_trades.parquet",
    "XGBoost long-only, 60s":MODELS/"long_only_xgb_v1"/"exit_60s"/"ctrader_trades.parquet",
    "XGBoost long-only wait>=30s, 60s":MODELS/"long_only_wait30_xgb_v1"/"exit_60s"/"ctrader_trades.parquet",
    "Strict consensus, 120s":MODELS/"high_confidence_v1"/"ctrader_trades.parquet",
    "Strict consensus, 60s":MODELS/"high_confidence_v1"/"exit_60s"/"ctrader_trades.parquet",
}

def main():
    fig,ax=plt.subplots(figsize=(13,7),constrained_layout=True)
    for name,path in SERIES.items():
        d=pl.read_parquet(path).sort("entry_ts");t=d["entry_ts"].to_numpy().astype("datetime64[ns]");bank=1000+np.cumsum(d["ctrader_net_pnl_usd"].to_numpy());ax.step(t,bank,where="post",label=f"{name}: ${bank[-1]-1000:+.2f}",lw=1.5)
    ax.axhline(1000,color="black",lw=.8,alpha=.5);ax.set_title("cTrader XAUUSD historical BID/ASK + exact account commission | 0.01 lot");ax.set_ylabel("Bank (USD)");ax.set_xlabel("Entry time (UTC)");ax.grid(alpha=.22);ax.legend(loc="best");ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d",tz=mdates.UTC));fig.savefig(OUTPUT,dpi=160);plt.close(fig);print(OUTPUT)

if __name__=="__main__":main()
