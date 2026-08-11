from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import polars as pl

from gc_mbo.vwap_entry import build_candidates
from search_deterministic_rules import OUTPUT, eligible, first, rule_mask
from train_horizon_regressor import month_from_path
from train_minute_boundary_regressor import DATA, JUNE_CUT_NS, m1_outcome


def export(month: int) -> Path:
    report=json.loads((OUTPUT/"metrics.json").read_text());rule=report["top_rules"][0]["rule"]
    for key in ("momentum15","vwap_slope15","ofi15","trade_imbalance15","volatility60","ofi60","trade_imbalance60"):
        rule[key]=tuple(rule[key])
    path=next(p for p in DATA.glob("*.cadence.bin.zst") if month_from_path(p)==month);c=build_candidates(path,month);pnl,exit_ts=m1_outcome(c,120);base=eligible(c,pnl);idx=np.flatnonzero(base);data={"features":c.features[idx],"direction":c.direction[idx],"wait":c.armed_wait_seconds[idx],"episode":c.episode[idx],"ts":c.ts[idx],"pnl":pnl[idx]};sel=first(data,rule_mask(data,rule));raw=idx[sel];split=np.where(c.ts[raw]<JUNE_CUT_NS,"june_calibration","june_confirmation") if month==202606 else np.repeat("july",len(raw));out=OUTPUT/f"{month}_selected_trades.parquet";pl.DataFrame({"split":split,"entry_ts":c.ts[raw],"exit_ts":exit_ts[raw],"direction":c.direction[raw],"m1_proxy_pnl_usd":pnl[raw],"episode":c.episode[raw],"retrace_ticks":c.retrace_ticks[raw],"armed_wait_seconds":c.armed_wait_seconds[raw]}).write_parquet(out);print(month,len(raw));return out


if __name__=="__main__":
    export(202606);export(202607)
