from __future__ import annotations

import gc, json
from pathlib import Path
import numpy as np

from gc_mbo.vwap_entry import build_candidates
from train_horizon_regressor import month_from_path, simulation
from train_minute_boundary_regressor import DATA, JUNE_CUT_NS, boundary_mask, m1_outcome

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"artifacts"/"models"/"deterministic_rule_search"
FEATURES=(0,2,34,35,37,38,43,44,45)

def eligible(c,pnl):
    hour=(c.ts.astype(np.int64)//3_600_000_000_000)%24
    return boundary_mask(c)&np.isfinite(pnl)&(hour<=15)

def first(data,mask):
    q=np.flatnonzero(mask)
    if not len(q):return q
    ep=data["episode"][q]
    return q[np.r_[True,ep[1:]!=ep[:-1]]]

def rule_mask(data,r):
    f=data["features"];m=(data["direction"]==r["direction"] if r["direction"] else np.ones(len(f),dtype=bool))
    m&=(f[:,0]>=r["distance_min"])&(f[:,2]>=r["retrace_min"])
    m&=(data["wait"]>=r["wait_min"])&(data["wait"]<=r["wait_max"])
    for index,key in ((34,"momentum15"),(35,"vwap_slope15"),(37,"ofi15"),(38,"trade_imbalance15"),(43,"volatility60"),(44,"ofi60"),(45,"trade_imbalance60")):
        low,high=r[key];m&=(f[:,index]>=low)&(f[:,index]<=high)
    return m

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);files=sorted(DATA.glob("*.cadence.bin.zst"));months={};pool=[]
    for path in files:
        month=month_from_path(path);c=build_candidates(path,month);pnl,_=m1_outcome(c,120);base=eligible(c,pnl);idx=np.flatnonzero(base)
        data={"features":c.features[idx],"direction":c.direction[idx],"wait":c.armed_wait_seconds[idx],"episode":c.episode[idx],"ts":c.ts[idx],"pnl":pnl[idx]};months[month]=data
        if month<=202605:pool.append(data["features"][:,list(FEATURES)])
        print(json.dumps({"stage":"features","month":month,"eligible":len(idx)}),flush=True);del c,pnl,base,idx;gc.collect()
    values=np.concatenate(pool);quantiles={idx:np.quantile(values[:,j],[.1,.25,.4,.5,.6,.75,.9]) for j,idx in enumerate(FEATURES)};rng=np.random.default_rng(42);rules=[]
    search_count = 6000
    for _ in range(search_count):
        r={"direction":int(rng.choice([-1,0,1],p=[.2,.6,.2])),"distance_min":float(rng.choice([2,3,4,5,6,8,10,15])),"retrace_min":float(rng.choice([1,2,3,5,8,12])),"wait_min":float(rng.choice([0,15,30,60,120])),"wait_max":float(rng.choice([120,300,600,1800,1e12]))}
        if r["wait_max"]<r["wait_min"]:r["wait_max"]=r["wait_min"]+60
        for idx,key in ((34,"momentum15"),(35,"vwap_slope15"),(37,"ofi15"),(38,"trade_imbalance15"),(43,"volatility60"),(44,"ofi60"),(45,"trade_imbalance60")):
            mode=rng.choice([0,1,2],p=[.5,.25,.25]);q=quantiles[idx]
            r[key]=(-np.inf,np.inf) if mode==0 else (float(rng.choice(q)),np.inf) if mode==1 else (-np.inf,float(rng.choice(q)))
        monthly=[];count=0
        for month in sorted(m for m in months if m<=202605):
            data=months[month];sel=first(data,rule_mask(data,r));x=data["pnl"][sel];monthly.append(float(x.sum()));count+=len(x)
        positive=sum(x>0 for x in monthly);median=float(np.median(monthly));total=float(sum(monthly))
        if 150<=count<=3000:rules.append((positive,median,total,count,r,monthly))
    rules.sort(key=lambda x:(x[0],x[1],x[2]),reverse=True);out=[]
    for rank,item in enumerate(rules[:100],1):
        positive,median,total,count,r,train_monthly=item;row={"rank":rank,"positive_train_months":positive,"median_train_month_pnl":median,"train_pnl":total,"train_trades":count,"rule":r,"train_monthly_pnl":train_monthly}
        for month,name in ((202606,"june"),(202607,"july")):
            data=months[month];mask=rule_mask(data,r)
            if month==202606:
                for suffix,part in (("cal",mask&(data["ts"]<JUNE_CUT_NS)),("conf",mask&(data["ts"]>=JUNE_CUT_NS))):row[f"{name}_{suffix}"]=simulation(data["pnl"],first(data,part))
            else:row[name]=simulation(data["pnl"],first(data,mask))
        out.append(row)
    report={"searched_rules":search_count,"selection":"train Oct-May only; rank by positive months, median monthly PnL, total PnL","top_rules":out};(OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8");
    for r in out[:10]:print(json.dumps({k:v for k,v in r.items() if k not in ("rule","train_monthly_pnl")},default=str))

if __name__=="__main__":main()
