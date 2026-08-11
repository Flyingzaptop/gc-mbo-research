from __future__ import annotations

import gc, json, os, re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gc_mbo.binary import load_cadence
from gc_mbo.context_lstm import ContextLSTM
from gc_mbo.dataset import cadence_features
from gc_mbo.vwap_entry import build_candidates
from train_horizon_regressor import month_from_path, simulation
from train_minute_boundary_regressor import DATA, JUNE_CUT_NS, augmented_features, boundary_mask, m1_outcome

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=Path(os.environ.get("CONTEXT_LSTM_OUTPUT",ROOT/"artifacts"/"models"/"minute_boundary_lstm_v1"))
CACHE=ROOT/"artifacts"/"cache"/"context_lstm"
SEED=int(os.environ.get("CONTEXT_LSTM_SEED","42"))
CONTEXT=120

@dataclass
class MonthData:
    sequence: np.ndarray; static: np.ndarray; pnl: np.ndarray; ts: np.ndarray; exit_ts: np.ndarray; direction: np.ndarray; episode: np.ndarray; retrace: np.ndarray; wait: np.ndarray

def build_month(path,month):
    cache=CACHE/f"{month}.npz"
    if cache.exists():
        print(json.dumps({"stage":"sequence_cache","month":month}),flush=True);z=np.load(cache);return MonthData(*(z[name] for name in ("sequence","static","pnl","ts","exit_ts","direction","episode","retrace","wait")))
    print(json.dumps({"stage":"sequence_features","month":month}),flush=True);rows=load_cadence(path);states=cadence_features(rows);c=build_candidates(path,month);static,_=augmented_features(c);pnl,exit_ts=m1_outcome(c,120);hour=(c.ts.astype(np.int64)//3_600_000_000_000)%24;mask=boundary_mask(c)&np.isfinite(pnl)&(c.retrace_ticks>=1)&(hour<=15);chosen=np.flatnonzero(mask);raw=c.raw_index[chosen];valid=(raw>=CONTEXT-1);valid&=(rows["ts"][raw]-rows["ts"][raw-(CONTEXT-1)]==(CONTEXT-1)*1_000_000_000);valid&=(rows["symbol"][raw]==rows["symbol"][raw-(CONTEXT-1)]);chosen=chosen[valid];raw=raw[valid];offset=np.arange(CONTEXT-1,-1,-1);sequence=states[raw[:,None]-offset].astype(np.float16);result=MonthData(sequence,static[chosen].astype(np.float32),pnl[chosen].astype(np.float32),c.ts[chosen],exit_ts[chosen],c.direction[chosen],c.episode[chosen],c.retrace_ticks[chosen],c.armed_wait_seconds[chosen]);np.savez(cache,sequence=result.sequence,static=result.static,pnl=result.pnl,ts=result.ts,exit_ts=result.exit_ts,direction=result.direction,episode=result.episode,retrace=result.retrace,wait=result.wait);del rows,states,c,static,pnl,exit_ts,chosen,raw;gc.collect();return result

def predict(model,data,device,batch=2048):
    loader=DataLoader(TensorDataset(torch.from_numpy(data.sequence),torch.from_numpy(data.static)),batch_size=batch,shuffle=False,pin_memory=True);out=[];model.eval()
    with torch.no_grad():
        for seq,sta in loader:
            with torch.autocast("cuda",dtype=torch.float16):out.append(model(seq.to(device,dtype=torch.float32,non_blocking=True),sta.to(device,non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out)

def first(episode,score,threshold,mask=None):
    ok=score>=threshold
    if mask is not None:ok&=mask
    q=np.flatnonzero(ok)
    if not len(q):return q
    ep=episode[q];return q[np.r_[True,ep[1:]!=ep[:-1]]]

def tune(data,score,mask):
    grid=[]
    for threshold in np.unique(np.quantile(score[mask],np.r_[np.linspace(.7,.99,50),np.linspace(.991,.999,30)])):
        sel=first(data.episode,score,float(threshold),mask);row=simulation(data.pnl,sel);row["threshold"]=float(threshold);grid.append(row)
    active=[x for x in grid if x["trades"]>=30];best=max(active,key=lambda x:(x["pnl_usd"],-x["max_drawdown_pct"]));return best["threshold"],grid

def frame(data,score,selected,split):
    values=np.repeat(split,len(selected)) if isinstance(split,str) else split
    return pl.DataFrame({"split":values,"entry_ts":data.ts[selected],"exit_ts":data.exit_ts[selected],"direction":data.direction[selected],"m1_proxy_pnl_usd":data.pnl[selected],"model_score":score[selected],"episode":data.episode[selected],"retrace_ticks":data.retrace[selected],"armed_wait_seconds":data.wait[selected]})

def main():
    torch.manual_seed(SEED);np.random.seed(SEED);torch.backends.cudnn.deterministic=True;OUTPUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);files=sorted(DATA.glob("*.cadence.bin.zst"));train=[];val=test=None
    for path in files:
        month=month_from_path(path);data=build_month(path,month)
        if month<=202605:train.append(data)
        elif month==202606:val=data
        elif month==202607:test=data
    train_seq=np.concatenate([x.sequence for x in train]);train_static=np.concatenate([x.static for x in train]);train_y=np.clip(np.concatenate([x.pnl for x in train]),-8,8);del train;gc.collect();cal=val.ts<JUNE_CUT_NS;conf=~cal
    device=torch.device("cuda");model=ContextLSTM(train_seq.shape[2],train_static.shape[1]).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler("cuda");loader=DataLoader(TensorDataset(torch.from_numpy(train_seq),torch.from_numpy(train_static),torch.from_numpy(train_y)),batch_size=1024,shuffle=True,pin_memory=True,num_workers=0);best=float("inf");bad=0;history=[]
    for epoch in range(1,16):
        model.train();total=seen=0
        for seq,sta,y in loader:
            optimizer.zero_grad(set_to_none=True);seq=seq.to(device,dtype=torch.float32,non_blocking=True);sta=sta.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            with torch.autocast("cuda",dtype=torch.float16):pred=model(seq,sta);loss=nn.functional.huber_loss(pred,y,delta=1.0)
            scaler.scale(loss).backward();scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update();total+=float(loss.detach())*len(y);seen+=len(y)
        vs=predict(model,val,device);vl=float(np.mean(np.where(np.abs(vs[cal]-np.clip(val.pnl[cal],-8,8))<1,.5*(vs[cal]-np.clip(val.pnl[cal],-8,8))**2,np.abs(vs[cal]-np.clip(val.pnl[cal],-8,8))-.5)));history.append({"epoch":epoch,"train_huber":total/seen,"cal_huber":vl});print(json.dumps(history[-1]),flush=True)
        if vl<best-1e-5:best=vl;bad=0;torch.save(model.state_dict(),OUTPUT/"model.pt")
        else:bad+=1
        if bad>=4:break
    train_samples=len(train_y);del loader,train_seq,train_static,train_y;gc.collect();model.load_state_dict(torch.load(OUTPUT/"model.pt",weights_only=True));vs=predict(model,val,device);threshold,grid=tune(val,vs,cal);cs=first(val.episode,vs,threshold,cal);fs=first(val.episode,vs,threshold,conf);ts=predict(model,test,device);js=first(test.episode,ts,threshold);selected=np.r_[cs,fs];split=np.where(val.ts[selected]<JUNE_CUT_NS,"june_calibration","june_confirmation");frame(val,vs,selected,split).write_parquet(OUTPUT/"june_selected_trades.parquet");frame(test,ts,js,"july").write_parquet(OUTPUT/"july_selected_trades.parquet");report={"model":"120-second cadence ContextLSTM plus static event features","seed":SEED,"device":str(device),"train_samples":train_samples,"history":history,"threshold":threshold,"june_calibration":simulation(val.pnl,cs),"june_confirmation":simulation(val.pnl,fs),"july_test":simulation(test.pnl,js),"threshold_grid":grid};(OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k!="threshold_grid"},indent=2))

if __name__=="__main__":main()
