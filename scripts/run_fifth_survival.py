from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss

from gc_mbo.binary import EVENT_DTYPE, MAGIC_EVENT, iter_zstd_records, load_cadence
from gc_mbo.competing_risks import HAZARD_EDGES_NS, causal_ewma, cumulative_incidence, empirical_survival_at, next_fixed_barriers
from gc_mbo.ctrader_costs import usd_per_million_round_trip_commission
from gc_mbo.dataset import NS_SECOND, PRICE_SCALE
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.state_transition import build_state_series


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
REPORT_JSON = ROOT / "artifacts/reports/fifth_survival.json"
REPORT_MD = ROOT / "artifacts/reports/fifth_survival.md"
MONTHS = (202606, 202607)
F_LAST = np.uint8(128)
MAX_EPISODE_SECONDS = 120
MODEL_HORIZON_NS = np.uint64(30_000_000_000)
EVENT_BUCKET_NS = 25_000_000
SNAPSHOT_BUCKET_NS = 100_000_000
BLOCK_ENDS = {"B0": 15, "B1": 21, "B2": 37, "B3_event": 49}
SEEDS = (41, 43, 47, 53, 59)


def month_path(month: int, suffix: str) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.{suffix}.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one {suffix} file for {month}, got {paths}")
    return paths[0]


def causal_episodes(rows: np.ndarray, series):
    gap = series.gap_ticks
    previous = np.r_[0.0, np.abs(gap[:-1])]
    same = np.r_[False, (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND) & (rows["symbol"][1:] == rows["symbol"][:-1])]
    crosses = np.flatnonzero(series.lines.valid & same & (np.abs(gap) >= 2.0) & (previous < 2.0))
    starts, ends, symbols, directions, cross_rows, reasons = [], [], [], [], [], []
    active_end = -1
    for raw in crosses:
        cross = int(raw)
        if cross <= active_end:
            continue
        direction = int(np.sign(gap[cross]))
        end = cross
        reason = "boundary"
        for offset in range(1, MAX_EPISODE_SECONDS + 1):
            index = cross + offset
            if index >= len(rows) or rows["symbol"][index] != rows["symbol"][cross] or int(rows["ts"][index]) - int(rows["ts"][index - 1]) != NS_SECOND:
                break
            end = index
            reason = "administrative_horizon" if offset == MAX_EPISODE_SECONDS else "boundary"
            if direction * gap[index] <= 0:
                reason = "vwap_touch"
                break
        active_end = end
        starts.append(int(rows["ts"][cross])); ends.append(int(rows["ts"][end]))
        symbols.append(int(rows["symbol"][cross])); directions.append(direction); cross_rows.append(cross); reasons.append(reason)
    return {
        "starts": np.asarray(starts, dtype=np.uint64), "ends": np.asarray(ends, dtype=np.uint64),
        "symbols": np.asarray(symbols, dtype=np.uint64), "directions": np.asarray(directions, dtype=np.int8),
        "cross_rows": np.asarray(cross_rows, dtype=np.int64), "reasons": np.asarray(reasons, dtype="U24"),
    }


def _group_sum(block, starts, action: str, side: str | None = None):
    mask = block["action"] == ord(action)
    if side is not None:
        mask &= block["side"] == ord(side)
    values = np.where(mask, block["size"].astype(np.int64), 0)
    return np.add.reduceat(values, starts)


def _group_count(block, starts, action: str):
    return np.add.reduceat((block["action"] == ord(action)).astype(np.int32), starts)


def collect_full_event_path(path: Path, episodes) -> dict[str, np.ndarray]:
    fields = ["ts", "episode", "bid", "ask", "bid_size", "ask_size", "records",
              "add_bid", "add_ask", "cancel_bid", "cancel_ask", "trade_bid", "trade_ask",
              "fill_bid", "fill_ask", "modify_bid", "modify_ask", "count_trade"]
    store = {name: [] for name in fields}
    carry = np.empty(0, dtype=EVENT_DTYPE)
    for chunk in iter_zstd_records(path, EVENT_DTYPE, MAGIC_EVENT, rows_per_chunk=2_000_000):
        block = np.concatenate([carry, chunk]) if len(carry) else chunk
        endings = np.flatnonzero((block["flags"] & F_LAST) != 0)
        if not len(endings):
            carry = block.copy(); continue
        complete = block[: endings[-1] + 1]
        carry = block[endings[-1] + 1 :].copy()
        endings = np.flatnonzero((complete["flags"] & F_LAST) != 0)
        starts = np.r_[0, endings[:-1] + 1]
        final = complete[endings]
        ts = final["effective_ts"].astype(np.uint64)
        ep = np.searchsorted(episodes["starts"], ts, side="right") - 1
        safe = np.maximum(ep, 0)
        inside = (
            (ep >= 0) & (ts <= episodes["ends"][safe]) &
            (final["symbol"] == episodes["symbols"][safe]) & (final["book_valid"] == 1) &
            (final["bid_px"] > 0) & (final["ask_px"] > final["bid_px"])
        )
        if not np.any(inside):
            continue
        values = {
            "ts": ts, "episode": ep.astype(np.int32), "bid": final["bid_px"].astype(np.int64),
            "ask": final["ask_px"].astype(np.int64), "bid_size": final["bid_size"].astype(np.int64),
            "ask_size": final["ask_size"].astype(np.int64), "records": (endings - starts + 1).astype(np.int32),
            "add_bid": _group_sum(complete, starts, "A", "B"), "add_ask": _group_sum(complete, starts, "A", "A"),
            "cancel_bid": _group_sum(complete, starts, "C", "B"), "cancel_ask": _group_sum(complete, starts, "C", "A"),
            "trade_bid": _group_sum(complete, starts, "T", "B"), "trade_ask": _group_sum(complete, starts, "T", "A"),
            "fill_bid": _group_sum(complete, starts, "F", "B"), "fill_ask": _group_sum(complete, starts, "F", "A"),
            "modify_bid": _group_sum(complete, starts, "M", "B"), "modify_ask": _group_sum(complete, starts, "M", "A"),
            "count_trade": _group_count(complete, starts, "T"),
        }
        for name in fields:
            store[name].append(values[name][inside])
    data = {name: np.concatenate(parts) for name, parts in store.items()}
    order = np.lexsort((data["ts"], data["episode"]))
    return {name: values[order] for name, values in data.items()}


def decision_indices(full: dict[str, np.ndarray], episodes) -> np.ndarray:
    same = np.r_[False, full["episode"][1:] == full["episode"][:-1]]
    mid = (full["bid"].astype(np.float64) + full["ask"]) * 0.5
    micro = (full["bid_size"] * full["ask"] + full["ask_size"] * full["bid"]) / np.maximum(full["bid_size"] + full["ask_size"], 1)
    signal = np.sign(micro - mid)
    bbo = same & ((full["bid"] != np.r_[full["bid"][0], full["bid"][:-1]]) |
                  (full["ask"] != np.r_[full["ask"][0], full["ask"][:-1]]) |
                  (full["bid_size"] != np.r_[full["bid_size"][0], full["bid_size"][:-1]]) |
                  (full["ask_size"] != np.r_[full["ask_size"][0], full["ask_size"][:-1]]))
    sign_change = same & (signal != 0) & (signal != np.r_[signal[0], signal[:-1]])
    depth = np.maximum(full["bid_size"] + full["ask_size"], 1)
    material = (full["count_trade"] > 0) | ((full["add_bid"] + full["add_ask"] + full["cancel_bid"] + full["cancel_ask"]) >= 0.10 * depth)
    informative = np.flatnonzero(bbo | sign_change | material)
    if len(informative):
        bucket = full["ts"][informative] // EVENT_BUCKET_NS
        keep = np.r_[(bucket[1:] != bucket[:-1]) | (full["episode"][informative][1:] != full["episode"][informative][:-1]), True]
        informative = informative[keep]
    all_idx = np.arange(len(full["ts"]))
    bucket = full["ts"] // SNAPSHOT_BUCKET_NS
    snapshot = all_idx[np.r_[(bucket[1:] != bucket[:-1]) | (full["episode"][1:] != full["episode"][:-1]), True]]
    chosen = np.unique(np.r_[informative, snapshot])
    end = episodes["ends"][full["episode"][chosen].astype(np.int64)]
    return chosen[full["ts"][chosen] < end]


def _execution_pnl(full, entry_idx, exit_idx, direction):
    entry = np.where(direction > 0, full["ask"][entry_idx], full["bid"][entry_idx]).astype(np.float64) / PRICE_SCALE
    exit_px = np.where(direction > 0, full["bid"][exit_idx], full["ask"][exit_idx]).astype(np.float64) / PRICE_SCALE
    commission = usd_per_million_round_trip_commission(entry, exit_px, quantity_units=1.0, rate_usd_per_million=25.0)
    return (direction * (exit_px - entry) - commission).astype(np.float32)


def label_candidates(full, candidates, episodes):
    n = len(candidates)
    cause = np.zeros(n, dtype=np.int8); event_dt = np.zeros(n, dtype=np.uint64); censor_dt = np.zeros(n, dtype=np.uint64)
    pnls = {target: np.zeros(n, dtype=np.float32) for target in (4, 6, 8)}
    outcomes = {target: np.zeros(n, dtype=np.int8) for target in (4, 6, 8)}
    full_ep, cand_ep = full["episode"], full["episode"][candidates]
    unique_full, first_full, count_full = np.unique(full_ep, return_index=True, return_counts=True)
    bounds_by_episode = {int(ep): (int(left), int(left + count)) for ep, left, count in zip(unique_full, first_full, count_full, strict=True)}
    cand_bounds = np.r_[0, np.flatnonzero(cand_ep[1:] != cand_ep[:-1]) + 1, len(cand_ep)]
    for left_c, right_c in zip(cand_bounds[:-1], cand_bounds[1:], strict=True):
        ep = int(cand_ep[left_c]); left_f, right_f = bounds_by_episode[ep]
        fi = np.arange(left_f, right_f); ci_global = candidates[left_c:right_c]
        local = ci_global - left_f
        direction = int(episodes["directions"][ep])
        half_ticks = np.rint((full["bid"][fi] + full["ask"][fi]) / (TICK_SIZE * PRICE_SCALE)).astype(np.int64)
        oriented = direction * half_ticks
        in4, out4 = next_fixed_barriers(oriented, 8)
        in6, _ = next_fixed_barriers(oriented, 12)
        in8, _ = next_fixed_barriers(oriented, 16)
        ts = full["ts"][fi]; now = ts[local]; end_ts = episodes["ends"][ep]
        censor = np.minimum(MODEL_HORIZON_NS, end_ts - now)
        censor_dt[left_c:right_c] = censor
        infinity = np.iinfo(np.uint64).max
        dt_i = np.full(len(local), infinity, dtype=np.uint64); dt_o = dt_i.copy(); dt_v = dt_i.copy()
        ok = in4[local] >= 0; dt_i[ok] = ts[in4[local][ok]] - now[ok]
        ok = out4[local] >= 0; dt_o[ok] = ts[out4[local][ok]] - now[ok]
        if episodes["reasons"][ep] == "vwap_touch":
            dt_v = end_ts - now
        matrix = np.column_stack([dt_o, dt_i, dt_v])
        winner = np.argmin(matrix, axis=1) + 1
        first = np.min(matrix, axis=1)
        observed = first <= censor
        cause[left_c:right_c] = np.where(observed, winner, 0)
        event_dt[left_c:right_c] = np.where(observed, first, 0)
        deadline_local = np.searchsorted(ts, now + censor, side="right") - 1
        v_local = np.searchsorted(ts, np.full(len(now), end_ts, dtype=np.uint64), side="right") - 1
        for target, inward in ((4, in4), (6, in6), (8, in8)):
            dt_target = np.full(len(local), infinity, dtype=np.uint64)
            ok = inward[local] >= 0; dt_target[ok] = ts[inward[local][ok]] - now[ok]
            choices = np.column_stack([dt_o, dt_target, dt_v, censor])
            result = np.argmin(choices, axis=1)  # 0 stop, 1 target, 2 VWAP, 3 timeout
            exit_local = deadline_local.copy()
            mask = result == 0; exit_local[mask] = out4[local][mask]
            mask = result == 1; exit_local[mask] = inward[local][mask]
            mask = result == 2; exit_local[mask] = v_local[mask]
            exit_global = left_f + np.maximum(exit_local, local)
            pnls[target][left_c:right_c] = _execution_pnl(full, ci_global, exit_global, np.full(len(local), direction))
            outcomes[target][left_c:right_c] = result.astype(np.int8)
    return cause, event_dt, censor_dt, pnls, outcomes


def safe_lag(index, lag, segment_start):
    return np.maximum(index - lag, segment_start[index])


def build_features(rows, series, full, candidates, episodes):
    data = {key: value[candidates] for key, value in full.items()}
    ts = data["ts"]; ep = data["episode"].astype(np.int64); direction = episodes["directions"][ep].astype(np.float64)
    ci = np.maximum(np.searchsorted(rows["ts"], ts, side="right") - 1, 0)
    mid = (data["bid"].astype(np.float64) + data["ask"]) * 0.5 / PRICE_SCALE
    bs, az = data["bid_size"].astype(np.float64), data["ask_size"].astype(np.float64)
    micro = (bs * data["ask"] + az * data["bid"]) / np.maximum(bs + az, 1) / PRICE_SCALE
    micro_in = direction * (micro - mid) / TICK_SIZE
    lag1, lag2, lag5 = safe_lag(ci, 1, series.segment_start), safe_lag(ci, 2, series.segment_start), safe_lag(ci, 5, series.segment_start)
    gap = direction * series.gap_ticks[ci]; gap1 = direction * series.gap_ticks[lag1]; gap2 = direction * series.gap_ticks[lag2]
    seconds = (ts.astype(np.int64) // NS_SECOND) % 86_400
    event_rate = rows["count_all"][ci].astype(np.float64)
    B0 = np.column_stack([
        gap, direction * (series.session_vwap[ci] - mid) / TICK_SIZE, gap-gap1, gap-2*gap1+gap2,
        direction*(series.mid[ci]-series.mid[lag1])/TICK_SIZE, direction*(series.mid[ci]-series.mid[lag5])/TICK_SIZE,
        direction*(series.lines.vwap_5m[ci]-series.lines.vwap_5m[lag1])/TICK_SIZE,
        direction*(series.lines.vwap_5m[ci]-series.lines.vwap_5m[lag5])/TICK_SIZE,
        series.volatility_30_ticks[ci], (data["ask"]-data["bid"])/(TICK_SIZE*PRICE_SCALE),
        (ts-episodes["starts"][ep])/NS_SECOND, np.sin(2*np.pi*seconds/86400), np.cos(2*np.pi*seconds/86400),
        np.log1p(event_rate), np.log1p(event_rate)-np.log1p(rows["count_all"][lag1].astype(np.float64)),
    ])
    B1 = np.column_stack([
        micro_in, direction*(bs-az)/np.maximum(bs+az,1),
        causal_ewma(micro_in,ts,ep,100_000_000), causal_ewma(micro_in,ts,ep,250_000_000),
        causal_ewma(micro_in,ts,ep,500_000_000), causal_ewma(micro_in,ts,ep,2_000_000_000),
    ])
    rb = rows
    imbalance = lambda b,a: direction*(b.astype(np.float64)-a.astype(np.float64))/np.maximum(b.astype(np.float64)+a.astype(np.float64),1)
    flow = lambda b,a: direction*(b.astype(np.float64)-a.astype(np.float64))/np.maximum(b.astype(np.float64)+a.astype(np.float64),1)
    depth1 = rb["bid_size_1"][ci].astype(np.float64)+rb["ask_size_1"][ci]; depth10=rb["bid_size_10"][ci].astype(np.float64)+rb["ask_size_10"][ci]
    B2 = np.column_stack([
        imbalance(rb["bid_size_5"][ci],rb["ask_size_5"][ci]), imbalance(rb["bid_size_10"][ci],rb["ask_size_10"][ci]),
        imbalance(rb["bid_count_1"][ci],rb["ask_count_1"][ci]), imbalance(rb["bid_count_10"][ci],rb["ask_count_10"][ci]),
        np.log1p(depth1),np.log1p(depth10),direction*series.lines.pressure_score[ci],direction*series.lines.absorption_replenishment_score[ci],
        direction*series.lines.persistent_score[ci],direction*series.lines.sweep_score[ci],
        flow(rb["add_bid"][ci],rb["add_ask"][ci]),flow(rb["cancel_ask"][ci],rb["cancel_bid"][ci]),flow(rb["trade_buy"][ci],rb["trade_sell"][ci]),
        np.log1p(rb["count_cancel"][ci]),np.log1p(rb["count_trade"][ci]),np.log1p(rb["count_add"][ci]),
    ])
    depth = np.maximum(bs+az,1)
    oriented_pair = lambda b,a: direction*(b.astype(np.float64)-a.astype(np.float64))/depth
    B3 = np.column_stack([
        np.log1p(data["records"]), oriented_pair(data["add_bid"],data["add_ask"]), oriented_pair(data["cancel_ask"],data["cancel_bid"]),
        oriented_pair(data["trade_bid"],data["trade_ask"]), oriented_pair(data["fill_bid"],data["fill_ask"]), oriented_pair(data["modify_bid"],data["modify_ask"]),
        np.log1p(data["add_bid"]+data["add_ask"]),np.log1p(data["cancel_bid"]+data["cancel_ask"]),
        np.log1p(data["trade_bid"]+data["trade_ask"]),np.log1p(data["fill_bid"]+data["fill_ask"]),
        np.log1p(data["modify_bid"]+data["modify_ask"]),np.log1p(data["count_trade"]),
    ])
    return np.nan_to_num(np.column_stack([B0,B1,B2,B3]).astype(np.float32),nan=0,posinf=20,neginf=-20), ci


def build_month(month: int):
    rows=load_cadence(month_path(month,"cadence")); series=build_state_series(rows); episodes=causal_episodes(rows,series)
    full=collect_full_event_path(month_path(month,"events"),episodes); candidates=decision_indices(full,episodes)
    cause,event_dt,censor_dt,pnls,outcomes=label_candidates(full,candidates,episodes)
    X,ci=build_features(rows,series,full,candidates,episodes)
    ep=full["episode"][candidates].astype(np.int32); ts=full["ts"][candidates]
    day=(episodes["starts"][ep.astype(np.int64)]//np.uint64(86_400*NS_SECOND)).astype(np.int32)
    spread=((full["ask"][candidates]-full["bid"][candidates])/PRICE_SCALE).astype(np.float32)
    mid=((full["ask"][candidates]+full["bid"][candidates])*0.5/PRICE_SCALE).astype(np.float32)
    cache=FEATURES/f"fifth_survival_{month}.npz"
    np.savez_compressed(cache,X=X,cause=cause,event_dt=event_dt,censor_dt=censor_dt,episode=ep,day=day,ts=ts,spread=spread,mid=mid,
                        pnl4=pnls[4],pnl6=pnls[6],pnl8=pnls[8],outcome4=outcomes[4],outcome6=outcomes[6],outcome8=outcomes[8])
    meta={"episodes":len(episodes["starts"]),"full_f_last":len(full["ts"]),"candidates":len(candidates),"end_reasons":{name:int(np.sum(episodes["reasons"]==name)) for name in np.unique(episodes["reasons"])}}
    return cache,meta


def hazard_rows(data, candidate_mask):
    base=np.flatnonzero(candidate_mask); all_base=[]; all_bin=[]; all_y=[]
    for j,(left,right) in enumerate(zip(HAZARD_EDGES_NS[:-1],HAZARD_EDGES_NS[1:],strict=True)):
        cause=data["cause"][base]; event=data["event_dt"][base]; censor=data["censor_dt"][base]
        event_here=(cause>0)&(event>left)&(event<=right)
        none_here=(censor>=right)&~((cause>0)&(event<=right))
        include=event_here|none_here
        all_base.append(base[include]); all_bin.append(np.full(np.sum(include),j,dtype=np.int8)); all_y.append(np.where(event_here[include],cause[include],0).astype(np.int8))
    return np.concatenate(all_base),np.concatenate(all_bin),np.concatenate(all_y)


def augmented(X,base,bins,end):
    onehot=np.eye(8,dtype=np.float32)[bins]
    return np.column_stack([X[base,:end],onehot,np.log1p(HAZARD_EDGES_NS[1:][bins].astype(np.float64)/1e9).astype(np.float32)])


def sample_rows(length,maximum,seed):
    if length<=maximum:return np.arange(length)
    return np.sort(np.random.default_rng(seed).choice(length,maximum,replace=False))


def predict_cif(models,X,end,batch=100_000):
    n=len(X); incidence=np.empty((n,8,3),dtype=np.float32); survival=np.empty(n,dtype=np.float32)
    for left in range(0,n,batch):
        right=min(left+batch,n); probs=np.empty((right-left,8,4),dtype=np.float64)
        base=np.arange(left,right)
        for j in range(8):
            bins=np.full(len(base),j,dtype=np.int8); xx=augmented(X,base,bins,end)
            probs[:,j]=np.mean([model.predict_proba(xx) for model in models],axis=0)
        ci,s=cumulative_incidence(probs); incidence[left:right]=ci; survival[left:right]=s
    return incidence,survival


def ipcw_brier(data,incidence,survival,train_censor):
    output={}; scores=[]
    for j,h in enumerate(HAZARD_EDGES_NS[1:]):
        cause=data["cause"]; event=data["event_dt"]; censor=data["censor_dt"]
        observed_event=(cause>0)&(event<=h); observed_none=(~observed_event)&(censor>=h); use=observed_event|observed_none
        actual=np.zeros((len(cause),4),dtype=np.float32); actual[:,0]=1
        actual[observed_event,0]=0; actual[observed_event,cause[observed_event]]=1
        predicted=np.column_stack([1-np.sum(incidence[:,j],axis=1),incidence[:,j]])
        g_h=float(empirical_survival_at(train_censor,h))
        weights=np.zeros(len(cause)); weights[observed_none]=1/g_h
        if np.any(observed_event):
            g_event=empirical_survival_at(train_censor,event[observed_event])
            weights[observed_event]=1/g_event
        loss=np.sum((predicted-actual)**2,axis=1)
        brier=float(np.sum(weights[use]*loss[use])/np.sum(weights[use])); scores.append(brier)
        output[f"{h/1e9:g}s"]={"ipcw_brier":brier,"observed":int(np.sum(use)),"predicted_O_I_V":np.mean(incidence[use,j],axis=0).tolist(),
                                  "actual_O_I_V":[float(np.mean(observed_event[use]&(cause[use]==k))) for k in (1,2,3)]}
    return output,float(np.mean(scores))


def policy(data,incidence,survival,margin=0.02):
    pO,pI,pV=incidence[:,-1,0],incidence[:,-1,1],incidence[:,-1,2]
    spread=data["spread"].astype(np.float64); mid=data["mid"].astype(np.float64)
    commission=(2*mid)*25/1_000_000
    gain=4*TICK_SIZE-spread-commission; loss=4*TICK_SIZE+spread+commission; contact=-spread-commission
    ev=pI*gain-pO*loss+(pV+survival)*contact
    eligible=ev>margin
    eligible_idx=np.flatnonzero(eligible)
    if len(eligible_idx):
        eligible_episode=data["episode"][eligible_idx]
        chosen=eligible_idx[np.r_[True,eligible_episode[1:]!=eligible_episode[:-1]]]
    else:
        chosen=np.empty(0,dtype=np.int64)
    episode_count=np.count_nonzero(np.r_[True,data["episode"][1:]!=data["episode"][:-1]]) if len(data["episode"]) else 0
    result={"margin_usd":margin,"trades":int(len(chosen)),"episode_coverage_pct":float(100*len(chosen)/max(episode_count,1))}
    for target in (4,6,8):
        pnl=data[f"pnl{target}"][chosen] if len(chosen) else np.empty(0)
        result[f"target{target}_stop4"]={"total_pnl_usd":float(np.sum(pnl)),"mean_pnl_usd":float(np.mean(pnl)) if len(pnl) else 0.0,"win_rate_pct":float(100*np.mean(pnl>0)) if len(pnl) else 0.0}
    return result


def main():
    cache_meta={}
    for month in MONTHS:
        cache=FEATURES/f"fifth_survival_{month}.npz"
        if not cache.exists():
            _,cache_meta[str(month)]=build_month(month)
    june_npz=np.load(FEATURES/"fifth_survival_202606.npz"); july_npz=np.load(FEATURES/"fifth_survival_202607.npz")
    june={k:june_npz[k] for k in june_npz.files}; july={k:july_npz[k] for k in july_npz.files}
    days=np.unique(june["day"]); split=days[max(1,int(0.75*len(days)))-1]
    train_mask=june["day"]<=split; calibration_mask=~train_mask
    tr_base,tr_bin,tr_y=hazard_rows(june,train_mask); ca_base,ca_bin,ca_y=hazard_rows(june,calibration_mask); va_base,va_bin,va_y=hazard_rows(july,np.ones(len(july["X"]),dtype=bool))
    train_take=sample_rows(len(tr_y),800_000,20260807); cal_take=sample_rows(len(ca_y),350_000,20260808); val_take=sample_rows(len(va_y),500_000,20260809)
    models_by_block={}; metrics={}
    for block,end in BLOCK_ENDS.items():
        models=[]; seed_metrics=[]
        for seed in SEEDS:
            model=xgb.XGBClassifier(n_estimators=180,max_depth=6,learning_rate=0.05,subsample=0.82,colsample_bytree=0.82,
                reg_lambda=4.0,objective="multi:softprob",num_class=4,eval_metric="mlogloss",tree_method="hist",device="cuda",n_jobs=4,random_state=seed)
            model.fit(augmented(june["X"],tr_base[train_take],tr_bin[train_take],end),tr_y[train_take],
                      eval_set=[(augmented(june["X"],ca_base[cal_take],ca_bin[cal_take],end),ca_y[cal_take])],verbose=False)
            probability=model.predict_proba(augmented(july["X"],va_base[val_take],va_bin[val_take],end))
            seed_metrics.append(float(log_loss(va_y[val_take],probability,labels=[0,1,2,3]))); models.append(model)
        models_by_block[block]=models; metrics[block]={"seed_log_loss":seed_metrics,"mean":float(np.mean(seed_metrics)),"std":float(np.std(seed_metrics,ddof=1))}
    paired={right+"-"+left:{"mean_delta":float(np.mean(np.asarray(metrics[right]["seed_log_loss"])-np.asarray(metrics[left]["seed_log_loss"]))),
                            "deltas":(np.asarray(metrics[right]["seed_log_loss"])-np.asarray(metrics[left]["seed_log_loss"])).tolist()}
            for left,right in (("B0","B1"),("B1","B2"),("B2","B3_event"))}
    incidence_cal,survival_cal=predict_cif(models_by_block["B1"],june["X"][calibration_mask],BLOCK_ENDS["B1"])
    incidence_val,survival_val=predict_cif(models_by_block["B1"],july["X"],BLOCK_ENDS["B1"])
    calibration={k:v[calibration_mask] for k,v in june.items()}
    calibration_curve,cal_ibs=ipcw_brier(calibration,incidence_cal,survival_cal,june["censor_dt"][train_mask])
    validation_curve,val_ibs=ipcw_brier(july,incidence_val,survival_val,june["censor_dt"][train_mask])
    report={"design":{"train_days":f"June <= day_id {int(split)}","calibration":"remaining June","validation":"July (not untouched final)",
                      "full_outcome_path":"every valid F_LAST","decision_sampling_ms":{"informative_cap":25,"snapshot":100},
                      "causes":{"O":"outward 4t","I":"price-led inward 4t","V":"rolling VWAP contact before price target"},
                      "hazard_bins_seconds":(HAZARD_EDGES_NS/1e9).tolist(),"right_censoring":True,"paired_seeds":list(SEEDS)},
            "cache":cache_meta,"samples":{"june_candidates":len(june["X"]),"july_candidates":len(july["X"]),"train_hazard_rows":len(tr_y),"validation_hazard_rows":len(va_y)},
            "ablation":metrics,"paired_deltas":paired,"calibration":{"integrated_ipcw_brier":cal_ibs,"curve":calibration_curve},
            "validation":{"integrated_ipcw_brier":val_ibs,"curve":validation_curve},
            "policy":{"calibration":policy(calibration,incidence_cal,survival_cal),"validation":policy(july,incidence_val,survival_val)},
            "limitations":["July already studied; no untouched August data","V timestamp uses causal 1s rolling-VWAP cadence while price barriers use full F_LAST","B3_event aggregates every record in matching-engine event but is not FIFO/order-age/survival L3","GC BBO proxy is not cTrader XAUUSD latency/basis"]}
    best=min(metrics,key=lambda k:metrics[k]["mean"]); report["conclusion"]={"best_block":best,"green_state_found":report["policy"]["validation"]["target4_stop4"]["total_pnl_usd"]>0 and report["policy"]["validation"]["trades"]>=30}
    REPORT_JSON.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    lines=["# Fifth experiment — cause-specific survival","",f"Full-F_LAST outcomes; all causal episodes retained; right censoring explicit. Best paired block: `{best}`.","",
           "| Block | July hazard log-loss mean | Std |","|---|---:|---:|"]
    for block,item in metrics.items():lines.append(f"| {block} | {item['mean']:.6f} | {item['std']:.6f} |")
    lines.extend(["","## Paired deltas",""]+[f"- `{name}`: `{item['mean_delta']:+.6f}`" for name,item in paired.items()]+
                 ["","## Policy","",f"Calibration: `{report['policy']['calibration']}`",f"July validation: `{report['policy']['validation']}`","",f"Integrated IPCW Brier: calibration `{cal_ibs:.6f}`, July `{val_ibs:.6f}`.","","## Limits",""]+
                 [f"- {x}" for x in report["limitations"]])
    REPORT_MD.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"report":str(REPORT_JSON),"conclusion":report["conclusion"],"policy":report["policy"]["validation"]},indent=2))


if __name__=="__main__":main()
