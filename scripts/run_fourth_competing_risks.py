from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

from gc_mbo.binary import EVENT_DTYPE, MAGIC_EVENT, iter_zstd_records, load_cadence
from gc_mbo.competing_risks import HORIZONS_NS, causal_ewma, competing_labels, next_fixed_barriers
from gc_mbo.ctrader_costs import usd_per_million_round_trip_commission
from gc_mbo.dataset import NS_SECOND, PRICE_SCALE
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.state_transition import build_state_series, gap_crossings


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
REPORT_JSON = ROOT / "artifacts/reports/fourth_competing_risks.json"
REPORT_MD = ROOT / "artifacts/reports/fourth_competing_risks.md"
PLOT_DIR = ROOT / "artifacts/plots/fourth-competing-risks"
MONTHS = (202606, 202607)
F_LAST = np.uint8(128)
EVENT_BUCKET_NS = 25_000_000
SNAPSHOT_BUCKET_NS = 100_000_000
MAX_EPISODE_SECONDS = 120
MODEL_HORIZON_COLUMN = 5
MAX_LOGISTIC_ROWS = 350_000
MAX_TREE_ROWS = 650_000
BLOCK_ENDS = {"B0": 15, "B1": 21, "B2": 37, "B3": 44}


def month_path(month: int, suffix: str) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.{suffix}.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one {suffix} file for {month}, got {paths}")
    return paths[0]


def episode_intervals(rows: np.ndarray):
    series = build_state_series(rows)
    crosses = gap_crossings(
        rows, series, 2.0, horizon_seconds=MAX_EPISODE_SECONDS + 31, purge_seconds=330
    )
    starts, ends, symbols, directions, kept = [], [], [], [], []
    for raw in crosses:
        cross = int(raw)
        direction = int(np.sign(series.gap_ticks[cross]))
        stop = min(cross + MAX_EPISODE_SECONDS, len(rows) - 1)
        for index in range(cross + 1, stop + 1):
            if rows["symbol"][index] != rows["symbol"][cross] or direction * series.gap_ticks[index] <= 0:
                stop = index
                break
        if stop - cross < 31:
            continue
        starts.append(int(rows["ts"][cross]))
        ends.append(int(rows["ts"][stop]))
        symbols.append(int(rows["symbol"][cross]))
        directions.append(direction)
        kept.append(cross)
    order = np.argsort(starts)
    return (
        series,
        np.asarray(starts, dtype=np.uint64)[order],
        np.asarray(ends, dtype=np.uint64)[order],
        np.asarray(symbols, dtype=np.uint64)[order],
        np.asarray(directions, dtype=np.int8)[order],
        np.asarray(kept, dtype=np.int64)[order],
    )


def collect_candidates(path: Path, starts, ends, symbols) -> dict[str, np.ndarray]:
    keys = ("ts", "episode", "bid", "ask", "bid_size", "ask_size", "action", "side", "size", "order_id")
    store = {key: [] for key in keys}
    previous = {"symbol": 0, "bid": -1, "ask": -1, "bid_size": -1, "ask_size": -1, "signal": 0}
    for chunk in iter_zstd_records(path, EVENT_DTYPE, MAGIC_EVENT, rows_per_chunk=2_000_000):
        valid = (
            ((chunk["flags"] & F_LAST) != 0)
            & (chunk["book_valid"] == 1)
            & (chunk["is_snapshot"] == 0)
            & (chunk["bid_px"] > 0)
            & (chunk["ask_px"] > chunk["bid_px"])
        )
        event = chunk[valid]
        if not len(event):
            continue
        ts = event["effective_ts"].astype(np.uint64)
        episode = np.searchsorted(starts, ts, side="right") - 1
        inside = episode >= 0
        safe = np.maximum(episode, 0)
        inside &= (ts <= ends[safe]) & (event["symbol"] == symbols[safe])
        if not np.any(inside):
            last = event[-1]
            previous.update(symbol=int(last["symbol"]), bid=int(last["bid_px"]), ask=int(last["ask_px"]), bid_size=int(last["bid_size"]), ask_size=int(last["ask_size"]))
            continue

        bid = event["bid_px"].astype(np.int64)
        ask = event["ask_px"].astype(np.int64)
        bid_size = event["bid_size"].astype(np.int64)
        ask_size = event["ask_size"].astype(np.int64)
        symbol = event["symbol"].astype(np.uint64)
        mid = (bid + ask) * 0.5
        micro = (bid_size * ask + ask_size * bid) / np.maximum(bid_size + ask_size, 1)
        signal = np.sign(micro - mid)
        prev_symbol = np.r_[previous["symbol"], symbol[:-1]]
        prev_bid = np.r_[previous["bid"], bid[:-1]]
        prev_ask = np.r_[previous["ask"], ask[:-1]]
        prev_bid_size = np.r_[previous["bid_size"], bid_size[:-1]]
        prev_ask_size = np.r_[previous["ask_size"], ask_size[:-1]]
        prev_signal = np.r_[previous["signal"], signal[:-1]]
        bbo_change = (symbol != prev_symbol) | (bid != prev_bid) | (ask != prev_ask) | (bid_size != prev_bid_size) | (ask_size != prev_ask_size)
        sign_change = (signal != 0) & ((signal != prev_signal) | (symbol != prev_symbol))
        action = event["action"]
        depth = np.maximum(bid_size + ask_size, 1)
        material_message = np.isin(action, [ord("T"), ord("F")]) | (
            np.isin(action, [ord("A"), ord("C"), ord("M")]) & (event["size"] >= 0.10 * depth)
        )
        informative = bbo_change | sign_change | material_message
        informative_last = np.r_[
            (ts[1:] // EVENT_BUCKET_NS != ts[:-1] // EVENT_BUCKET_NS) | (symbol[1:] != symbol[:-1]), True
        ]
        snapshot_last = np.r_[
            (ts[1:] // SNAPSHOT_BUCKET_NS != ts[:-1] // SNAPSHOT_BUCKET_NS) | (symbol[1:] != symbol[:-1]), True
        ]
        selected = inside & ((informative & informative_last) | snapshot_last)
        if np.any(selected):
            values = {
                "ts": ts,
                "episode": episode.astype(np.int32),
                "bid": bid,
                "ask": ask,
                "bid_size": bid_size,
                "ask_size": ask_size,
                "action": action,
                "side": event["side"],
                "size": event["size"],
                "order_id": event["order_id"],
            }
            for key in keys:
                store[key].append(values[key][selected])
        previous.update(
            symbol=int(symbol[-1]), bid=int(bid[-1]), ask=int(ask[-1]),
            bid_size=int(bid_size[-1]), ask_size=int(ask_size[-1]), signal=int(signal[-1])
        )
    data = {key: np.concatenate(store[key]) for key in keys}
    order = np.lexsort((data["ts"], data["episode"]))
    data = {key: value[order] for key, value in data.items()}
    duplicate = np.r_[False, (data["episode"][1:] == data["episode"][:-1]) & (data["ts"][1:] == data["ts"][:-1])]
    return {key: value[~duplicate] for key, value in data.items()}


def safe_lag(index: np.ndarray, lag: int, segment_start: np.ndarray) -> np.ndarray:
    return np.maximum(index - lag, segment_start[index])


def build_features(rows, series, data, starts, directions, crosses):
    ts = data["ts"]
    episode = data["episode"].astype(np.int64)
    direction = directions[episode].astype(np.float64)
    cadence_index = np.searchsorted(rows["ts"], ts, side="right") - 1
    cadence_index = np.maximum(cadence_index, 0)
    valid = rows["symbol"][cadence_index] == rows["symbol"][crosses[episode]]
    if not np.all(valid):
        data = {key: value[valid] for key, value in data.items()}
        ts, episode, direction, cadence_index = ts[valid], episode[valid], direction[valid], cadence_index[valid]
    mid = (data["bid"].astype(np.float64) + data["ask"].astype(np.float64)) * 0.5 / PRICE_SCALE
    bid_size = data["bid_size"].astype(np.float64)
    ask_size = data["ask_size"].astype(np.float64)
    micro = (bid_size * data["ask"] + ask_size * data["bid"]) / np.maximum(bid_size + ask_size, 1) / PRICE_SCALE
    micro_in = direction * (micro - mid) / TICK_SIZE
    lag1 = safe_lag(cadence_index, 1, series.segment_start)
    lag2 = safe_lag(cadence_index, 2, series.segment_start)
    lag5 = safe_lag(cadence_index, 5, series.segment_start)
    gap = direction * series.gap_ticks[cadence_index]
    gap1 = direction * series.gap_ticks[lag1]
    gap2 = direction * series.gap_ticks[lag2]
    seconds = (ts.astype(np.int64) // NS_SECOND) % 86_400
    time_since = (ts - starts[episode]).astype(np.float64) / NS_SECOND
    event_rate = rows["count_all"][cadence_index].astype(np.float64)
    B0 = np.column_stack([
        gap,
        direction * (series.session_vwap[cadence_index] - mid) / TICK_SIZE,
        gap - gap1,
        gap - 2 * gap1 + gap2,
        direction * (series.mid[cadence_index] - series.mid[lag1]) / TICK_SIZE,
        direction * (series.mid[cadence_index] - series.mid[lag5]) / TICK_SIZE,
        direction * (series.lines.vwap_5m[cadence_index] - series.lines.vwap_5m[lag1]) / TICK_SIZE,
        direction * (series.lines.vwap_5m[cadence_index] - series.lines.vwap_5m[lag5]) / TICK_SIZE,
        series.volatility_30_ticks[cadence_index],
        (data["ask"] - data["bid"]) / (TICK_SIZE * PRICE_SCALE),
        time_since,
        np.sin(2 * np.pi * seconds / 86_400),
        np.cos(2 * np.pi * seconds / 86_400),
        np.log1p(event_rate),
        np.log1p(event_rate) - np.log1p(rows["count_all"][lag1].astype(np.float64)),
    ])
    B1 = np.column_stack([
        micro_in,
        direction * (bid_size - ask_size) / np.maximum(bid_size + ask_size, 1),
        causal_ewma(micro_in, ts, episode, 100_000_000),
        causal_ewma(micro_in, ts, episode, 250_000_000),
        causal_ewma(micro_in, ts, episode, 500_000_000),
        causal_ewma(micro_in, ts, episode, 2_000_000_000),
    ])
    rb = rows
    depth1 = rb["bid_size_1"][cadence_index].astype(np.float64) + rb["ask_size_1"][cadence_index]
    depth10 = rb["bid_size_10"][cadence_index].astype(np.float64) + rb["ask_size_10"][cadence_index]
    imbalance = lambda b, a: direction * (b.astype(np.float64) - a.astype(np.float64)) / np.maximum(b.astype(np.float64) + a.astype(np.float64), 1)
    flow = lambda inward, outward: direction * (inward.astype(np.float64) - outward.astype(np.float64)) / np.maximum(inward.astype(np.float64) + outward.astype(np.float64), 1)
    B2 = np.column_stack([
        imbalance(rb["bid_size_5"][cadence_index], rb["ask_size_5"][cadence_index]),
        imbalance(rb["bid_size_10"][cadence_index], rb["ask_size_10"][cadence_index]),
        imbalance(rb["bid_count_1"][cadence_index], rb["ask_count_1"][cadence_index]),
        imbalance(rb["bid_count_10"][cadence_index], rb["ask_count_10"][cadence_index]),
        np.log1p(depth1), np.log1p(depth10),
        direction * series.lines.pressure_score[cadence_index],
        direction * series.lines.absorption_replenishment_score[cadence_index],
        direction * series.lines.persistent_score[cadence_index],
        direction * series.lines.sweep_score[cadence_index],
        flow(rb["add_bid"][cadence_index], rb["add_ask"][cadence_index]),
        flow(rb["cancel_ask"][cadence_index], rb["cancel_bid"][cadence_index]),
        flow(rb["trade_buy"][cadence_index], rb["trade_sell"][cadence_index]),
        np.log1p(rb["count_cancel"][cadence_index]),
        np.log1p(rb["count_trade"][cadence_index]),
        np.log1p(rb["count_add"][cadence_index]),
    ])
    action = data["action"]
    side_sign = np.where(data["side"] == ord("B"), 1.0, np.where(data["side"] == ord("A"), -1.0, 0.0))
    B3 = np.column_stack([
        action == ord("A"), action == ord("C"), action == ord("M"), action == ord("T"), action == ord("F"),
        direction * side_sign,
        np.log1p(data["size"].astype(np.float64)) / np.log(10.0),
    ])
    X = np.nan_to_num(np.column_stack([B0, B1, B2, B3]).astype(np.float32), nan=0.0, posinf=20.0, neginf=-20.0)
    return data, X, cadence_index, direction, mid


def label_paths(data, directions):
    n = len(data["ts"])
    labels = np.ones((n, len(HORIZONS_NS)), dtype=np.int8)
    inward_all = np.full(n, -1, dtype=np.int64)
    outward_all = np.full(n, -1, dtype=np.int64)
    for episode in np.unique(data["episode"]):
        index = np.flatnonzero(data["episode"] == episode)
        mid_half_ticks = np.rint((data["bid"][index] + data["ask"][index]) / (TICK_SIZE * PRICE_SCALE)).astype(np.int64)
        oriented = int(directions[int(episode)]) * mid_half_ticks
        inward, outward = next_fixed_barriers(oriented, 4)
        labels[index] = competing_labels(data["ts"][index], inward, outward)
        inward_all[index[inward >= 0]] = index[inward[inward >= 0]]
        outward_all[index[outward >= 0]] = index[outward[outward >= 0]]
    return labels, inward_all, outward_all


def pnl_at_30s(data, directions, inward, outward):
    pnl = np.empty(len(data["ts"]), dtype=np.float32)
    exit_index = np.empty(len(data["ts"]), dtype=np.int64)
    for episode in np.unique(data["episode"]):
        idx = np.flatnonzero(data["episode"] == episode)
        ts = data["ts"][idx]
        deadline_local = np.searchsorted(ts, ts + HORIZONS_NS[MODEL_HORIZON_COLUMN], side="right") - 1
        deadline = idx[np.maximum(deadline_local, 0)]
        ii, oo = inward[idx], outward[idx]
        in_ok = (ii >= 0) & (data["ts"][np.maximum(ii, 0)] <= ts + HORIZONS_NS[MODEL_HORIZON_COLUMN])
        out_ok = (oo >= 0) & (data["ts"][np.maximum(oo, 0)] <= ts + HORIZONS_NS[MODEL_HORIZON_COLUMN])
        chosen = deadline.copy()
        chosen[in_ok & (~out_ok | (ii < oo))] = ii[in_ok & (~out_ok | (ii < oo))]
        chosen[out_ok & (~in_ok | (oo < ii))] = oo[out_ok & (~in_ok | (oo < ii))]
        exit_index[idx] = chosen
    direction = directions[data["episode"].astype(np.int64)]
    entry = np.where(direction > 0, data["ask"], data["bid"]).astype(np.float64) / PRICE_SCALE
    exit_px = np.where(direction > 0, data["bid"][exit_index], data["ask"][exit_index]).astype(np.float64) / PRICE_SCALE
    gross = direction * (exit_px - entry)
    commission = usd_per_million_round_trip_commission(entry, exit_px, quantity_units=1.0, rate_usd_per_million=25.0)
    pnl[:] = gross - commission
    return pnl, exit_index


def save_month(month: int):
    rows = load_cadence(month_path(month, "cadence"))
    series, starts, ends, symbols, directions, crosses = episode_intervals(rows)
    data = collect_candidates(month_path(month, "events"), starts, ends, symbols)
    data, X, cadence_index, direction, mid = build_features(rows, series, data, starts, directions, crosses)
    labels, inward, outward = label_paths(data, directions)
    pnl30, exit_index = pnl_at_30s(data, directions, inward, outward)
    cache = FEATURES / f"fourth_competing_risks_{month}.npz"
    np.savez_compressed(
        cache, X=X, labels=labels, pnl30=pnl30, episode=data["episode"], ts=data["ts"],
        cadence_index=cadence_index, direction=direction.astype(np.int8), mid=mid.astype(np.float32),
    )
    return cache, len(starts), len(data["ts"])


def stratified_sample(y, maximum, seed):
    if len(y) <= maximum:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    result = []
    for cls in (0, 1, 2):
        idx = np.flatnonzero(y == cls)
        take = min(len(idx), max(1, round(maximum * len(idx) / len(y))))
        result.append(rng.choice(idx, take, replace=False))
    return np.sort(np.concatenate(result))


def metrics(y, probability):
    pred = np.argmax(probability, axis=1)
    return {
        "samples": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "log_loss": float(log_loss(y, probability, labels=[0, 1, 2])),
        "class_pct_O_N_I": [float(100 * np.mean(y == cls)) for cls in (0, 1, 2)],
    }


def train_models(train, valid):
    y_train = train["labels"][:, MODEL_HORIZON_COLUMN]
    y_valid = valid["labels"][:, MODEL_HORIZON_COLUMN]
    results, probabilities = {}, {}
    for number, (block, end) in enumerate(BLOCK_ENDS.items()):
        li = stratified_sample(y_train, MAX_LOGISTIC_ROWS, 10 + number)
        scaler = StandardScaler().fit(train["X"][li, :end])
        logistic = LogisticRegression(max_iter=150, C=0.5, class_weight="balanced", solver="lbfgs")
        logistic.fit(scaler.transform(train["X"][li, :end]), y_train[li])
        lp = logistic.predict_proba(scaler.transform(valid["X"][:, :end]))
        results[f"logistic_{block}"] = metrics(y_valid, lp)

        ti = stratified_sample(y_train, MAX_TREE_ROWS, 100 + number)
        tree = xgb.XGBClassifier(
            n_estimators=180, max_depth=6, learning_rate=0.06, subsample=0.8,
            colsample_bytree=0.8, objective="multi:softprob", num_class=3,
            eval_metric="mlogloss", tree_method="hist", device="cuda", n_jobs=4,
            reg_lambda=3.0, random_state=20260806 + number,
        )
        tree.fit(train["X"][ti, :end], y_train[ti], verbose=False)
        tp = tree.predict_proba(valid["X"][:, :end])
        results[f"xgboost_{block}"] = metrics(y_valid, tp)
        probabilities[block] = tp
    return results, probabilities


def horizon_baselines(dataset):
    return {
        f"{h / 1e9:g}s": {"O_pct": float(100 * np.mean(dataset["labels"][:, i] == 0)), "N_pct": float(100 * np.mean(dataset["labels"][:, i] == 1)), "I_pct": float(100 * np.mean(dataset["labels"][:, i] == 2))}
        for i, h in enumerate(HORIZONS_NS)
    }


def one_per_episode_policy(dataset, probability, class_pnl, threshold):
    ev = probability @ class_pnl
    eligible = (probability[:, 2] > probability[:, 0]) & (ev > threshold)
    chosen = []
    for episode in np.unique(dataset["episode"]):
        idx = np.flatnonzero((dataset["episode"] == episode) & eligible)
        if len(idx):
            chosen.append(int(idx[0]))
    chosen = np.asarray(chosen, dtype=np.int64)
    pnl = dataset["pnl30"][chosen] if len(chosen) else np.empty(0)
    return {
        "trades": int(len(chosen)), "coverage_episode_pct": float(100 * len(chosen) / max(len(np.unique(dataset["episode"])), 1)),
        "total_pnl_usd": float(np.sum(pnl)), "mean_pnl_usd": float(np.mean(pnl)) if len(pnl) else 0.0,
        "win_rate_pct": float(100 * np.mean(pnl > 0)) if len(pnl) else 0.0,
    }


def cost_gate(train, valid, valid_probability):
    y = train["labels"][:, MODEL_HORIZON_COLUMN]
    class_pnl = np.asarray([np.mean(train["pnl30"][y == cls]) for cls in (0, 1, 2)])
    # Threshold is frozen at zero economic EV; no July tuning.
    return {"june_class_mean_pnl_O_N_I": class_pnl.tolist(), "threshold_usd": 0.0, "july": one_per_episode_policy(valid, valid_probability, class_pnl, 0.0)}


def write_report(report):
    lines = [
        "# Fourth experiment — event-level competing risks", "",
        "Июнь использован для обучения, июль — только validation. Финального untouched test нет: августовские данные отсутствуют.", "",
        "Candidate sampling: реальные BBO/sign/trade/material add-cancel события с cap 25 ms и causal snapshot 100 ms внутри purged 2t VWAP-эпизодов. O/N/I означают outward/neither/inward для симметричных ±2 GC ticks.", "",
        "## Итог", "",
        report["conclusion"], "",
        "| Model | Accuracy | Macro-F1 | Log loss |", "|---|---:|---:|---:|",
    ]
    for name, value in report["models"].items():
        lines.append(f"| {name} | {100*value['accuracy']:.2f}% | {value['macro_f1']:.4f} | {value['log_loss']:.4f} |")
    incoming = report.get("incoming_trade_price", {}).get("horizons", {})
    if incoming:
        lines.extend(["", "## Incoming trade-price model", "", "| Horizon | Current-mid MAE | Quantile P50 MAE |", "|---:|---:|---:|"])
        for horizon, item in incoming.items():
            lines.append(f"| {horizon} | {item['baseline_current_mid_mae_ticks']:.3f}t | {item['p50_mae_ticks']:.3f}t |")
    lines.extend(["", "## Cost-aware gate", "", f"Class mean PnL June O/N/I: `{report['cost_gate']['june_class_mean_pnl_O_N_I']}` USD. July: `{report['cost_gate']['july']}`.", "", "## Ограничения", "", "B3 содержит доступные individual MBO-message поля (action/side/size), но не полные order age, FIFO position, survival и exact refill: текущий extractor их не сохраняет. Поэтому Δ(B3−B2) — частичная, а не окончательная проверка L3. PnL — Databento GC BBO proxy 1 oz, $25/$1m/side; это не cTrader/XAUUSD latency test.", ""])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    cache_info = {}
    for month in MONTHS:
        cache = FEATURES / f"fourth_competing_risks_{month}.npz"
        if not cache.exists():
            path, episodes, candidates = save_month(month)
            cache_info[str(month)] = {"path": path.relative_to(ROOT).as_posix(), "episodes": episodes, "candidates": candidates}
    train_npz = np.load(FEATURES / "fourth_competing_risks_202606.npz")
    valid_npz = np.load(FEATURES / "fourth_competing_risks_202607.npz")
    train = {key: train_npz[key] for key in train_npz.files}
    valid = {key: valid_npz[key] for key in valid_npz.files}
    models, probabilities = train_models(train, valid)
    gate = cost_gate(train, valid, probabilities["B3"])
    delta = models["xgboost_B3"]["log_loss"] - models["xgboost_B2"]["log_loss"]
    conclusion = (
        "Green-state не доказан: cost-aware gate не получил устойчивой прибыли на July validation. "
        if gate["july"]["total_pnl_usd"] <= 0 else
        "Найден предварительный green-state на July validation, но он требует полностью закрытого August test. "
    )
    conclusion += f"Частичный MBO B3 изменил XGBoost log-loss относительно B2 на {delta:+.6f}."
    report = {
        "design": {"train": 202606, "validation": 202607, "final_test": None, "horizons_seconds": (HORIZONS_NS / 1e9).tolist(), "barriers_ticks": 2, "candidate_event_cap_ms": 25, "snapshot_ms": 100, "execution": "GC BBO, 1 oz, $25 per $1m per side"},
        "cache": cache_info,
        "samples": {"june": int(len(train["X"])), "july": int(len(valid["X"])), "june_episodes": int(len(np.unique(train["episode"]))), "july_episodes": int(len(np.unique(valid["episode"])))},
        "horizon_distribution": {"june": horizon_baselines(train), "july": horizon_baselines(valid)},
        "models": models, "partial_mbo_delta_xgb_logloss_B3_minus_B2": delta,
        "cost_gate": gate, "conclusion": conclusion,
    }
    incoming_path = ROOT / "artifacts/reports/incoming_trade_price_quantiles.json"
    if incoming_path.exists():
        report["incoming_trade_price"] = json.loads(incoming_path.read_text(encoding="utf-8"))
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    names = list(models)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    axes[0].bar(names, [models[n]["macro_f1"] for n in names]); axes[0].tick_params(axis="x", rotation=50); axes[0].set_title("July macro-F1")
    axes[1].bar(names, [models[n]["log_loss"] for n in names]); axes[1].tick_params(axis="x", rotation=50); axes[1].set_title("July log-loss (lower better)")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "ablation.png"); plt.close(fig)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_report(report)
    print(json.dumps({"report": str(REPORT_JSON), "conclusion": conclusion}, indent=2))


if __name__ == "__main__":
    main()
