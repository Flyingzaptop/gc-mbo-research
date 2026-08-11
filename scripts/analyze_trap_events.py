from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gc_mbo.fifo_horizon import HORIZON_COUNT, load_fifo_horizon
from analyze_fifo_horizon import BASE_COST, BASE_LATENCY_MS, GC_MULTIPLIER, PRICE_SCALE, target, valid_mask


MONTHS = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605, 202606, 202607]


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/reports/information_lifetime"))
    return parser.parse_args()


def load(root: Path, month: int) -> dict[str, object]:
    metadata = pd.read_csv(root / f"trap_{month}.csv")
    labels, latencies, horizons = load_fifo_horizon(root / f"trap_fifo_{month}.labels.bin.zst")
    rows = labels[labels["latency_ms"] == BASE_LATENCY_MS].copy()
    if len(rows) != len(metadata) or not np.array_equal(rows["sample_index"], metadata.sample_index.to_numpy()):
        raise RuntimeError(f"trap sample mismatch {month}")
    ts = rows["arrival_ts"].copy()
    days = (ts.astype("datetime64[ns]").astype("datetime64[D]").astype(np.int64)).astype(np.int32)
    direction = metadata.direction.to_numpy(dtype=np.int8)
    attack = metadata.attack_qty.to_numpy(dtype=np.float64)
    refill = metadata.refill_qty.to_numpy(dtype=np.float64)
    quiet = metadata.quiet_ms.to_numpy(dtype=np.float64)
    strength = np.log1p(attack) * np.minimum(refill / np.maximum(attack, 1.0), 4.0) / (1.0 + quiet / 1000.0)
    return {"month": month, "metadata": metadata, "rows": rows, "ts": ts, "days": days,
            "direction": direction, "strength": strength, "horizons": horizons, "latencies": latencies}


def independent(ts: np.ndarray, eligible: np.ndarray, horizon_ns: int) -> np.ndarray:
    chosen: list[int] = []
    next_free = 0
    for index in np.flatnonzero(eligible):
        now = int(ts[index])
        if now >= next_free:
            chosen.append(int(index))
            next_free = now + horizon_ns
    return np.asarray(chosen, dtype=np.int64)


def bootstrap(values: np.ndarray, days: np.ndarray, seed: int = 404) -> tuple[float, float]:
    unique, inverse = np.unique(days, return_inverse=True)
    if len(unique) < 2:
        return np.nan, np.nan
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(unique), size=(2000, len(unique)))
    means = sums[selected].sum(axis=1) / counts[selected].sum(axis=1)
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def curve(split: str, data: dict[str, object]) -> list[dict[str, object]]:
    rows = data["rows"]
    direction = data["direction"]
    output = []
    for h, horizon_ns in enumerate(data["horizons"]):
        good, mid, long_pnl, short_pnl = target(rows, h)
        idx = independent(data["ts"], good, int(horizon_ns))
        signed_mid = direction[idx] * mid[idx]
        executable = np.where(direction[idx] > 0, long_pnl[idx], short_pnl[idx])
        net = executable - BASE_COST
        daily = pd.Series(net).groupby(data["days"][idx]).sum()
        ci = bootstrap(net, data["days"][idx]) if len(idx) else (np.nan, np.nan)
        signed_strength = direction[idx] * data["strength"][idx]
        ic = spearmanr(signed_strength, mid[idx]).statistic if len(idx) >= 5 else np.nan
        output.append({
            "split": split, "horizon_s": float(horizon_ns) / 1e9,
            "raw_event_count": int(good.sum()), "independent_event_count": int(len(idx)),
            "strength_ic": float(ic),
            "signed_mid_markout_mean_usd": float(np.mean(signed_mid)) if len(idx) else np.nan,
            "signed_executable_bbo_mean_usd": float(np.mean(executable)) if len(idx) else np.nan,
            "gross_ev_usd": float(np.mean(executable)) if len(idx) else np.nan,
            "net_ev_usd": float(np.mean(net)) if len(idx) else np.nan,
            "net_ev_ci_low": ci[0], "net_ev_ci_high": ci[1],
            "net_sum_usd": float(np.sum(net)),
            "positive_day_rate": float(np.mean(daily.to_numpy() > 0)) if len(daily) else np.nan,
        })
    return output


def maker_cell(data: dict[str, object], ttl_ns: int, post: int, post_ns: int) -> dict[str, object]:
    rows = data["rows"]
    direction = data["direction"]
    next_free = 0
    attempts = fills = races = unscored = 0
    pnl: list[float] = []
    pnl_days: list[int] = []
    ages: list[float] = []
    bid_valid = valid_mask(rows, post, "bid_markout_valid_mask")
    ask_valid = valid_mask(rows, post, "ask_markout_valid_mask")
    cancel_latency = BASE_LATENCY_MS * 1_000_000
    for index in range(len(rows)):
        arrival = int(rows["arrival_ts"][index])
        if rows["entry_valid"][index] == 0 or arrival < next_free:
            continue
        attempts += 1
        side = int(direction[index])
        fill = int(rows["bid_fill_ts"][index] if side > 0 else rows["ask_fill_ts"][index])
        cancel_sent = arrival + ttl_ns
        cancel_ack = cancel_sent + cancel_latency
        if fill == 0 or fill > cancel_ack:
            next_free = cancel_ack
            continue
        fills += 1
        races += int(fill > cancel_sent)
        ages.append((fill - arrival) / 1e9)
        next_free = fill + post_ns
        okay = bool(bid_valid[index] if side > 0 else ask_valid[index])
        if not okay:
            unscored += 1
            continue
        if side > 0:
            gross = float(rows["bid_markout_bid_px"][index, post] - rows["bid_price_px"][index]) / PRICE_SCALE * GC_MULTIPLIER
        else:
            gross = float(rows["ask_price_px"][index] - rows["ask_markout_ask_px"][index, post]) / PRICE_SCALE * GC_MULTIPLIER
        pnl.append(gross - BASE_COST)
        pnl_days.append(int(data["days"][index]))
    daily = pd.Series(pnl).groupby(pnl_days).sum() if pnl else pd.Series(dtype=float)
    return {
        "attempts": attempts, "fills": fills, "scored_fills": len(pnl), "cancel_race_fills": races,
        "unscored_fills": unscored, "fill_rate": fills / attempts if attempts else np.nan,
        "signal_age_at_fill_mean_s": float(np.mean(ages)) if ages else np.nan,
        "signal_age_at_fill_median_s": float(np.median(ages)) if ages else np.nan,
        "signal_age_at_fill_p90_s": float(np.quantile(ages, 0.9)) if ages else np.nan,
        "net_ev_usd": float(np.mean(pnl)) if pnl else np.nan, "net_sum_usd": float(np.sum(pnl)),
        "positive_day_rate": float(np.mean(daily.to_numpy() > 0)) if len(daily) else np.nan,
    }


def main() -> None:
    cfg = args()
    data = [load(cfg.features, month) for month in MONTHS]
    train_items = data[:8]
    combined_train = {
        key: np.concatenate([item[key] for item in train_items])
        for key in ["rows", "ts", "days", "direction", "strength"]
    }
    combined_train["horizons"] = data[0]["horizons"]
    splits = [("train", combined_train), ("june", data[8]), ("july", data[9])]
    curve_rows = []
    for split, item in splits:
        curve_rows.extend(curve(split, item))
    curve_frame = pd.DataFrame(curve_rows)
    curve_frame.to_csv(cfg.output / "event_trap_lifetime.csv", index=False)

    matrix_rows = []
    for split, item in splits:
        for ttl in item["horizons"]:
            for post, post_ns in enumerate(item["horizons"]):
                matrix_rows.append({
                    "split": split, "order_ttl_s": float(ttl) / 1e9,
                    "post_fill_horizon_s": float(post_ns) / 1e9,
                    **maker_cell(item, int(ttl), post, int(post_ns)),
                })
    matrix = pd.DataFrame(matrix_rows)
    matrix.to_csv(cfg.output / "event_trap_maker_matrix.csv", index=False)
    june = matrix[(matrix.split == "june") & (matrix.scored_fills >= 20)]
    best = june.sort_values("net_sum_usd", ascending=False).iloc[0]
    july = matrix[(matrix.split == "july") & (matrix.order_ttl_s == best.order_ttl_s)
                  & (matrix.post_fill_horizon_s == best.post_fill_horizon_s)].iloc[0]
    summary = {
        "rule": "attack>=10 lots/500ms; same-level visible refill>=50%; price holds; pressure quiet>=100ms; opposite direction",
        "events": {"train": int(len(combined_train["rows"])), "june": int(len(data[8]["rows"])), "july": int(len(data[9]["rows"]))},
        "best_maker_on_june": best.to_dict(), "same_cell_july": july.to_dict(),
    }
    (cfg.output / "event_trap_metrics.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    report_path = cfg.output / "information_lifetime.md"
    with report_path.open("a", encoding="utf-8") as report:
        report.write(f"""

## Event-driven absorption/trap

Samples are emitted only when raw MBO shows an aggressive same-level attack >=10 lots within 500ms, visible replenishment >=50%, the attacked quote holds, and same-side pressure has been quiet for >=100ms. Direction is opposite the exhausted aggressor. No timer sampling and no ML are used.

Events: train {len(combined_train['rows']):,}, June {len(data[8]['rows']):,}, July {len(data[9]['rows']):,}. `event_trap_lifetime.csv` contains the full executable decay curve and independent-event/day statistics. `event_trap_maker_matrix.csv` separates TTL from post-fill holding.

Best trap-maker cell selected on June: TTL={best.order_ttl_s:g}s, post-fill={best.post_fill_horizon_s:g}s, June net ${best.net_sum_usd:,.2f} on {int(best.scored_fills)} fills. Identical July cell: net ${july.net_sum_usd:,.2f} on {int(july.scored_fills)} fills, positive-day rate {july.positive_day_rate:.1%}.
""")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
