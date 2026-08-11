from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("artifacts/reports/frozen_exit_300s")
MONTHS = [202601, 202602, 202603, 202604, 202605, 202606, 202607]
POLICIES = [
    "fixed_30s",
    "fixed_60s",
    "fixed_120s",
    "fixed_300s",
    "barrier_10t",
    "barrier_20t",
    "barrier_40t",
    "flow_reversal",
]


def max_closed_drawdown(values: np.ndarray) -> float:
    if not len(values):
        return float("nan")
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[1:]
    return float((equity - peak).min())


def bootstrap_daily(daily: np.ndarray) -> tuple[float, float]:
    if len(daily) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(73941)
    samples = rng.choice(daily, size=(5000, len(daily)), replace=True).sum(axis=1)
    return tuple(float(value) for value in np.quantile(samples, [0.025, 0.975]))


def select_cell(pool: pd.DataFrame, outcomes: pd.DataFrame, policy: str) -> tuple[pd.DataFrame, dict[str, int]]:
    lookup = outcomes[outcomes.policy == policy].set_index("candidate_id")
    next_free = 0
    attempts = no_fills = incomplete = 0
    selected: list[dict[str, object]] = []
    for row in pool.sort_values(["arrival_ts", "candidate_id"]).itertuples(index=False):
        if int(row.arrival_ts) < next_free:
            continue
        attempts += 1
        if int(row.fill_ts) == 0:
            no_fills += 1
            next_free = int(row.cancel_ack_ts)
            continue
        if int(row.candidate_id) not in lookup.index:
            raise RuntimeError(f"missing outcome {row.candidate_id}/{policy}")
        outcome = lookup.loc[int(row.candidate_id)]
        if int(outcome.completed) != 1:
            incomplete += 1
            next_free = int(row.fill_ts) + 300_000_000_000
            continue
        next_free = int(outcome.exit_ts)
        record = row._asdict()
        for column, value in outcome.items():
            if column not in {"candidate_id", "policy"}:
                record[column] = value
        record["policy"] = policy
        record["group_id"] = f"{row.scheme}_{int(row.month)}_L{int(row.latency_ms)}_{policy}"
        record["day"] = pd.Timestamp(int(row.fill_ts), unit="ns", tz="UTC").strftime("%Y-%m-%d")
        selected.append(record)
    return pd.DataFrame(selected), {"attempts": attempts, "no_fills": no_fills, "incomplete": incomplete}


def summarize(group: pd.DataFrame, counters: dict[str, int]) -> dict[str, object]:
    values = group.net_usd.to_numpy(dtype=float) if len(group) else np.array([])
    daily = group.groupby("day").net_usd.sum().sort_index() if len(group) else pd.Series(dtype=float)
    total = float(values.sum())
    top5 = float(daily.nlargest(5).sum() / total) if total > 0 else float("nan")
    ci_low, ci_high = bootstrap_daily(daily.to_numpy())
    return {
        **counters,
        "trades": int(len(group)),
        "net_sum_usd": total,
        "net_ev_usd": float(values.mean()) if len(values) else float("nan"),
        "win_rate": float((values > 0).mean()) if len(values) else float("nan"),
        "positive_day_rate": float((daily > 0).mean()) if len(daily) else float("nan"),
        "top5_day_profit_share": top5,
        "closed_trade_max_drawdown_usd": max_closed_drawdown(values),
        "monthly_bootstrap_ci_low": ci_low,
        "monthly_bootstrap_ci_high": ci_high,
        "mean_exact_mfe_usd": float(group.exact_mfe_usd.mean()) if len(group) else float("nan"),
        "mean_exact_mae_usd": float(group.exact_mae_usd.mean()) if len(group) else float("nan"),
        "worst_exact_mae_usd": float(group.exact_mae_usd.min()) if len(group) else float("nan"),
        "mean_trade_mtm_dd_usd": float(group.trade_mtm_max_dd_usd.mean()) if len(group) else float("nan"),
        "worst_trade_mtm_dd_usd": float(group.trade_mtm_max_dd_usd.min()) if len(group) else float("nan"),
        "mean_hold_s": float(((group.exit_ts - group.fill_ts) / 1e9).mean()) if len(group) else float("nan"),
        "max_hold_s": float(((group.exit_ts - group.fill_ts) / 1e9).max()) if len(group) else float("nan"),
    }


def main() -> None:
    ledgers: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    for month in MONTHS:
        pool = pd.read_csv(OUT / f"candidate_pool_{month}.csv")
        outcomes = pd.read_csv(OUT / f"exit_outcomes_{month}.csv")
        expected = int(pool.fillable.sum()) * len(POLICIES)
        if len(outcomes) != expected:
            raise RuntimeError(f"outcome coverage {month}: {len(outcomes)} != {expected}")
        for scheme in sorted(pool.scheme.unique()):
            for latency_ms in sorted(pool.latency_ms.unique()):
                cell_pool = pool[(pool.scheme == scheme) & (pool.latency_ms == latency_ms)]
                for policy in POLICIES:
                    selected, counters = select_cell(cell_pool, outcomes, policy)
                    if len(selected):
                        ledgers.append(selected)
                    metrics = summarize(selected, counters)
                    summaries.append(
                        {
                            "scheme": scheme,
                            "month": month,
                            "latency_ms": latency_ms,
                            "policy": policy,
                            **metrics,
                        }
                    )
    ledger = pd.concat(ledgers, ignore_index=True)
    ledger.sort_values(["month", "group_id", "fill_ts"], inplace=True)
    ledger.to_csv(OUT / "sequential_ledger.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "policy_monthly_summary_pre_mtm.csv", index=False)

    daily = (
        ledger.groupby(["scheme", "month", "latency_ms", "policy", "day"], as_index=False)
        .agg(trades=("net_usd", "size"), net_usd=("net_usd", "sum"), wins=("net_usd", lambda x: int((x > 0).sum())))
    )
    daily.to_csv(OUT / "daily_pnl.csv", index=False)

    sides = (
        ledger.assign(direction=np.where(ledger.side > 0, "long", "short"))
        .groupby(["scheme", "month", "latency_ms", "policy", "direction"], as_index=False)
        .agg(trades=("net_usd", "size"), net_usd=("net_usd", "sum"), ev_usd=("net_usd", "mean"))
    )
    sides.to_csv(OUT / "direction_breakdown.csv", index=False)

    # Compute hold duration separately without fragile groupby access to fill_ts.
    ledger_with_hold = ledger.assign(hold_s=(ledger.exit_ts - ledger.fill_ts) / 1e9)
    reasons = (
        ledger_with_hold.groupby(["scheme", "month", "latency_ms", "policy", "exit_reason"], as_index=False)
        .agg(trades=("net_usd", "size"), net_usd=("net_usd", "sum"), mean_hold_s=("hold_s", "mean"))
    )
    reasons.to_csv(OUT / "exit_reason_breakdown.csv", index=False)

    # A separate compact ledger per month is the input to exact portfolio MTM replay.
    for month, block in ledger.groupby("month"):
        block[["group_id", "fill_ts", "exit_ts", "side", "entry_raw", "net_usd"]].to_csv(
            OUT / f"mtm_ledger_{int(month)}.csv", index=False
        )
    print(f"ledger trades={len(ledger)} groups={ledger.group_id.nunique()}")


if __name__ == "__main__":
    main()
