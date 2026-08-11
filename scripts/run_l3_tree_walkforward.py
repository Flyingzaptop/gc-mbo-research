from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.tree import DecisionTreeRegressor, export_text


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "mbo_rule_discovery"
MONTHS = (202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605)
FOLD_MONTHS = (202601, 202602, 202603, 202604, 202605)
HORIZONS = (900, 1_800, 3_600)
DEPTHS = (3, 4)
MIN_LEAVES = (2_000, 5_000)
POLICY_THRESHOLDS = (0.0, 0.25, 0.50, 1.00)


def profit_factor(values: np.ndarray) -> float | None:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    return positive / negative if negative > 0 else None


def metrics(values: np.ndarray) -> dict[str, float | int | None]:
    if not len(values):
        return {"trades": 0, "total": 0.0, "mean": None, "win_rate": None, "pf": None}
    return {
        "trades": int(len(values)),
        "total": float(values.sum()),
        "mean": float(values.mean()),
        "win_rate": float(np.mean(values > 0)),
        "pf": profit_factor(values),
    }


def sequential_values(
    event_ts: np.ndarray,
    selected: np.ndarray,
    values: np.ndarray,
    horizon: int,
) -> np.ndarray:
    accepted = []
    available_ts = -1
    for index in np.flatnonzero(selected):
        timestamp = int(event_ts[index])
        if timestamp < available_ts:
            continue
        accepted.append(float(values[index]))
        available_ts = timestamp + horizon * 1_000_000_000
    return np.asarray(accepted, dtype=np.float64)


def leaf_policy(
    leaf: np.ndarray,
    long_net: np.ndarray,
    short_net: np.ndarray,
) -> dict[int, tuple[int, float]]:
    policy = {}
    for leaf_id in np.unique(leaf):
        mask = leaf == leaf_id
        long_mean = float(long_net[mask].mean())
        short_mean = float(short_net[mask].mean())
        policy[int(leaf_id)] = (1, long_mean) if long_mean >= short_mean else (-1, short_mean)
    return policy


def feature_sets(frame: pl.DataFrame) -> dict[str, list[str]]:
    cadence = [
        "qimb1", "qimb5", "qimb10", "micro_signal",
        "trade_imb_5", "trade_imb_30", "trade_imb_60",
        "book_flow_5", "book_flow_30", "book_flow_60", "cancel_flow_10",
        "momentum_5", "momentum_30", "momentum_60", "momentum_300",
        "volume_shock_30", "volume_shock_60", "entry_spread_ticks",
    ]
    l3 = [name for name in frame.columns if name.startswith(("support_", "resistance_"))]
    return {"cadence": cadence, "l3": l3, "combined": cadence + l3}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pl.concat(
        [pl.read_parquet(FEATURES / f"l3_uniform_{month}.snapshots.parquet") for month in MONTHS],
        how="vertical_relaxed",
    )
    month = frame["month"].to_numpy()
    event_ts = frame["event_ts"].to_numpy()
    rows = []
    model_registry: dict[str, tuple[DecisionTreeRegressor, list[str], dict[int, tuple[int, float]]]] = {}
    for set_name, names in feature_sets(frame).items():
        matrix = frame.select(names).to_numpy().astype(np.float32)
        matrix[~np.isfinite(matrix)] = 0.0
        for horizon in HORIZONS:
            long_all = frame[f"long_net_{horizon}s"].to_numpy().astype(np.float32)
            short_all = frame[f"short_net_{horizon}s"].to_numpy().astype(np.float32)
            target_all = (long_all - short_all) * 0.5
            for depth in DEPTHS:
                for minimum_leaf in MIN_LEAVES:
                    for fold_month in FOLD_MONTHS:
                        train = (month < fold_month) & np.isfinite(target_all)
                        test = (month == fold_month) & np.isfinite(target_all)
                        model = DecisionTreeRegressor(
                            max_depth=depth,
                            min_samples_leaf=minimum_leaf,
                            random_state=42,
                        )
                        model.fit(matrix[train], target_all[train])
                        train_leaf = model.apply(matrix[train])
                        policy = leaf_policy(train_leaf, long_all[train], short_all[train])
                        test_leaf = model.apply(matrix[test])
                        test_long = long_all[test]
                        test_short = short_all[test]
                        test_ts = event_ts[test]
                        for threshold in POLICY_THRESHOLDS:
                            direction = np.zeros(len(test_leaf), dtype=np.int8)
                            expected = np.full(len(test_leaf), -np.inf, dtype=np.float32)
                            for leaf_id, (side, leaf_expected) in policy.items():
                                mask = test_leaf == leaf_id
                                direction[mask] = side
                                expected[mask] = leaf_expected
                            selected = expected > threshold
                            pnl = np.where(direction > 0, test_long, test_short)
                            independent = pnl[selected]
                            sequential = sequential_values(test_ts, selected, pnl, horizon)
                            independent_metrics = metrics(independent)
                            sequential_metrics = metrics(sequential)
                            config_id = (
                                f"{set_name}_h{horizon}_d{depth}_l{minimum_leaf}_"
                                f"p{threshold:.2f}"
                            )
                            rows.append(
                                {
                                    "config_id": config_id,
                                    "feature_set": set_name,
                                    "horizon": horizon,
                                    "depth": depth,
                                    "minimum_leaf": minimum_leaf,
                                    "policy_threshold": threshold,
                                    "fold_month": fold_month,
                                    **{f"independent_{key}": value for key, value in independent_metrics.items()},
                                    **{f"sequential_{key}": value for key, value in sequential_metrics.items()},
                                }
                            )
                        key = f"{set_name}_h{horizon}_d{depth}_l{minimum_leaf}"
                        if fold_month == FOLD_MONTHS[-1]:
                            model_registry[key] = (model, names, policy)

    results = pl.DataFrame(rows)
    results.write_parquet(OUTPUT / "l3_tree_walkforward_folds.parquet", compression="zstd")
    aggregate = (
        results.group_by(
            ["config_id", "feature_set", "horizon", "depth", "minimum_leaf", "policy_threshold"]
        )
        .agg(
            pl.col("sequential_trades").sum(),
            pl.col("sequential_total").sum(),
            (pl.col("sequential_total") > 0).sum().alias("positive_months"),
            pl.col("sequential_total").min().alias("worst_month"),
            pl.col("sequential_mean").mean().alias("mean_trade_across_months"),
            pl.col("independent_mean").mean().alias("mean_independent_across_months"),
        )
        .sort(["positive_months", "sequential_total"], descending=True)
    )
    aggregate.write_csv(OUTPUT / "l3_tree_walkforward_summary.csv")
    qualified = aggregate.filter(
        (pl.col("positive_months") >= 4)
        & (pl.col("sequential_total") > 0)
        & (pl.col("sequential_trades") >= 50)
    )
    summary = {
        "candidate_rows": frame.height,
        "configs": aggregate.height,
        "qualified_configs": qualified.height,
        "qualification": "positive total, >=4/5 positive months, >=50 sequential trades",
        "best": aggregate.head(10).to_dicts(),
    }
    (OUTPUT / "l3_tree_walkforward_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if qualified.height:
        winner = qualified.row(0, named=True)
        base_key = (
            f"{winner['feature_set']}_h{winner['horizon']}_d{winner['depth']}_"
            f"l{winner['minimum_leaf']}"
        )
        model, names, policy = model_registry[base_key]
        joblib.dump(
            {"model": model, "features": names, "leaf_policy": policy, "config": winner},
            OUTPUT / "l3_tree_candidate.joblib",
        )
        (OUTPUT / "l3_tree_candidate_rules.txt").write_text(
            export_text(model, feature_names=names) + "\n\nLeaf policy:\n" + json.dumps(policy, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

