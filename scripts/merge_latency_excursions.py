from pathlib import Path

import pandas as pd


OUT = Path("artifacts/reports/fifo_latency_stress")


def main() -> None:
    blotter = pd.read_csv(OUT / "frozen_ml_latency_blotter.csv")
    blotter.insert(0, "row_id", range(len(blotter)))
    replay = pd.concat(
        [pd.read_csv(OUT / "excursion_202606.csv"), pd.read_csv(OUT / "excursion_202607.csv")],
        ignore_index=True,
    )
    replay = replay[replay.observations > 0].copy()
    if len(replay) != len(blotter) or replay.row_id.duplicated().any():
        raise RuntimeError(f"replay coverage mismatch: {len(replay)} != {len(blotter)}")
    exact = blotter.merge(replay, on="row_id", validate="one_to_one")
    if not exact.completed.eq(1).all():
        raise RuntimeError("incomplete excursion replay")
    exact.to_csv(OUT / "frozen_ml_latency_blotter_exact.csv", index=False)

    summary = pd.read_csv(OUT / "frozen_ml_latency_summary.csv")
    extra = (
        exact.groupby(["split", "latency_ms", "ttl_s"], as_index=False)
        .agg(
            mean_exact_mfe_usd=("exact_mfe_usd", "mean"),
            mean_exact_mae_usd=("exact_mae_usd", "mean"),
            median_exact_mfe_usd=("exact_mfe_usd", "median"),
            median_exact_mae_usd=("exact_mae_usd", "median"),
            worst_exact_mae_usd=("exact_mae_usd", "min"),
            exact_rows=("row_id", "size"),
        )
    )
    result = summary.merge(extra, on=["split", "latency_ms", "ttl_s"], validate="one_to_one")
    result.to_csv(OUT / "frozen_ml_latency_summary_exact.csv", index=False)
    print(
        result[
            [
                "split",
                "latency_ms",
                "ttl_s",
                "trades",
                "net_sum_usd",
                "mean_exact_mae_usd",
                "worst_exact_mae_usd",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
