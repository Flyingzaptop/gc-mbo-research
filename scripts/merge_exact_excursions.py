from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "reports" / "fifo_trap_v2"


def main() -> None:
    blotter = pd.read_csv(OUT / "frozen_ml_blotter.csv")
    blotter.insert(0, "row_id", range(len(blotter)))

    replay = pd.concat(
        [
            pd.read_csv(OUT / "excursion_202606.csv"),
            pd.read_csv(OUT / "excursion_202607.csv"),
        ],
        ignore_index=True,
    )
    replay = replay[replay["observations"] > 0].copy()
    if replay["row_id"].duplicated().any():
        raise RuntimeError("duplicate replay rows")
    if len(replay) != len(blotter):
        raise RuntimeError(f"coverage mismatch: {len(replay)} != {len(blotter)}")

    exact = blotter.merge(replay, on="row_id", how="left", validate="one_to_one")
    if exact[["exact_mfe_usd", "exact_mae_usd", "observations"]].isna().any().any():
        raise RuntimeError("missing exact excursion values")
    exact.to_csv(OUT / "frozen_ml_blotter_exact.csv", index=False)

    summary = pd.read_csv(OUT / "frozen_ml_summary.csv")
    excursion_summary = (
        exact.groupby(["split", "ttl_s"], as_index=False)
        .agg(
            mean_exact_mfe_usd=("exact_mfe_usd", "mean"),
            mean_exact_mae_usd=("exact_mae_usd", "mean"),
            median_exact_mfe_usd=("exact_mfe_usd", "median"),
            median_exact_mae_usd=("exact_mae_usd", "median"),
            exact_excursion_rows=("row_id", "size"),
            exact_completed_rows=("completed", "sum"),
        )
    )
    result = summary.merge(excursion_summary, on=["split", "ttl_s"], validate="one_to_one")
    result.to_csv(OUT / "frozen_ml_summary_exact.csv", index=False)

    print(
        result[
            [
                "split",
                "ttl_s",
                "trades",
                "mean_exact_mfe_usd",
                "mean_exact_mae_usd",
                "exact_completed_rows",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
