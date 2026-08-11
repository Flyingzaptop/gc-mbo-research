from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/metrics.json"
OUTPUT = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote_threshold_selection_audit.json"


def validation_pnl(fold: dict, votes: str, section: str | None = None) -> float:
    level = fold["vote_levels"][votes]
    if section is not None:
        return float(level[section]["pnl_usd"])
    return float(level["calibration_proxy"]["pnl_usd"]) + float(
        level["confirmation_proxy"]["pnl_usd"]
    )


def test_result(fold: dict, votes: str) -> dict:
    exact = fold["vote_levels"][votes]["test_exact"]
    return {
        "test_month": fold["test_month"],
        "votes": int(votes),
        "trades": int(exact["trades"]),
        "pnl_usd": float(exact["pnl_usd"]),
    }


def summarize(rows: list[dict]) -> dict:
    return {
        "trades": sum(row["trades"] for row in rows),
        "pnl_usd": sum(row["pnl_usd"] for row in rows),
        "positive_test_months": sum(row["pnl_usd"] > 0 for row in rows),
        "folds": rows,
    }


def select_from_validation(folds: list[dict], section: str | None) -> dict:
    rows = []
    for fold in folds:
        # Lower vote level wins an exact tie. This is deterministic and avoids
        # silently favoring stricter filters when validation cannot distinguish them.
        chosen = max(
            fold["vote_levels"],
            key=lambda votes: (validation_pnl(fold, votes, section), -int(votes)),
        )
        row = test_result(fold, chosen)
        row["selection_pnl_usd"] = validation_pnl(fold, chosen, section)
        rows.append(row)
    return summarize(rows)


def main() -> None:
    source = json.loads(INPUT.read_text(encoding="utf-8"))
    folds = source["folds"]
    vote_levels = sorted(folds[0]["vote_levels"], key=int)

    fixed = {
        votes: summarize([test_result(fold, votes) for fold in folds])
        for votes in vote_levels
    }
    full_validation = select_from_validation(folds, None)
    calibration_only = select_from_validation(folds, "calibration_proxy")
    confirmation_only = select_from_validation(folds, "confirmation_proxy")

    abstained_rows = []
    for row in full_validation["folds"]:
        abstained_rows.append(
            row
            if row["selection_pnl_usd"] > 0
            else {
                "test_month": row["test_month"],
                "votes": row["votes"],
                "trades": 0,
                "pnl_usd": 0.0,
                "selection_pnl_usd": row["selection_pnl_usd"],
                "abstained": True,
            }
        )

    leave_one_out = []
    for held_index, held in enumerate(folds):
        chosen = max(
            vote_levels,
            key=lambda votes: (
                sum(
                    float(fold["vote_levels"][votes]["test_exact"]["pnl_usd"])
                    for index, fold in enumerate(folds)
                    if index != held_index
                ),
                -int(votes),
            ),
        )
        row = test_result(held, chosen)
        row["other_fold_pnl_usd"] = sum(
            float(fold["vote_levels"][chosen]["test_exact"]["pnl_usd"])
            for index, fold in enumerate(folds)
            if index != held_index
        )
        leave_one_out.append(row)

    report = {
        "warning": (
            "Diagnostic only. Six vote thresholds were inspected; no untouched month "
            "remains for an unbiased final estimate."
        ),
        "fixed_vote_levels": fixed,
        "selected_by_full_validation_pnl": full_validation,
        "selected_by_calibration_only_pnl": calibration_only,
        "selected_by_confirmation_only_pnl": confirmation_only,
        "full_validation_positive_only_abstention": summarize(abstained_rows),
        "leave_one_test_month_out_stability": summarize(leave_one_out),
        "interpretation": {
            "vote8_is_leave_one_month_out_winner_for_every_fold": all(
                row["votes"] == 8 for row in leave_one_out
            ),
            "validation_can_detect_bad_regimes": False,
            "reason": (
                "The positive-only validation rule trades only April and loses there; "
                "validation PnL is not a reliable regime gate in this sample."
            ),
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
