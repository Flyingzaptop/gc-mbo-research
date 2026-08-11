from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/models/minute_boundary_xgb_all_trade_v2_diagnostic"
WALK_FORWARD = ROOT / "artifacts/models/minute_boundary_xgb_all_trade_v2_walk_forward"
OUTPUT = ROOT / "artifacts/reports/all_trade_xgb_diagnostic.json"


def main() -> None:
    exact = json.loads((MODEL / "exact_bbo/ctrader_metrics.json").read_text())
    latency = json.loads(
        (MODEL / "exact_bbo_latency_5000ms/ctrader_metrics.json").read_text()
    )
    walk_forward = json.loads((WALK_FORWARD / "metrics.json").read_text())
    exact_splits = exact["splits"]
    latency_splits = latency["splits"]
    tests = [fold["test"] for fold in walk_forward["folds"]]
    report = {
        "status": "rejected_as_release_candidate_regime_dependent",
        "current_exact_bbo": {
            "trades": sum(split["trades"] for split in exact_splits.values()),
            "net_pnl_usd": sum(
                split["net_pnl_usd"] for split in exact_splits.values()
            ),
            "positive_splits": sum(
                split["net_pnl_usd"] > 0 for split in exact_splits.values()
            ),
            "splits": len(exact_splits),
            "missing_quotes": exact["missing_quotes"],
        },
        "current_exact_bbo_latency_5000ms": {
            "trades": sum(split["trades"] for split in latency_splits.values()),
            "net_pnl_usd": sum(
                split["net_pnl_usd"] for split in latency_splits.values()
            ),
            "positive_splits": sum(
                split["net_pnl_usd"] > 0 for split in latency_splits.values()
            ),
            "splits": len(latency_splits),
            "missing_quotes": latency["missing_quotes"],
        },
        "early_expanding_walk_forward_m1_proxy": {
            "trades": sum(test["trades"] for test in tests),
            "net_pnl_usd": sum(test["pnl_usd"] for test in tests),
            "positive_test_months": sum(test["pnl_usd"] > 0 for test in tests),
            "test_months": len(tests),
            "monthly_net_pnl_usd": [test["pnl_usd"] for test in tests],
        },
        "decision": (
            "Rejected: current June/July exact profitability and latency resilience "
            "do not transfer to any of three earlier expanding walk-forward test "
            "months, even before exact-BBO repricing."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
