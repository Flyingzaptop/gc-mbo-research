# 18 — Fill probability × conditional executable PnL

Two LightGBM components estimated `P(FIFO fill before cancel)` and `E[net PnL | actual fill]` across 1–300 second horizons. Labels began at actual fill and included executable Bid/Ask plus the full fee. The action set explicitly included `no_trade`.

**Result.** Fill AUC was approximately 0.73–0.76, confirming predictable fill mechanics. Conditional PnL MAE was about $120–153/GC, predicted attempt EV was never positive and weekly-block-bootstrap lower bounds were negative. All nested folds selected `no_trade`.

See the [full report](results/report.md), [model metrics](results/model_metrics.csv), [threshold calibration](results/threshold_calibration.csv) and plots.

**Code.** [`train_fill_conditional_models.py`](../../scripts/train_fill_conditional_models.py), [`calibrate_fill_conditional_policy.py`](../../scripts/calibrate_fill_conditional_policy.py), [`finalize_fill_conditional_poc.py`](../../scripts/finalize_fill_conditional_poc.py).

