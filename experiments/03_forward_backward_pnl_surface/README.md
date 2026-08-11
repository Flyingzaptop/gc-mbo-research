# 03 — Forward/backward PnL surfaces

For each time, side and horizon, the teacher stored executable forward PnL while the causal input stored the analogous backward/history surface:

```text
F_long(t,h)  = Bid(t+h) - Ask(t)   - costs
F_short(t,h) = Bid(t)   - Ask(t+h) - costs
B_long(t,h)  = Bid(t)   - Ask(t-h) - costs
B_short(t,h) = Bid(t-h) - Ask(t)   - costs
```

**Goal.** Predict the full future curve rather than impose one holding horizon. Sustainable summaries considered positive area, profitable-horizon share, quantiles, plateau stability and error penalties instead of a hindsight maximum.

**Outcome.** The representation was richer than scalar labels but still mixed forecasting with policy selection. Transformer curve prediction did not establish an executable net edge and was not promoted.

**Code.** [`pnl_surface.py`](../../src/gc_mbo/pnl_surface.py), [`train_pnl_surface_transformer.py`](../../scripts/train_pnl_surface_transformer.py), [`evaluate_pnl_surface_baselines.py`](../../scripts/evaluate_pnl_surface_baselines.py).

