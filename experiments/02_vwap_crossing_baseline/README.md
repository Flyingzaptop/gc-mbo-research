# 02 — VWAP-crossing entry baseline

**Hypothesis.** A price/5-minute-VWAP crossing arms an episode; direction is toward the VWAP, a model chooses the entry, and the next raw crossing closes the position.

**Method.** Causal gap, slope, retracement, order flow, imbalance, microprice, volatility, spread and VWAP features fed simple trees and sequence models. Execution was corrected to buy Ask/sell Bid and use the opposite BBO side on exit.

**Outcome.** Models tended to enter immediately instead of waiting for a favorable point. Re-crossings produced short/noisy episodes, while spread and fees erased much of the mid-price opportunity. The branch did not yield a stable policy.

**Code.** [`vwap_entry.py`](../../src/gc_mbo/vwap_entry.py), [`train_vwap_entry.py`](../../scripts/train_vwap_entry.py), [`backtest.py`](../../src/gc_mbo/backtest.py), [`plot_model_trades.py`](../../scripts/plot_model_trades.py).

