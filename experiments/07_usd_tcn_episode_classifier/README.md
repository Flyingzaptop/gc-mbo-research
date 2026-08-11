# 07 — U/S/D episode classifier PoC

**Ontology.** After a price/5-minute-VWAP crossing, each episode was split into expansion (`U`), stagnation (`S`) and contraction (`D`). A causal TCN predicted `[p(U), p(S), p(D)]`; the first non-`U` argmax was the proposed entry transition.

**Inputs.** Pre-cross context, current episode state, gap/velocity/acceleration/retracement, BBO/spread, order flow, imbalance, microprice, volatility, rolling VWAP and mechanical projection fans.

**Outcome.** The visualization/segmentation PoC worked technically, but `U` ended at an offline global peak and the original `S→D` rule often started contraction too early. Repeated 5-minute crossings also produced many episodes shorter than the intended trade scale. The classifier was not promoted to trading.

**Code.** [`usd_poc.py`](../../src/gc_mbo/usd_poc.py), [`usd_tcn.py`](../../src/gc_mbo/usd_tcn.py), [`run_usd_poc.py`](../../scripts/run_usd_poc.py), [`plot_usd_episode_labels.py`](../../scripts/plot_usd_episode_labels.py), [`usd_poc_v1.json`](../../configs/usd_poc_v1.json).

