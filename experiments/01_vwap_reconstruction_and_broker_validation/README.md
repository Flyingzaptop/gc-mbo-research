# 01 — VWAP reconstruction and broker validation

**Hypothesis.** Reconstructed exchange BBO/Mid and trade-volume VWAP should form a trustworthy price reference before any model is trained.

**Method.** Rolling 1/5-minute VWAP, Bid, Ask and Mid were plotted first at one-second cadence and then tick-by-tick. Historical cTrader M1/BBO helpers were used to compare time/price behavior without assuming that CME futures and XAUUSD CFD are the same execution venue.

**Outcome.** Apparent flat plateaus were caused by one-second sampling/step plotting. Tick-level charts removed the visual artifact. Broker comparison remained a sanity check only: basis, spread and venue execution must be modeled separately.

**Code.** [`plot_vwap_fragments.py`](../../scripts/plot_vwap_fragments.py), [`plot_event_vwap_fragments.py`](../../scripts/plot_event_vwap_fragments.py), [`compare_ctrader_m1.py`](../../scripts/compare_ctrader_m1.py), [`download_ctrader_bbo.py`](../../scripts/download_ctrader_bbo.py), [`audit_unknown_side_vwap.py`](../../scripts/audit_unknown_side_vwap.py).

Broker data and credentials are excluded.

