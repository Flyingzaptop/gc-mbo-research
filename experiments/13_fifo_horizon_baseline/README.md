# 13 — MBO/FIFO multi-horizon baseline

Fourteen horizons from 50 ms to 30 minutes were tested with a fixed LightGBM baseline on causal MBO/L3 features. Taker execution used future executable BBO; passive execution reconstructed queue and actual fill time.

**Result.** All taker horizons lost in both June and July. All sequential maker horizons lost in June; isolated July cells did not generalize. The selected 30-minute branches were negative before or after fees and failed positive-day/confidence gates.

See [resultativity](results/resultativity.md), [all horizons](results/horizon_summary.csv), [FIFO summary](results/fifo_fill_summary.csv) and [stress matrix](results/stress_matrix.csv).

**Code.** [`fifo_horizon.rs`](../../rust/gc-mbo/src/bin/fifo_horizon.rs), [`analyze_fifo_horizon.py`](../../scripts/analyze_fifo_horizon.py), [`fifo_horizon.py`](../../src/gc_mbo/fifo_horizon.py).

