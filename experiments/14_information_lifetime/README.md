# 14 — Clean information-lifetime measurement

The decay curve reused one frozen 1-second score and one independent event set across all 14 horizons. Horizon-specific models were separated from lifetime measurement. Maker evaluation independently varied signal horizon, order TTL and post-fill hold (`14³ = 2,744` cells per split). Absorption/trap sampling was event-driven.

**Result.** July showed a weak local IC peak near 500 ms, but June did not confirm it and executable taker EV was negative at every horizon. Trap was negative. One selected maker cell was unstable and exposed to multiple testing. No reliable tradable lifetime was found.

See the [full report](results/information_lifetime.md), [fixed-score curve](results/horizon_summary.csv), [maker timing matrix](results/maker_timing_matrix.csv) and plots in [`results/`](results/).

**Code.** [`analyze_information_lifetime.py`](../../scripts/analyze_information_lifetime.py), [`plot_information_lifetime.py`](../../scripts/plot_information_lifetime.py), [`trap_candidates.rs`](../../rust/gc-mbo/src/bin/trap_candidates.rs).

