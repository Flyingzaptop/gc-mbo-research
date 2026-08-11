# Reproduction order

Requires the existing normalized GC MBO event files, `l3_uniform_YYYYMM` feature/alignment files, Python environment and release Rust binaries.

1. Run corrected `fifo_horizon` for every month October 2025–July 2026.
2. Run `scripts/prepare_frozen_exit_experiment.py`.
3. For each January–July event file, run `exit_outcomes` with the corresponding `filled_candidates_YYYYMM.csv`.
4. Run `scripts/assemble_frozen_exit_results.py`.
5. For every month, run `portfolio_mtm` with `mtm_ledger_YYYYMM.csv`.
6. Run `scripts/finalize_frozen_exit_results.py` to freeze `fixed_60s` from January–May.
7. Replay `selected_mtm_ledger_202606/202607.csv` with `portfolio_mtm --curve`, combine the two curve CSVs, then run the finalizer once more to render the MTM plot/report.

No step tunes entry features, LightGBM hyperparameters, score tails, TTL or commission against June/July. Policy definitions and the inner selection objective are encoded in source.
