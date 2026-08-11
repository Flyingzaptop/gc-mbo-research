# Experiment chronology

This document records the research path, including failed ideas. The ordering is conceptual and roughly chronological; several branches were revisited later.

## 00–04: reconstruction, VWAP and visual hypothesis generation

The project began with event-level MBO replay, reconstructed BBO, order flow, imbalance, microprice, volatility, spread and rolling VWAP. A one-second cadence was used as a causal packet/book-state index, while raw events remained available. Tick-level plots showed that visible plateaus were a plotting/cadence artifact rather than true market inactivity.

The first policy armed after a price/5-minute-VWAP crossing, inferred direction from the side of the gap, let a model choose entry and exited at the next crossing. It exposed two problems: the model entered too early, and repeated crossings created short/noisy episodes. Bid/Ask execution and variable spread materially worsened the apparent mid-price behavior.

Forward/backward PnL surfaces then represented every horizon and direction. Backward curves were causal inputs; forward executable curves were teacher targets. This removed an arbitrary single holding horizon but did not solve policy selection or adverse selection. A transformer could imitate parts of a target curve without proving that its predicted maximum was executable.

Price–VWAP–function trios and multiscale line plots were used to search visually for deterministic geometry. They were useful for proposing mechanical VWAP and episode features, but no robust rule emerged without future-defined boundaries.

## 05–08: episode-state and ML timing branches

Episode completion was reframed with competing risks, survival/hazard estimates and direct remaining-PnL targets. A later U/S/D ontology labeled expansion, stagnation and contraction after a crossing, with a causal TCN predicting current stage probabilities. The prototype was structurally useful, but `U` depended on the completed episode’s global peak and the 5-minute reference generated many very short/re-crossing episodes. That made the labels unstable and the inferred transition unsuitable as an entry rule.

Minute-boundary XGBoost models, ContextLSTM seeds, GRU/TCN diversity checks, waiting floors and consensus gates produced some attractive historical subsets. Exact broker-side repricing and latency/persistence checks showed that the strongest subsets were concentrated and fragile. They remain rejected historical diagnostics, not a validated policy.

## 09–11: mechanical VWAP geometry

A flat-current-mid projection predicts how a rolling VWAP changes as old volume expires and hypothetical new volume enters. At 15 minutes and +225 seconds it reduced future-VWAP MAE by roughly 50–54% and achieved about 90% direction accuracy when the true shift exceeded a tick. This validates the mechanical line as a VWAP forecast—not as price alpha.

Strict 20-minute states with a large price displacement and nearly stationary projection fan occurred several times per day. Trading toward the rolling or projected VWAP nevertheless lost in train, June and July. The reference often chased price outward; rare trend continuations dominated frequent small returns. Mechanical crossing was faster but still unprofitable.

## 12: deterministic MBO/L3 discovery

The search covered microprice, OFI, trade imbalance, cancels, refills, absorption, liquidity vacuums, Donchian/EMA/compression patterns, full-L3 lifecycle features, session ORB/false-break/impulse families and shallow trees. Discovery/confirmation splits, walk-forward months and exact as-of BBO repricing removed several optimistic effects.

No robust short-horizon rule survived. A COMEX opening-drive continuation area looked economically plausible but had few trades, extensive selection exposure, no acceptable stop and incomplete pristine validation. It was retained only as a hypothesis.

## 13–14: information lifetime

Fourteen horizons from 50 ms to 30 minutes were evaluated. A clean decay test reused one fixed score and event set across all horizons; horizon-specific models were reported separately. Maker timing was split into signal horizon, order TTL and post-fill hold rather than conflating all three.

The fixed score showed a weak July IC peak near 500 ms, not replicated cleanly in June, and executable taker EV was negative everywhere. Event-driven absorption/trap samples were also negative. A single profitable maker cell selected from 2,744 combinations was unstable and failed the release gate.

## 15–17: conservative FIFO and exits

The FIFO simulator was corrected so the event that merely removes queue ahead cannot simultaneously fill the virtual order. Trap-v2 then required the attacked level, order-ID refill accounting, survival variants and explicit break/reclaim states. Most events lost the attacked BBO level before the order arrived; trap remained near zero/negative.

A 30-minute frozen ML cell appeared profitable at some latency/month combinations, but profit depended on a few days and continuous-event adverse excursions were extreme. Latency stress produced sign flips.

To test whether exits could rescue the entry, the score and thresholds were frozen and eight exit policies capped at 300 seconds were evaluated. Nested walk-forward selected `fixed_60s` only because every robust score was negative; the missing conceptual benchmark was `no_trade`. Every July exit at 50 ms lost. The entry—not the exit—was the problem.

## 18–19: fill-conditional and direct attempt EV

The target was aligned to actual passive execution. One model estimated `P(fill before cancel)` and another estimated executable `E[PnL | FIFO fill]` at multiple post-fill horizons. Fill probability was learnable (AUC around 0.73–0.76), but conditional PnL was not; all conservative lower confidence bounds were negative, so `no_trade` won.

The final v4 tested both a two-part L2 construction and direct attempt EV where non-fill rows have target zero. Replay alignment, force-close handling, PnL arithmetic and non-overlap audits passed. Conditional OOF R² remained negative, rank correlations were tiny and even top-decile realized conditional EV stayed below zero. Positive June/July development cells at 500 ms contradicted OOF and other latencies/months, so they were rejected.

## Final conclusion

The infrastructure can reconstruct the book, reason about queue/fill mechanics and run honest executable walk-forward diagnostics. The strongest reproducible finding is negative: MBO contains learnable information about fill and local book state, but the tested feature/target/policy families did not convert it into a stable net directional edge after passive selection, spread, fees and latency.

The next scientifically valid step is not another June/July parameter sweep. It is a frozen new hypothesis evaluated on new untouched GC data (and separate MGC data if that is the intended instrument), with `no_trade` present from the start.

