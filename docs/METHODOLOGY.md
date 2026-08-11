# Methodology and evaluation rules

## Causality

Features at decision time may use only completed events available at that time. Forward outcomes are teachers/labels only. Audits test timestamp semantics, feature alignment, roll/reset handling and unavailable-horizon behavior.

## Price and execution

Mid-price is useful for features and diagnostics, not for executable PnL. Trading tests use the correct BBO side:

```text
long:  enter Ask, exit Bid
short: enter Bid, exit Ask
```

Later passive-entry tests add one-way latency, queue-ahead, order TTL, cancel acknowledgement, conservative FIFO fill rules and post-fill holding time. The event that merely consumes queue ahead cannot fill the virtual order in the same event.

## Costs and sizing

Two historical cost regimes appear in the archive:

1. Early cTrader-style diagnostics: `0.01 lot`/1 oz, variable BBO and `$0.25` per side.
2. Later CME GC execution research: one GC contract and `$5` round trip, plus observed spread and latency scenarios.

Results across these regimes must not be combined. Leverage changes margin, not dollar loss. No position-sizing conclusion is valid without a credible loss distribution and executable stop/exit.

## Validation

Preferred checks include:

- expanding-month or nested walk-forward predictions;
- one frozen score/event set across horizons when measuring information decay;
- daily or weekly block bootstrap rather than iid trade bootstrap;
- positive-day/month rate and top-day concentration;
- long/short and session breakdowns;
- continuous-event MFE/MAE and mark-to-market drawdown;
- latency, fee, spread and queue stress;
- explicit `no_trade` action.

An isolated profitable cell is not a strategy if neighboring parameters, months or latency scenarios fail. June/July development performance cannot substitute for a new untouched period.

## Release criterion

The project never reached release eligibility. A future candidate would need, at minimum:

- frozen rules/models before seeing a new period;
- positive executable net result after feed and infrastructure costs;
- stable weeks/months rather than a few dominant days;
- confidence bound above zero after multiple-testing considerations;
- drawdown compatible with the intended instrument and capital;
- shadow/live-data parity without submitting orders.

