# MBO/FIFO multi-horizon experiment — resultativity

## Verdict

**FAIL as a deployable profitable strategy.** Taker validation selected **1800s** and lost **$2,770.00** in July. Sequential FIFO-maker validation selected **1800s** and lost **$1,725.00 net** in July over 329 scored fills; positive-day rate **45.5%**, daily-mean bootstrap 95% CI **[$-1041.37, $939.80]**. Gate: >$200/month, positive validation, positive-day rate >=60%, positive lower CI.

All 14 taker horizons lost money in both June and July. All 14 sequential maker horizons lost money in June; isolated July profits at 60s and 300s therefore did not generalize. At the least-bad 30m horizon both branches were already negative before fees (June/July maker gross -$660/-$80; July taker gross -$600).

This is research only: no real/demo orders were sent.

## What was tested

- Instrument: one outright GC contract, multiplier 100, tick value $10.
- Event time; fixed samples every 15s; train Oct–May, validation June, test July.
- Horizons: 50/100/250/500ms, 1/2/5/10/30s, 1/2/5/10/30m.
- Fixed LightGBM baseline on 85 causal MBO/L3 features; no hyperparameter search.
- Taker: entry BBO at exchange arrival, exit executable BBO at arrival+H.
- Maker: virtual one-lot order joins the back of reconstructed FIFO only after latency; fill requires a later-order fill witness or trade after all prior priority disappears. Post-fill markout starts at actual fill timestamp.
- Base latency 50ms; real variable spread; costs and slippage are applied separately.

## Selected taker result

| Split | IC | Trades | Gross | Net @$5 | Avg net | Win | Positive days | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| June | -0.013 | 391 | $-9,620.00 | $-11,575.00 | $-29.60 | 49.1% | 27.3% | $-23,940.00 |
| July | -0.011 | 434 | $-600.00 | $-2,770.00 | $-6.38 | 50.7% | 50.0% | $-15,100.00 |

## Sequential maker policy selected on June

| Split | Attempts | Scored fills | Race | Net @$5 | Avg net | Positive days | Daily mean 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| June | 406 | 311 | 0 | $-2,215.00 | $-7.12 | 40.9% | [$-1776.42, $1659.15] |
| July | 445 | 329 | 0 | $-1,725.00 | $-5.24 | 45.5% | [$-1041.37, $939.80] |

Policy: one active order/position; side is model sign; passive order at reconstructed best price; cancel after H; fills through cancel acknowledgement count; after fill, exit executable at fill+H. Unscored roll/end-of-file fills are reported separately.

## Integrity and caveats

- Book integrity: **PASS** — zero BBO mismatches and zero missing cancel/modify across all months.
- One-contract order is atomic, so partial fill cannot occur. Cancel-race is explicitly separated.
- Sequence numbers are diagnostic only after filtering the channel to one instrument; gaps/regressions cannot prove packet loss here.
- June/July were already viewed in earlier experiments: July is a development test, not a pristine holdout. A future CME shadow period is mandatory.
- CME exposes the matching algorithm through Security Definition tag 1142, but the local normalized extract lacks point-in-time definitions. Verify standard GC outright FIFO from tag 1142 live before deployment ([CME notice](https://www.cmegroup.com/notices/electronic-trading/2023/10/20231002.html)).
- Queue model has no hidden-liquidity +25/+50% replay and latency scenarios are synthetic, not measured p50/p90/p99. These remain release blockers.
- Costs are a grid, not a broker quote. See `stress_matrix.csv`; one extra GC tick costs $10/contract.

## Files

- `horizon_summary.csv`: predictive power and executable taker PnL for every horizon.
- `fifo_fill_summary.csv`: fill hazard, cancel race, and post-fill adverse selection.
- `stress_matrix.csv`: latency, cost, slippage, and 15/30s signal-lag stress.
- `maker_policy_diagnostic.csv`: selected-side FIFO diagnostic.
- `metrics.json`: machine-readable verdict.

## Next decision

Only proceed if the July result survives cost/latency stress and a new untouched shadow month. Otherwise the experiment answers the main question negatively: MBO may predict local price/fill mechanics, but not enough executable net PnL to fund the feed.
