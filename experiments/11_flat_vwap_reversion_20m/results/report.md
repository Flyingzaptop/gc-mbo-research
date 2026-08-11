# Flat 20m VWAP reversion diagnostic

Causal signal: the full +60/+120/+180/+240/+300s flat-Mid projection fan stays within 1 tick of rolling VWAP 20m, |Mid - rolling| is at least 20 ticks, and the axis ordering is session VWAP -> rolling VWAP -> Mid (or reversed) for 10 consecutive seconds. Entry occurs only on the 10th row.

Direction is toward the VWAPs. Long enters at Ask and exits at Bid; short enters at Bid and exits at Ask. The cadence BBO supplies the variable spread. Fixed commission is $0.25 per side for 0.01 lot (1 oz). No broker orders are placed.

Primary results below enforce at most one open position per exit variant. A missing crossing is forced out only at the end of the contiguous valid data block and is reported through crossing coverage.

## Zero-delay cadence execution

| Split | Exit | Trades/day | Cross <=120s | Cross <=300s | Median hold | P90 hold | Total PnL | PnL/day | Mean/trade | Win rate | PF | Median MAE | P05 MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | rolling | 1.9 | 14.2% | 40.3% | 455s | 1204s | $-428.40 | $-2.14 | $-1.15 | 58.1% | 0.45 | $-3.40 | $-17.79 |
| train | projected_300s | 1.9 | 13.4% | 41.7% | 380s | 916s | $-397.60 | $-1.99 | $-1.07 | 54.0% | 0.44 | $-3.20 | $-14.97 |
| validation | rolling | 2.0 | 10.9% | 28.3% | 626s | 1397s | $-50.00 | $-2.17 | $-1.09 | 54.3% | 0.47 | $-3.85 | $-13.00 |
| validation | projected_300s | 2.0 | 10.9% | 34.8% | 471s | 1227s | $-54.10 | $-2.35 | $-1.18 | 45.7% | 0.42 | $-3.70 | $-12.78 |
| test | rolling | 2.2 | 11.8% | 27.5% | 548s | 1185s | $-36.10 | $-1.57 | $-0.71 | 49.0% | 0.50 | $-3.40 | $-11.60 |
| test | projected_300s | 2.2 | 8.0% | 26.0% | 392s | 837s | $-18.40 | $-0.80 | $-0.37 | 50.0% | 0.65 | $-3.15 | $-11.16 |

## +1 second entry stress

| Split | Exit | Trades | Total PnL | Mean/trade | Win rate | PF |
|---|---|---:|---:|---:|---:|---:|
| train | rolling | 372 | $-431.90 | $-1.16 | 57.8% | 0.44 |
| train | projected_300s | 372 | $-401.10 | $-1.08 | 54.0% | 0.44 |
| validation | rolling | 46 | $-48.70 | $-1.06 | 52.2% | 0.49 |
| validation | projected_300s | 46 | $-52.80 | $-1.15 | 45.7% | 0.44 |
| test | rolling | 51 | $-33.50 | $-0.66 | 51.0% | 0.53 |
| test | projected_300s | 50 | $-15.80 | $-0.32 | 50.0% | 0.69 |

## Why the apparent potential is not captured

| Split | Exit | Static-target estimate | Actual rolling outward shift at 300s | P90 rolling shift | Target outward drift by exit |
|---|---|---:|---:|---:|---:|
| train | rolling | $+1.56 | +1.6t | +13.1t | +8.9t |
| train | projected_300s | $+1.56 | +1.6t | +13.1t | +13.8t |
| validation | rolling | $+1.86 | +2.2t | +14.5t | +11.9t |
| validation | projected_300s | $+1.86 | +2.2t | +14.5t | +15.9t |
| test | rolling | $+1.47 | +1.7t | +7.4t | +6.5t |
| test | projected_300s | $+1.44 | +1.7t | +7.5t | +12.7t |

The static-target estimate is what the entry appears to offer if the reference truly stays fixed, after the observed entry spread and $0.50 roundtrip commission. Positive outward shift means the factual rolling VWAP chased the displaced price instead of remaining horizontal.

## Paired exit comparison on identical independent signals

| Split | Delay | Pairs | Mechanical faster | Same time | Median duration delta | Median PnL delta | Mechanical PnL better |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 0s | 528 | 67.4% | 16.7% | -20s | $-0.20 | 27.8% |
| train | 1s | 528 | 67.4% | 16.7% | -20s | $-0.20 | 27.8% |
| validation | 0s | 63 | 76.2% | 17.5% | -51s | $-0.10 | 27.0% |
| validation | 1s | 63 | 76.2% | 17.5% | -51s | $-0.10 | 27.0% |
| test | 0s | 76 | 73.7% | 11.8% | -45s | $-0.20 | 34.2% |
| test | 1s | 76 | 73.7% | 11.8% | -45s | $-0.20 | 34.2% |

## Conclusion

The displacement does usually meet either moving reference eventually, but it is not a short-horizon mean-reversion trigger. On test, only 11.8% of rolling crossings and 8.0% of mechanical crossings occur within 120 seconds. Median holds are 548s and 392s respectively.

Both automatic exits lose money on train, validation, and test. The initial static target looks positive, but the factual rolling VWAP and the recursively recomputed mechanical line move outward after entry; many crossings are caused partly by target chase rather than price returning to the original reference. A minority of trend-continuation cases produces adverse excursions much larger than the apparent target and dominates the positive median trades.

The mechanical exit is the better risk-control choice: it is usually faster and trims the loss tail. The rolling exit captures slightly more PnL on a typical identical signal, but holds substantially longer. Neither is a profitable entry rule without a separate causal contraction/timing filter.
