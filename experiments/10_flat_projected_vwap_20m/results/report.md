# Flat projected VWAP with large 20m price deviation

Primary definition: for 10 consecutive one-second rows, |Mid−rolling VWAP 20m| >= 20 ticks while every flat-Mid projected 20m VWAP endpoint at +60/+120/+180/+240/+300s remains within 1 tick of the current rolling VWAP.

This is a causal geometry screen. No trading simulation is performed.

| Split | Segments | Per active day | Median duration | Median max price gap |
|---|---:|---:|---:|---:|
| train | 1,322 | 6.6 | 15s | 28.7t |
| validation | 188 | 8.2 | 14s | 29.0t |
| test | 216 | 9.4 | 16s | 28.1t |

## Sensitivity: segments lasting at least 10 seconds

| Max projection-fan gap | Minimum price gap | Train | Validation | Test |
|---:|---:|---:|---:|---:|
| 0.25t | 10t | 66 | 7 | 16 |
| 0.25t | 20t | 10 | 1 | 5 |
| 0.25t | 30t | 6 | 0 | 1 |
| 0.25t | 50t | 0 | 0 | 0 |
| 0.5t | 10t | 765 | 95 | 154 |
| 0.5t | 20t | 149 | 24 | 41 |
| 0.5t | 30t | 39 | 4 | 6 |
| 0.5t | 50t | 2 | 1 | 0 |
| 1t | 10t | 4,597 | 603 | 806 |
| 1t | 20t | 1,322 | 188 | 216 |
| 1t | 30t | 380 | 52 | 48 |
| 1t | 50t | 47 | 2 | 4 |
| 2t | 10t | 15,143 | 2,090 | 2,270 |
| 2t | 20t | 5,563 | 797 | 734 |
| 2t | 30t | 2,006 | 282 | 232 |
| 2t | 50t | 344 | 46 | 39 |

## Interpretation

- Yes, these states exist and are not rare. The strict 1-tick/20-tick/10-second definition produces multiple examples per active day.
- The stricter 0.5-tick fan still produces persistent examples, so the result is not caused only by a loose definition of 'flat'.
- Here the window mechanics predict that the rolling reference itself will remain nearly stationary even though price is materially displaced. This is the cleanest universe for studying pure price return-to-reference without help from a moving VWAP.
- The screen does not itself say that price will revert; that requires a separate outcome study or the U/S/D classifier.
