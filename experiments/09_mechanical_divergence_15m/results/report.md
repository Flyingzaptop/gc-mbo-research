# 15m rolling vs projected VWAP divergence

No trading simulation is performed. The experiment studies line geometry only.

Projected VWAP is the causal estimate of the rolling 15m VWAP at t+225s under flat incoming Mid and the recent-60s mean volume rate.

A mechanical-divergence episode is a signed projected-minus-rolling lobe, confirmed after |gap| >= 1 GC tick for 5 consecutive seconds. Expansion ends at the completed lobe's last global maximum; contraction ends at the next zero crossing. Peak and end are offline diagnostics.

## Census

| Split | Mechanical episodes | Per day | Median duration | Median peak divergence | 15m price crossings/day |
|---|---:|---:|---:|---:|---:|
| train | 46,579 | 232.9 | 85s | 6.2 ticks | 623.7 |
| validation | 5,700 | 247.8 | 99s | 6.3 ticks | 681.0 |
| test | 5,746 | 249.8 | 103s | 5.5 ticks | 636.0 |

## Projection validation

| Split | Rows | No-change MAE | Projected MAE | Improvement | Correlation | Sign accuracy* |
|---|---:|---:|---:|---:|---:|---:|
| train | 13,579,314 | 14.52t | 6.70t | +53.9% | 0.845 | 90.2% |
| validation | 1,757,065 | 12.86t | 5.99t | +53.4% | 0.831 | 90.0% |
| test | 1,757,009 | 10.31t | 5.10t | +50.6% | 0.741 | 90.3% |

*Sign accuracy is evaluated only when the factual 225s VWAP shift is at least one tick.

## Session VWAP geometry at maximum Mid-to-rolling excursion

| Split | Within 5 ticks | Within 10 ticks | Within 20 ticks | Session crossed inside event |
|---|---:|---:|---:|---:|
| train | 2.3% | 4.8% | 9.8% | 9.0% |
| validation | 2.9% | 5.9% | 11.6% | 9.9% |
| test | 2.7% | 5.4% | 10.8% | 8.7% |

The proximity table above is measured at the completed event's maximum Mid-to-rolling excursion and is therefore descriptive, not a live gate.

## Causal session geometry at mechanical-event confirmation

| Split | Topology | Episodes | Share | Median Mid return in mechanical direction after 225s | Positive |
|---|---|---:|---:|---:|---:|
| train | between_price_and_rolling | 2,138 | 4.6% | +0.0t | 49.7% |
| train | beyond_price | 22,897 | 49.2% | -0.5t | 48.7% |
| train | beyond_rolling | 21,544 | 46.3% | -1.0t | 48.3% |
| validation | between_price_and_rolling | 250 | 4.4% | -0.5t | 48.8% |
| validation | beyond_price | 2,821 | 49.5% | -1.0t | 48.6% |
| validation | beyond_rolling | 2,629 | 46.1% | -0.5t | 48.7% |
| test | between_price_and_rolling | 234 | 4.1% | -2.0t | 45.7% |
| test | beyond_price | 2,877 | 50.1% | -0.5t | 49.2% |
| test | beyond_rolling | 2,635 | 45.9% | -1.0t | 47.2% |

## Conclusions

- Mechanical-divergence lobes are materially cleaner than raw Mid/15m-VWAP crossings: roughly 233–250 versus 624–681 events per active day, with 85–103s median duration.
- The projected line is useful for its intended job: it cuts future-15m-VWAP MAE by 50–54%, has 0.74–0.85 correlation with the factual shift, and gets its sign right about 90% of the time when the shift is at least one tick.
- It is not standalone price alpha. From causal event confirmation, the Mid moves in the mechanical direction only about 48–49% of the time and its median 225s return is non-positive across the three splits.
- Only about 5–6% of completed price-excursion maxima lie within 10 ticks of session VWAP. The earlier multiscale plot selector explicitly preferred examples close to session VWAP, so that visual impression was selection bias.
- Session topology measured causally at confirmation does not create a stable directional split. Keep session VWAP as context, not a hard gate.
- Best next use: feed divergence level/speed/acceleration and projected VWAP path into the U/S/D model as a mechanical clock; do not replace the price-state model with this line alone.
