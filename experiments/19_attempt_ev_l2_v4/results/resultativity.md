# Direct attempt-EV + fill-conditional L2 v4

## Вердикт

**FAIL / NO_TRADE — надёжный conditional-on-fill edge не подтверждён.**

Это development-эксперимент. June и July уже многократно изучались и не являются untouched test. Никаких live/demo-ордеров не размещалось.

## Что исправлено

- Direct target для каждого `(side, horizon)`: `0` без FIFO-fill, executable net PnL после fill.
- Direct-модель обучена L2 (`reg:squarederror`, эквивалент `regression_l2`) на всех 16 action-строках каждого sample без downsampling no-fill.
- Two-part ветка: calibrated `P(fill) × E[PnL|fill]`; conditional regressor теперь L2, не Huber.
- `no_trade` входит в каждый sample: `argmax(0, predicted_attempt_EV)`.
- Ни один недоступный horizon не заменяется более ранним. Fixed order выходит на первом valid BBO после deadline; reset вызывает заранее заданный first-valid-BBO force-close.
- Feature/label alignment проверен на всех 980,161 строках; приложен полный feature-generator source chain.

## Fill model: OOF October→May

|   latency_ms |   rows |   fill_rate |   roc_auc_raw |   pr_auc_raw |   brier_raw |   roc_auc_calibrated |   pr_auc_calibrated |   brier_calibrated |   brier_constant_baseline |   brier_skill_calibrated |   ece_decile |
|-------------:|-------:|------------:|--------------:|-------------:|------------:|---------------------:|--------------------:|-------------------:|--------------------------:|-------------------------:|-------------:|
|           50 | 901138 |    0.020765 |      0.738651 |     0.073199 |    0.019853 |             0.735928 |            0.072989 |           0.019829 |                  0.020417 |                 0.028791 |     0.000893 |
|          100 | 901138 |    0.021903 |      0.741955 |     0.076035 |    0.02089  |             0.738389 |            0.075622 |           0.02087  |                  0.021516 |                 0.030008 |     0.000957 |
|          250 | 901138 |    0.026462 |      0.739148 |     0.088871 |    0.025026 |             0.736253 |            0.088524 |           0.024999 |                  0.025894 |                 0.034574 |     0.001314 |
|          500 | 901138 |    0.035819 |      0.727514 |     0.104209 |    0.033497 |             0.723856 |            0.103747 |           0.033437 |                  0.034782 |                 0.038656 |     0.001624 |

Полные probability-deciles: `fill_oof_reliability_deciles.csv`.

## Conditional L2: OOF только фактические fills

|   latency_ms |   filled_action_rows |   standard_oof_r2 |   mse_skill_vs_train_action_mean |   spearman |   prediction_std_usd |   actual_std_usd |   prediction_mean_usd |   actual_mean_usd |   top_decile_realized_ev_usd |   top_decile_uplift_vs_all_usd |
|-------------:|---------------------:|------------------:|---------------------------------:|-----------:|---------------------:|-----------------:|----------------------:|------------------:|-----------------------------:|-------------------------------:|
|           50 |               149696 |         -0.003083 |                        -0.002502 |   0.016932 |              23.1386 |          327.977 |              -27.3445 |          -28.8092 |                     -25.3968 |                        3.41239 |
|          100 |               157904 |         -0.004138 |                        -0.003213 |   0.011697 |              23.3672 |          324.65  |              -25.7938 |          -29.5218 |                     -27.8434 |                        1.67841 |
|          250 |               190768 |         -0.003546 |                        -0.002881 |   0.021751 |              22.9863 |          325.746 |              -27.1956 |          -29.0211 |                     -24.0156 |                        5.00549 |
|          500 |               258224 |         -0.001729 |                        -0.001101 |   0.027559 |              18.3943 |          316.222 |              -28.6899 |          -29.4542 |                     -27.674  |                        1.78018 |

Главные критерии: OOF R²/skill против causal train-action mean, Spearman, prediction dispersion и top-decile uplift. Полные deciles и разрез `(side,horizon)` приложены.

## Frozen October–May → June/July development

| scheme               |   latency_ms |   fills |   net_sum_usd |   positive_month_rate |   worst_month_usd |   best_month_usd |
|:---------------------|-------------:|--------:|--------------:|----------------------:|------------------:|-----------------:|
| constant_action_mean |           50 |       0 |             0 |                   0   |                 0 |                0 |
| constant_action_mean |          100 |       0 |             0 |                   0   |                 0 |                0 |
| constant_action_mean |          250 |       0 |             0 |                   0   |                 0 |                0 |
| constant_action_mean |          500 |       0 |             0 |                   0   |                 0 |                0 |
| direct_l2            |           50 |     171 |        -21545 |                   0   |            -11825 |            -9720 |
| direct_l2            |          100 |     194 |        -14730 |                   0.5 |            -17100 |             2370 |
| direct_l2            |          250 |     199 |        -15225 |                   0   |            -11030 |            -4195 |
| direct_l2            |          500 |     184 |         13950 |                   0.5 |             -7475 |            21425 |
| no_trade             |           50 |       0 |             0 |                   0   |                 0 |                0 |
| no_trade             |          100 |       0 |             0 |                   0   |                 0 |                0 |
| no_trade             |          250 |       0 |             0 |                   0   |                 0 |                0 |
| no_trade             |          500 |       0 |             0 |                   0   |                 0 |                0 |
| two_part_l2          |           50 |     190 |         -3330 |                   0.5 |             -5595 |             2265 |
| two_part_l2          |          100 |     248 |        -16590 |                   0   |            -12215 |            -4375 |
| two_part_l2          |          250 |     249 |        -16895 |                   0   |            -12435 |            -4460 |
| two_part_l2          |          500 |     201 |         12765 |                   1   |               910 |            11855 |

Лучший raw development-результат: `direct_l2` L500, $13,950.00. Лучший OOF aggregate: `direct_l2` L100, $330.00. Это не разрешение торговать: weekly block-bootstrap lower bound лучшего варианта = $0.00.

## Event-by-event MTM

|   month | group_id                |   trades |   ending_realized_usd |   mtm_max_drawdown_usd |
|--------:|:------------------------|---------:|----------------------:|-----------------------:|
|  202606 | frozen_direct_l2_L100   |      108 |                -17100 |                 -18355 |
|  202606 | frozen_direct_l2_L250   |      118 |                -11030 |                 -18305 |
|  202606 | frozen_direct_l2_L50    |      105 |                -11825 |                 -13380 |
|  202606 | frozen_direct_l2_L500   |      117 |                 21425 |                  -4835 |
|  202606 | frozen_two_part_l2_L100 |      157 |                -12215 |                 -15015 |
|  202606 | frozen_two_part_l2_L250 |      142 |                 -4460 |                 -10000 |
|  202606 | frozen_two_part_l2_L50  |      117 |                 -5595 |                 -11320 |
|  202606 | frozen_two_part_l2_L500 |      119 |                 11855 |                  -6595 |
|  202607 | frozen_direct_l2_L100   |       86 |                  2370 |                  -5225 |
|  202607 | frozen_direct_l2_L250   |       81 |                 -4195 |                  -8245 |
|  202607 | frozen_direct_l2_L50    |       66 |                 -9720 |                 -11050 |
|  202607 | frozen_direct_l2_L500   |       67 |                 -7475 |                  -9550 |
|  202607 | frozen_two_part_l2_L100 |       91 |                 -4375 |                  -6360 |
|  202607 | frozen_two_part_l2_L250 |      107 |                -12435 |                 -13180 |
|  202607 | frozen_two_part_l2_L50  |       73 |                  2265 |                  -2860 |
|  202607 | frozen_two_part_l2_L500 |       82 |                   910 |                  -6850 |

## Проверки

- Alignment/replay/ledger integrity: **PASS**.
- Ledger rows: 9,143; overlaps: 0.
- Maximum PnL arithmetic error: $0.0000000000.
- Reset force-close target rows: 545; EOF force-close target rows: 53.
- Commission: exactly $5 round trip per GC; Long exits at Bid, Short at Ask.

## Честное ограничение

Этот эксперимент отвечает только на вопрос, научились ли две конкретные L2-конструкции ранжировать attempt EV на текущих causal L3 features. Даже положительный June/July результат остаётся development. Финальное решение возможно только после заморозки одной политики и проверки на новых будущих GC MBO.
