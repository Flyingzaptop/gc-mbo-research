# Frozen ML exit experiment: максимум 300 секунд

## Вердикт

**Готовой короткой стратегии не найдено.** Entry-модель и thresholds не менялись; исследовались только заранее зафиксированные exit policies. По walk-forward January–May без просмотра June/July была выбрана одна политика: `fixed_60s`. Её результаты на development months приведены ниже. June/July уже многократно просмотрены и не являются untouched test.

## Зафиксированная постановка

- entry: прежний LightGBM 100 ms score и train-derived 1% tails;
- corrected conservative FIFO, maker TTL 0.5 s;
- one-way latency 50/100/250/500 ms;
- никаких новых entry-фильтров;
- fixed hold: 30/60/120/300 s;
- symmetric executable-price barriers: ±10/±20/±40 GC ticks;
- flow exit: `0.5 × top-queue imbalance + 0.5 × aggressive-trade EWMA imbalance`; выход, если направленный score ≤−0.10 непрерывно 250 ms после minimum hold 1 s;
- barrier/flow market exit исполняется после scenario latency;
- hard timeout ровно 300 s; максимальное наблюдаемое holding time: `300.000000s`;
- $5 round trip, один GC, максимум одна позиция;
- MFE/MAE и portfolio drawdown рассчитаны по continuous MBO events.

## Nested walk-forward

Entry-модель в каждом внутреннем месяце обучалась только на предшествующих месяцах. Exit выбирался по January–May при latency 50 ms с заранее фиксированным stability score: `median monthly net + worst monthly net`. После выбора одна и та же exit policy применена ко всем development months и latency.

| Outer month | Selected on prior months | Trades | Net | MTM DD |
|---|---|---|---|---|
| 202603 | barrier_40t | 175 | −$5,715 | −$9,440 |
| 202604 | fixed_60s | 112 | −$6,000 | −$9,185 |
| 202605 | barrier_40t | 106 | −$1,370 | −$4,255 |

Полный inner ranking:

| Policy | Months | Total | Median month | Worst month | Positive months | Selection score |
|---|---|---|---|---|---|---|
| fixed_60s | 5 | −$4,805 | −$315 | −$6,000 | 40.0% | −$6,315 |
| barrier_40t | 5 | −$7,300 | −$1,370 | −$5,715 | 20.0% | −$7,085 |
| flow_reversal | 5 | −$12,725 | −$1,585 | −$6,315 | 0.0% | −$7,900 |
| fixed_300s | 5 | $8,325 | $1,515 | −$9,845 | 60.0% | −$8,330 |
| fixed_120s | 5 | −$14,545 | −$2,185 | −$6,610 | 20.0% | −$8,795 |
| fixed_30s | 5 | −$13,740 | −$3,060 | −$5,980 | 0.0% | −$9,040 |
| barrier_20t | 5 | −$21,740 | −$3,825 | −$7,335 | 0.0% | −$11,160 |
| barrier_10t | 5 | −$27,080 | −$5,260 | −$7,525 | 0.0% | −$12,785 |

## Замороженная политика на June/July

Сначала полный результат всех заранее объявленных exits при основной latency 50 ms:

| Month | Policy | Trades | Net | True MTM DD | Worst MAE | Mean hold |
|---|---|---|---|---|---|---|
| 202606 | barrier_10t | 173 | −$4,545 | −$5,115 | −$440 | 7.3s |
| 202606 | barrier_20t | 171 | −$4,885 | −$6,195 | −$440 | 32.8s |
| 202606 | barrier_40t | 164 | −$5,450 | −$7,095 | −$600 | 117.8s |
| 202606 | fixed_120s | 158 | −$5,110 | −$10,005 | −$1,490 | 120.0s |
| 202606 | fixed_300s | 143 | $835 | −$9,515 | −$2,410 | 300.0s |
| 202606 | fixed_30s | 165 | −$9,345 | −$9,400 | −$1,280 | 30.0s |
| 202606 | fixed_60s | 164 | −$7,940 | −$9,400 | −$1,440 | 60.0s |
| 202606 | flow_reversal | 172 | −$2,970 | −$4,330 | −$880 | 8.6s |
| 202607 | barrier_10t | 112 | −$3,390 | −$3,895 | −$250 | 11.3s |
| 202607 | barrier_20t | 112 | −$6,780 | −$7,380 | −$280 | 52.5s |
| 202607 | barrier_40t | 110 | −$10,720 | −$12,405 | −$510 | 129.9s |
| 202607 | fixed_120s | 102 | −$4,900 | −$7,455 | −$1,630 | 120.0s |
| 202607 | fixed_300s | 95 | −$755 | −$7,305 | −$2,260 | 300.0s |
| 202607 | fixed_30s | 111 | −$815 | −$3,955 | −$1,030 | 30.0s |
| 202607 | fixed_60s | 107 | −$1,275 | −$5,555 | −$1,380 | 60.0s |
| 202607 | flow_reversal | 112 | −$490 | −$2,300 | −$600 | 7.0s |

Every July policy at 50 ms is negative. `fixed_300s` is the only positive June cell (+$835), but July is −$755; это не стабильная стратегия.

### Одна preselected policy во всех latency

| Month | Latency | Trades | Net | Positive days | Top-5 share | True MTM DD | Worst trade MAE | Mean hold |
|---|---|---|---|---|---|---|---|---|
| 202606 | 50 ms | 164 | −$7,940 | 28.6% | NA | −$9,400 | −$1,440 | 60.0s |
| 202606 | 100 ms | 149 | −$9,755 | 19.0% | NA | −$10,335 | −$2,400 | 60.0s |
| 202606 | 250 ms | 168 | −$10,620 | 40.0% | NA | −$13,240 | −$2,350 | 60.0s |
| 202606 | 500 ms | 205 | $845 | 45.5% | 1053.3% | −$4,750 | −$1,330 | 60.0s |
| 202607 | 50 ms | 107 | −$1,275 | 35.0% | NA | −$5,555 | −$1,380 | 60.0s |
| 202607 | 100 ms | 121 | $1,055 | 45.0% | 563.5% | −$5,520 | −$1,300 | 60.0s |
| 202607 | 250 ms | 126 | $2,680 | 70.0% | 211.8% | −$3,645 | −$1,430 | 60.0s |
| 202607 | 500 ms | 136 | −$14,470 | 33.3% | NA | −$15,540 | −$1,670 | 60.0s |

### Direction, latency 50 ms

| Month | Direction | Trades | Net | EV |
|---|---|---|---|---|
| 202606 | long | 96 | −$6,600 | −$69 |
| 202606 | short | 68 | −$1,340 | −$20 |
| 202607 | long | 54 | −$1,160 | −$21 |
| 202607 | short | 53 | −$115 | −$2 |

`closed_trade_max_drawdown_usd` и `mtm_max_drawdown_usd` хранятся отдельно. Второй показатель включает executable bid/ask переоценку каждой открытой позиции на каждом MBO event и является настоящей просадкой стратегии.

## Ограничения

- Это development research, не подтверждение edge.
- August/September GC MBO отсутствуют, поэтому честный shadow невозможен.
- MGC MBO отсутствует; GC PnL/queue нельзя линейно переносить на MGC.
- Реальные и demo-ордера не размещались.
