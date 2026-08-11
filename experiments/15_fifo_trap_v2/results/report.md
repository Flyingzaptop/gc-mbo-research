# Исправленный FIFO, trap-v2 и повторная проверка frozen ML

## Итог

**Готовой торговой стратегии всё ещё нет.** После консервативного исправления FIFO заранее замороженный кандидат `100 ms signal / 30 min hold` дал:

- `TTL 1 s`: June **+$31,955**, July **−$3,675** — кандидат развалился на тесте;
- `TTL 0.5 s`: June **+$29,930**, July **+$5,770**, но July bootstrap CI `[-$13,935; +$26,730]`, positive-day rate 50%, max drawdown **−$8,865**, а пять лучших дней дают 294% итоговой прибыли. Остальные дни суммарно убыточны.

Следовательно, `TTL 0.5 s` — только frozen shadow-кандидат. Торговать его нельзя до проверки на новом untouched-периоде.

## 1. Что исправлено

### 1.1 Conservative FIFO

Событие, которое только обнулило историческую очередь перед виртуальной заявкой, больше не даёт fill этой заявке в том же событии. Fill разрешён только:

1. по исполнению реальной заявки, стоявшей позади виртуальной;
2. либо по отдельной последующей торговой операции после того, как виртуальная заявка уже достигла начала очереди.

Добавлен регрессионный тест именно на запрет same-event fill. Все четыре теста FIFO проходят.

Это соответствует MBO-логике order ID и FIFO queue tracking: Databento описывает MBO как поток всех событий заявок, а их пример queue position отдельно предполагает FIFO ([MBO schema](https://databento.com/docs/schemas-and-data-formats/mbo), [queue-position example](https://databento.com/docs/examples/order-book/queue-position)).

### 1.2 Trap-v2

Реализованы требования замечаний:

- `strict_hold`: attacked level ни разу не пробивался;
- `break_reclaim`: уровень пробивался и затем был возвращён;
- maker размещается строго на `attacked_level`; если через 50 ms уровень уже не BBO, сигнал пропускается;
- refill ведётся по order ID как остаток `Adds − Cancels/Modifies`;
- независимые causal survival-варианты `100/250/500 ms`;
- записаны `attack / initial depth` и доля attack в rolling 60-second traded activity;
- lifetime использует один фиксированный event set на всех горизонтах;
- H-зависимая trading policy вынесена в отдельную таблицу;
- добавлены разрезы long/short, regular/overnight и spread buckets.

После 50 ms attacked level уже неактуален у **67.6% June** и **70.2% July** trap-событий. Прежняя постановка произвольной maker-заявки на текущий BBO проверяла другой, значительно более оптимистичный паттерн.

## 2. Frozen ML после FIFO-исправления

Параметры не подбирались повторно: target 100 ms, train score tails 1%, hold 30 min, TTL 0.5/1 s, один активный ордер/позиция, $5 round trip.

| Split | TTL | Trades | Net | EV/trade | Positive days | 95% monthly bootstrap | Max DD | Top-5 share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| June | 0.5 s | 106 | $29,930 | $282.36 | 66.7% | `[$2,179; $61,077]` | −$11,585 | 103% |
| July | 0.5 s | 70 | $5,770 | $82.43 | 50.0% | `[−$13,935; $26,730]` | −$8,865 | 294% |
| June | 1 s | 143 | $31,955 | $223.46 | 61.9% | `[$129; $67,191]` | −$11,990 | 109% |
| July | 1 s | 105 | **−$3,675** | −$35.00 | 42.9% | `[−$29,471; $22,021]` | −$17,070 | NA |

### 2.1 Изменение относительно ошибочного FIFO

| Split | TTL | Old net | Corrected net | Change |
|---|---:|---:|---:|---:|
| June | 0.5 s | $26,315 | $29,930 | +$3,615 |
| July | 0.5 s | $8,285 | $5,770 | −$2,515 |
| June | 1 s | $41,460 | $31,955 | −$9,505 |
| July | 1 s | $2,230 | **−$3,675** | −$5,905 |

Исправление уменьшило число scored fills примерно на 36–48%. У TTL 0.5 s June мог улучшиться из-за one-position simulation: удаление ложного fill освобождает стратегию для следующего сигнала. Это не означает улучшение fill model.

### 2.2 Структура TTL 0.5 s

- June: long +$8,020; short +$21,910.
- July: long +$175; short +$5,595.
- July regular +$3,755; overnight +$2,015.
- Почти весь July profit находится в spread bucket `3–4 ticks`; bucket `5+ ticks` отрицателен.
- July win rate 47.1%; equity достигала примерно +$13.7k и закончила на +$5.77k.

### 2.3 Точный continuous-event MFE/MAE

Отдельный Rust replay прошёл каждый MBO event между fill и exit. Покрыты **все 424 сделки**, все позиции дошли до выхода.

| Split | TTL | Mean MFE | Mean MAE | Median MFE | Median MAE |
|---|---:|---:|---:|---:|---:|
| June | 0.5 s | +$1,308 | −$993 | +$870 | −$635 |
| June | 1 s | +$1,168 | −$1,001 | +$760 | −$690 |
| July | 0.5 s | +$1,005 | −$815 | +$610 | −$665 |
| July | 1 s | +$830 | −$843 | +$540 | −$670 |

Ранее 14-точечная grid-оценка занижала и excursion opportunity, и внутрисделочный риск. Для July TTL 0.5 s mean grid MAE была −$579, точная event-by-event MAE — **−$815**. Это ещё один аргумент против запуска стратегии.

## 3. Trap-v2

Получено 5,970 train, 287 June и 188 July variant-events.

`trap_v2_lifetime_fixed.csv` использует один 30-минутно-независимый event set на всех H. `trap_v2_taker_policy.csv` отдельно моделирует H-зависимую последовательную торговлю.

Единственный агрегированно положительный exploratory-вариант в **реальной sequential policy**:

`break_reclaim / refill survival 500 ms / taker hold 30 min`

| Split | Events | Net | EV | Positive days | 95% monthly bootstrap | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| Train | 727 | $13,075 | $17.98 | 47.7% | NA | −$19,770 |
| June | 46 | $1,670 | $36.30 | 52.9% | `[−$15,806; $18,840]` | −$11,320 |
| July | 35 | **$145** | $4.14 | 66.7% | `[−$6,360; $6,365]` | −$4,580 |

Прежние $490 для July относились к фиксированному lifetime event set, а не к последовательной торговле; помещать их в trading-таблицу было ошибкой. Sequential policy экономически близка к нулю. Кандидат нестабилен по месяцам: October, November, February, March и May отрицательны; confidence intervals включают ноль. Это не подтверждённый edge.

У `strict_hold` слишком мало независимых событий в June/July, обычно единицы. Targeted trap-maker также почти полностью ограничен исчезновением attacked level после latency. Оснований считать trap самостоятельной стратегией нет.

## 4. Артефакты

- `trap_v2_lifetime_fixed.csv` — lifetime одной и той же информации на всех H;
- `trap_v2_taker_policy.csv` — отдельный H-dependent trading sweep;
- `trap_v2_maker_matrix.csv` — pattern × survival × TTL × post-fill;
- `trap_v2_breakdowns.csv`, `trap_v2_monthly.csv` — direction/session/spread/month;
- `trap_v2_reclaim500_30m_blotter.csv`, `trap_v2_reclaim500_30m_daily.csv` — exploratory ledger;
- `frozen_ml_blotter_exact.csv` — все сделки и точные continuous-event MFE/MAE;
- `frozen_ml_daily.csv`, `frozen_ml_summary_exact.csv`, `frozen_ml_breakdowns.csv`;
- `frozen_ml_old_vs_conservative.csv` — влияние FIFO-исправления;
- PNG: equity, daily PnL и monthly trap stability;
- исходники Rust/Python и SHA-256 manifest находятся в итоговом ZIP.

## 5. Ограничение и следующий шаг

Локальные данные заканчиваются **2026-07-30**. Untouched August/September shadow выполнить невозможно без новых GC MBO. MGC MBO также отсутствует; делить GC PnL на десять методологически нельзя.

После получения нового периода проверяется только один frozen-вариант: `100 ms / TTL 0.5 s / hold 30 min`. Никакого нового подбора параметров до shadow-результата.

Реальные и demo-ордера не размещались.
