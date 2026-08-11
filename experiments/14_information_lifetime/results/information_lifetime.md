# Чистое исследование времени жизни MBO-информации

## Итог

**Надёжный торгуемый edge не найден.** Теперь это утверждение относится не к «лучшему горизонту отдельной модели», а к чистой decay-кривой одного фиксированного сигнала.

- У фиксированного 1-секундного score максимальный July IC равен **0.0844 на 500 мс**, 95% CI `[0.0055; 0.1644]`.
- На тех же 500 мс June IC равен **0.0371**, CI `[-0.0257; 0.1015]`: эффект не подтверждается между месяцами.
- Исполнимый taker EV отрицателен на каждом горизонте. Лучший `all-events` net EV: **June −$39.15**, **July −$44.09** на сделку.
- Event-driven absorption/trap отрицателен и как taker, и как maker.
- Одна horizon-specific maker-ячейка дала плюс в обоих месяцах, но нестабильна по дням и выбрана из 2 744 комбинаций. Это исследовательский кандидат, не готовая стратегия.

Никакие реальные или demo-ордера не отправлялись.

## 1. Чистая lifetime-кривая

Используется **один** LightGBM score, обученный предсказывать signed mid-markout через заранее зафиксированную 1 секунду.

- Train score: causal expanding-month OOF, November–May.
- June/July: одна финальная модель, обученная на October–May.
- Пороги top/bottom `1% / 5% / 10%` зафиксированы только по train OOF.
- Для каждого split и tail один 30-минутно независимый event set создаётся один раз и переиспользуется на всех 14 горизонтах.
- Различия `scored_independent_events` возникают только из-за недоступной метки около reset/конца файла; `fixed_event_set_count` остаётся неизменным.

Главный файл: `horizon_summary.csv`. Для каждого горизонта и split он содержит:

- IC и daily-block bootstrap 95% CI;
- signed mid-price markout;
- signed executable-BBO markout;
- gross/net EV при $5 round trip;
- отдельные top/bottom 1%, 5%, 10%;
- число фиксированных и реально оценённых независимых событий;
- positive-day rate и CI net EV.

### Интерпретация decay

В July есть слабый локальный IC-пик на 500 мс, однако:

1. June CI включает ноль;
2. средняя направленная амплитуда слишком мала относительно реального spread;
3. на длинных горизонтах знак IC нестабилен, а на 30 мин July IC уже `−0.0835`;
4. ни один broad event set не даёт положительный исполнимый EV.

Корректный вывод: **возможно, слабая ranking-информация живёт примерно 0.5–5 секунд, но надёжное время жизни не установлено и taker-торговлю она не оплачивает.**

## 2. Horizon-specific модели отделены от lifetime

`horizon_specific_models.csv` содержит отдельную модель для каждого target horizon. Эти модели используются только как поиск торгового горизонта и для maker-матрицы. Они не используются в основном lifetime-выводе.

## 3. Maker: три времени разделены

`maker_timing_matrix.csv` содержит полную матрицу:

`signal model horizon × order TTL × post-fill holding horizon`

Всего 14 × 14 × 14 = **2 744 комбинации на split**. В каждой ячейке отдельно записаны:

- фактический `signal_age_at_fill` mean/median/p90;
- TTL лимитной заявки;
- cancel-race fills;
- post-fill holding horizon, отсчитываемый строго от фактического fill;
- fill rate, scored fills, net EV/sum и positive-day rate;
- последовательная симуляция: максимум один активный ордер или позиция.

Лучшая ячейка, выбранная только по June:

| Split | Signal horizon | TTL | Post-fill | Scored fills | Median fill age | Net | Positive days |
|---|---:|---:|---:|---:|---:|---:|---:|
| June | 100 ms | 1 s | 30 min | 226 | 241 ms | $41,460 | 54.5% |
| July, та же ячейка | 100 ms | 1 s | 30 min | 164 | 247 ms | $2,230 | 47.6% |

Это не PASS: прибыль упала примерно в 19 раз, большинство July-дней не положительные, а выбор сделан из 2 744 ячеек после многократного поиска. Ячейку можно только заморозить и проверить на новом untouched shadow-периоде.

## 4. Event-driven absorption/trap

Sampling не использует таймер. Raw-MBO state machine создаёт событие только когда:

1. один уровень атакован агрессивным объёмом ≥10 контрактов за ≤500 мс;
2. на том же уровне видимое replenishment ≥50% атакующего объёма;
3. атакованный Bid/Ask удержался;
4. давление этой стороны отсутствует ≥100 мс;
5. следующий реальный MBO event подтверждает causal state;
6. направление — против иссякшего агрессора.

Получено 11 195 train, 733 June и 666 July событий.

`event_trap_lifetime.csv` показывает:

| Split | Наименее плохой taker H | Net EV | 95% CI |
|---|---:|---:|---:|
| Train | 5 min | −$28.72 | `[−$41.12; −$15.34]` |
| June | 2 min | −$28.39 | `[−$64.07; $4.43]` |
| July | 30 min | −$19.02 | `[−$124.65; $83.12]` |

В `event_trap_maker_matrix.csv` лучшая June-ячейка имеет TTL 250 мс и post-fill 60 с: June **−$245**, идентичная July-ячейка **−$8,385**. Текущая trap-формулировка отвергнута.

## Ограничения

- June и July уже изучались ранее и не являются pristine holdout.
- Maker-кандидат требует нового будущего периода и correction for multiple testing.
- Локальный extract не содержит point-in-time Security Definition tag 1142; matching algorithm нужно проверить в live definitions.
- Latency 50 мс — сценарий, а не измеренное production-распределение.
- Hidden liquidity и дополнительная queue-ahead нагрузка не наблюдаемы в MBO.

## Файлы

- `horizon_summary.csv` — требуемая полная fixed-score lifetime-кривая.
- `fixed_score_lifetime.csv` — идентичная таблица под явным техническим именем.
- `horizon_specific_models.csv` — отдельный trading-horizon search.
- `maker_timing_matrix.csv` — 3D maker timing matrix.
- `event_trap_lifetime.csv` — event-driven trap decay.
- `event_trap_maker_matrix.csv` — trap TTL × post-fill matrix.
- `metrics.json`, `event_trap_metrics.json` — machine-readable summaries.

