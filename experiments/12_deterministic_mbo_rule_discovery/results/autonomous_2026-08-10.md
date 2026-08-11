# Автономное исследование causal MBO-стратегий GC

Дата: 2026-08-10  
Данные: Databento `GLBX.MDP3`, outright GC, октябрь 2025 — июль 2026  
Разбиение: train = октябрь–май, validation = июнь, test = июль  
Статус: исследование; никаких real/demo-ордеров не размещалось

## Краткий вердикт

Большинство естественных deterministic-идей не пережило spread, комиссию и последовательный walk-forward. Непосредственные MBO/L3-сигналы хорошо описывают состояние книги, но в проверенных постановках не давали устойчивого net directional edge.

Осталась одна экономически понятная гипотеза: продолжение сильного движения первого часа COMEX при подтверждающем aggressive order flow. У неё есть положительная область соседних параметров и положительные июнь/июль, но выбор сделан после большого числа экспериментов, а наблюдений мало. Поэтому это **research candidate, а не доказанная или готовая к live стратегия**.

Главная техническая находка ночной работы: прежняя «50 ms» проверка брала первый book-event после момента исполнения. Это могло незаметно добавлять почти секунду. Добавлен отдельный as-of replay: используется последний валидный event-time BBO не позже `decision_ts + 50 ms`; будущее исполнение не используется.

## Что именно считается causal

- Основная ось — `ts_event`; snapshot-записи упорядочиваются их доступным receive-time только там, где это необходимо для восстановления начальной книги.
- Активный outright-контракт выбирается по объёму **предыдущего UTC-дня**, а не по объёму ещё не закончившегося дня.
- Все признаки используют только завершённые MBO-события/секунды.
- Вход и выход оцениваются по соответствующей стороне BBO: long покупается по Ask и закрывается по Bid; short продаётся по Bid и закрывается по Ask.
- Комиссия: `$0.25` за сторону, `$0.50` round trip; объём — 1 oz (`0.01 lot`).
- Решение получает 50 ms latency, после чего цена берётся as-of из raw event stream.
- Между сделками нет наложения внутри одного правила; у сессионного кандидата максимум одна сделка в день.
- Данные не изменялись; создавались только derived caches, ledgers и отчёты.

Ограничение: исполнение всё ещё оценено по CME GC BBO. Торговаться будет cTrader XAUUSD CFD, поэтому broker-side Bid/Ask, basis, slippage и специфика лота ещё не подтверждены.

## Что было проверено

### 1. Rolling/mechanical VWAP reversion

Условия flat mechanical VWAP действительно встречаются, а механическая проекция будущей rolling-линии существенно точнее наивного baseline. Но это предсказание **линии VWAP**, а не цены.

Mean-reversion «цена отклонилась, rolling и projected VWAP почти совпали, входим на возврат» отрицателен во всех split:

| Выход | Train | June | July |
|---|---:|---:|---:|
| Rolling VWAP | -$428.4 | -$50.0 | -$36.1 |
| Projected VWAP 300s | -$397.6 | -$54.1 | -$18.4 |

Причина: пересечение часто происходит, но редкие продолжения движения намного тяжелее многочисленных небольших возвратов; moving target и spread уничтожают median edge.

### 2. Короткие deterministic MBO-правила

Проверялись flow breakout, absorption reversal, failed breakout, refill/queue/liquidity-vacuum комбинации, imbalance, microprice, OFI, trade imbalance, cancellations и их multi-window coherence.

- 42 первоначальных micro-правила: все отрицательны во всех восьми train-месяцах.
- Лучшее из этой группы: 51 сделка, около `-$39.3`, PF около `0.23`.
- Простые univariate markout-сканы показывали gross около нуля; типичные spread+fee порядка `$0.8–1.2` на сделку делали net отрицательным.
- Сделки чаще жили 10–20 секунд: такой масштаб особенно чувствителен к crossing costs.

### 3. Более длинные trend/breakout правила

Donchian, EMA pullback, compression breakout и flow exits также не дали рабочей области.

Лучшее устойчиво сравнимое правило `EP04E2`: 691 сделка, `-$727.7`, PF `0.459`; все восемь месяцев отрицательны. Удаление быстрых flow-exit не исправляло источник убытка.

### 4. Полный L3 стакан

Был построен event-level L3 replay с FIFO/order age, queue HHI, front/back concentration, lifecycle buckets, cancel/fill age, refill ratios/latency и unrestored liquidity.

- Rare-event store: 52,814 кандидатов, 51,794 полных совпадения.
- 66 ориентированных L3-признаков, 9 barrier outcomes, 21,573 univariate гипотезы.
- Discovery Oct–Dec → confirmation Jan–May: **0 robust rules**.
- Unbiased control каждые 15 секунд: 765,946 matched snapshots.
- 144 shallow-tree walk-forward конфигурации (`cadence`, `L3`, `combined`; 900/1800/3600 s): **0 qualified**.
- Лучшие последовательные tree-варианты имели только 2–3 положительных месяца из пяти; L3 не улучшил cadence baseline.

Вывод: L3 не бесполезен как описание исполнения/ликвидности, но не доказал standalone directional alpha в этой выборке.

### 5. Сессионные deterministic-паттерны

| Семейство | Число правил | Лучший train | Стабильность |
|---|---:|---:|---|
| COMEX ORB | 108 | -$41.8, PF 0.966 | 4/8 positive; reject |
| Opening false break | 468 | +$59.4, PF 1.078 | 5/8, worst -$79; reject |
| Session impulse | 432 | несколько положительных low-frequency вариантов | большинство ломается на следующем месяце |

Формально прошедший minimum-count session impulse (`London→COMEX continuation`, 93 train trades) дал train `+$55.7`, June `+$13.5`, но July `-$46.8`; он отклонён.

Expanding selection из 432 session-правил тоже провалилась. Три разумных способа каждый месяц выбирать «лучшее по прошлому» дали Jan–May соответственно `-$156.7`, `-$396.3` и `-$411.9`. Это прямое свидетельство data-mining risk: красивое полное train-итого не означает переносимость.

## Оставшаяся гипотеза: COMEX opening-drive continuation

### Causal правила входа

1. В 08:20 New York фиксируется Mid активного GC outright.
2. В 09:20 New York фиксируется текущий Mid.
3. `move_ticks = (Mid_09:20 - Mid_08:20) / $0.10`.
4. Требуется `abs(move_ticks) >= 100`, то есть движение не меньше `$10/oz`.
5. Direction — знак движения: рост → long, падение → short.
6. 60-секундный aggressive trade imbalance должен подтверждать direction: `direction × imbalance_60 >= 0.05`.
7. Вход — один раз в день, через 50 ms, только если реальный as-of spread не шире 10 GC ticks.

### Causal правила выхода, исследуемая область

- Отслеживается executable gross PnL по Bid/Ask.
- После достижения running MFE около `$4–6` активируется profit trail.
- Выход при drawdown от running MFE около `$2–4`, подтверждённом двумя завершёнными секундными состояниями.
- Рыночный выход не посылается в явно аномальный BBO: ожидается spread ≤10 ticks, но не дольше 60 секунд.
- Если trail не сработал — time exit через 60 минут.
- Hard stop в текущем кандидате отсутствует: тесты stop `$10/$20/$30` резко ухудшили edge и число положительных месяцев.

Отсутствие stop — не преимущество, а главный risk blocker. Оно показывает, что стратегия зарабатывает, терпя глубокий adverse excursion; исторический максимум не ограничивает будущий tail.

### Устойчивость параметров до event-level коррекции

- Move threshold 100/150/200 ticks сохранял положительные train, June и July при том же `flow >= 0.05`.
- Для `arm=$5`, `max_hold=60m`, без stop все 20 комбинаций `min_hold={0,60,180,300,600}s × trail={$1,$2,$3,$5}` были положительны на train, June и July.
- 49 из 800 широких exit-конфигураций прошли train stability screen; 49/49 были положительны в June, но только 25/49 в July.
- Устойчивая локальная область была сосредоточена вокруг `arm=$5`, `max_hold=60m`, без stop. На 30m область исчезала; на 90/120m становилась слабее.
- Усиление flow threshold с 0.05 до 0.10 дало идеально выглядящие 8/8 train, но оставило в July единственную убыточную сделку. Это явный пример переобучения фильтра.

### Финальная as-of переоценка

<!-- ASOF_METRICS_START -->
Финальные числа будут вставлены после завершения полного as-of replay поверхности вход/выход.
<!-- ASOF_METRICS_END -->

## Статистическая честность

Даже положительный final candidate нельзя назвать доказанным:

- всего около 30 train-сделок и по несколько сделок в June/July;
- были просмотрены десятки тысяч feature/threshold/horizon комбинаций;
- June и July уже неоднократно открывались в ходе исследований и больше не являются чистыми holdout для новых вариантов;
- одна-две сделки существенно меняют total/PF;
- CME futures BBO не равен исполняемому cTrader CFD BBO;
- hard stop убивает наблюдаемый edge, поэтому tail risk не идентифицирован.

Правильное название результата: **перспективная low-frequency гипотеза с положительным historical diagnostic**, а не «стабильно прибыльный алгоритм».

## Position sizing

До broker-side forward validation — только фиксированные `0.01 lot`; никакого увеличения позиции от equity. Leverage уменьшает margin requirement, но не уменьшает dollar PnL и tail loss.

Процент банка нельзя честно назначить без stop-distance. Исторический worst excursion на 1 oz был порядка нескольких процентов от банка `$1000`, но будущий часовой gap может быть намного больше. Формула `1–10% банка` без определённого stop — это процент margin, а не контролируемый риск.

## Что делать дальше

1. Заморозить один rule set без дальнейшего подбора на Oct–Jul.
2. Подключить read-only cTrader XAUUSD Bid/Ask и вести shadow ledger без ордеров.
3. Накопить минимум 100 новых сигналов или не менее 3 календарных месяцев, не меняя правила.
4. Сравнить CME signal-time с реальным cTrader fill proxy: basis, spread, latency, rejected/wide-market events.
5. Только если forward PF >1, monthly PnL не концентрирован в одной сделке и найден приемлемый tail stop, переходить к demo.

## Основные артефакты

- `opening_drive_surface_asof_50ms_ledger.parquet` — final event-time ledger.
- `opening_drive_surface_asof_50ms_summary.csv/json` — поверхность соседних параметров.
- `opening_drive_time_grid_*` — проверка времени сигнала, move/flow thresholds.
- `opening_drive_exit_stability_*` — 800 exit-конфигураций.
- `l3_tree_walkforward_summary.json` — walk-forward L3/tree отрицательный контроль.
- `l3_edge_scan_summary.json` — 21,573 L3 hypotheses, 0 robust.
- `session_*_summary.*` — ORB/false-break/impulse каталоги.
- `flat_vwap_reversion_20m/metrics.json` — отрицательный VWAP-reversion эксперимент.

## Воспроизводимость

Ключевые скрипты:

- `scripts/research_mbo_rules.py`
- `scripts/build_l3_rule_candidates.py`
- `scripts/build_l3_uniform_candidates.py`
- `scripts/run_l3_tree_walkforward.py`
- `scripts/research_session_orb.py`
- `scripts/research_session_false_break.py`
- `scripts/research_session_impulse.py`
- `scripts/research_opening_drive_exits.py`
- `scripts/research_opening_drive_exit_stability.py`
- `scripts/research_opening_drive_time_grid.py`
- `scripts/reprice_session_candidate.py`
- `scripts/reprice_opening_drive_surface.py`
- `rust/gc-mbo/src/bin/asof_bbo.rs`

