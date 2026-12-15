# APEX BIO — полный доступный архивный аудит и сопоставление с Transformer

15 декабря 2026 г. | Контрольный снимок 2600 | Не повышать экспериментальные контуры до production.

## Резюме

Прежние высокие результаты на структурированных задачах действительно содержатся в сохранённых протоколах. Они характеризуют эффективность специализированных представлений, локального обучения и маршрутизации, но не доказывают общий интеллект. Новый прямой тест на русском тексте обнаружил недостаточное языковое обобщение у физической сети; по числу предъявлений она выигрывает у выбранного свежего Transformer по фиксированному разрешению равенства импульсов, но почти сравнивается по однозначным ответам. При равном CPU-времени Transformer достигает немного большей точности. Частотный контроль остаётся конкурентоспособным. Это отрицательный результат для утверждения о всеобщем превосходстве APEX BIO.

## 1. Область аудита и происхождение

Проверены 40 верхнеуровневых ZIP-архивов (1 478 878 995 байт), в том числе 22 исходных с SHA-256-манифестами, 14 состояний и четыре других. Из 14 961 заявленной записи исходных архивов 14 959 совпадают; в NOVELTY два несовпадения (README.md, Makefile) и 52 записи сверх устаревшего манифеста. 70/70 файлов состояний совпали; 13/13 доступных родительских префиксов истории обучения совпали. COMPOSITION и CORE не имеют полного общего манифеста; CRC успешно проверен. Вложенная историческая коллекция: 55 источников, 3 399/3 399 файлов, 3 401 ZIP-элемент. 440 уникальных Python-файлов, 53 C++, 5 JS, 9 shell, 851 JSON на момент исходной инвентаризации. AST Python/JSON без ошибок. Не утверждается ручная проверка семантики каждого файла и сборка каждого исторического исходника.

В реестре 78 версий. Отдельные оригинальные релизы V5/V6/V52/V59/V64 не подтверждены; V5/V6 имеют общие оригинальные экспериментальные материалы, V52/V59/V64 — неполное восстановление оригинального эксперимента или снимка. `evidence/transformer_audit/versions.json` содержит все 78 полных записей прежнего реестра и текущий индекс явных маркировок путей в исторической коллекции. Маркировка выявлена для 62 версий; отсутствие явной маркировки по регулярному выражению не доказывает отсутствие материалов (например, `benchmark47`). Самостоятельные полные оригинальные ZIP для всех 78 в текущем окружении не проверены. Google Drive/GitHub в этом проходе не опрашивались и не изменялись. Сводки прежних экспериментов извлечены с хешами, но не переисполнены.

## 2. Исторические сравнительные эксперименты

| Протокол | APEX BIO | Transformer | Ограничение |
|---|---:|---:|---|
| V45, 180 одинаковых записей на 2 seed | 33/36 | 0/36 | APEX восстановлен из ранее обученного родителя, Transformer свежий; shared host search |
| V45, равное время 32,35 с суммарно | 33/36 | 33/36 | Transformer 175 914 повторных предъявлений; время полного вывода 78,23 против 0,107 с |
| V47, свежие веса, равное время около 4,1 с | 63/63 | 63/63 | 99 против 13 330 предъявлений; детерминированные цепочки известного семейства |
| V48, обновление цепочек, равное время | 495/495 | 99/495 (без replay) | разные политики replay, обновления и исходная структура; не равенство числа предъявлений |
| V49, одинаковые 123 предъявления | 495/495 | 103/495 | детерминированные цепочки, точный словарь также решает |
| V49, одинаковые 495 предъявлений | 495/495 | 329/495 | повторные оценки одних задач |
| V50, 150 структурированных примеров | 216/216 | 46/216 | факторные роли заданы; dictionary 216/216 |
| V50, текстовые короткие продолжения | 48/48 грамматических | 45/48 | маленький словарь; n-gram 48/48; не exact match |
| V51, композиция абзацев | 24/24 | 12/24 | paragraph Transformer; APEX воспроизводит обученные абзацы, все 4-граммы уже встречались |
| V54, 50 коротких эпизодов | 30/30 | 2/30 | длинный эксперимент завершён лишь 8/19 687 переходов; нет парной длинной оценки |
| V69, 1 284 перехода | исторический checkpoint | 3 seed, 1 и 20 проходов | 249 864 параметра, 4-token контекст; не равны lifetime и параметры |

Все сводки и идентификаторы исторических источников содержатся в `versions.json`. На V45 равное время дало одинаковую точность, но скорость Transformer намного выше. На V49 высокая экономия демонстраций не является доказательством универсальности: сильный символический baseline решает задачу без симуляции нейронов. На V51 длинный текст — извлечение и рекомбинация абзацев, не самостоятельная генерация каждого слова.

## 3. Новый основной тест — один и тот же словарь, одинаковые предъявления

`apexbio.matched_transformer`: 48 различных абзацев из собственного старого корпуса, разбиение детерминированной хеш-сортировкой с фиксированной солью, 32 train / 16 test. Только обучающие абзацы определяют 64 наиболее частых токена (слова и пунктуация, lower-case). Сохраняются исключительно непосредственно соседние токены, когда оба известны. Из 2 010 train позиций пригодны 279; из 1 049 test — 145. 107 test позиций имеют известную пару, 38 — не встречавшуюся в train пару. Нет пересечения точных абзацев, но корпус одного семейства и стилистически зависим; тест не внешний и не полнословный. Три сети используют одинаковые 145 позиций (435 оценок, не 435 независимых задач). Нет настройки по test; выбран LR 0.003 и gain 12 как фиксированные протокольные значения, не оптимум.

Обе модели получают 64 дискретных представления. APEX: 128 ансамблей (отдельные вход/выход), 16 возбуждающих и 4 тормозящих клетки на ансамбль, 2 600 клеток с 40 резервными, 20 800 компартментов, 32 768 графовых контактов; начальная задача имеет 0 графовых контактов. 279 записей, две 30-шаговые стимуляции на запись, 16 740 физических учебных шагов по 0,1 мс, одна консолидация. Transformer: свежие веса, 2 causal self-attention layers, d=16, heads=2, FF=32, AdamW, 6 752 параметра, два входных элемента (общий BOS-вектор и предыдущий токен), одно предсказание цели на запись. Равенство семантического словаря и номинальной ширины не означает равенства независимых параметров, биофизических переменных или FLOP. CPU FP32, один поток/модель, общий потолок обучения 120 CPU-секунд. Общее время измеряется `process_time`; setup отдельно, не включены парсинг данных и оценки. Совместные процессы конкурировали за ресурсы VM, CPU-время не равно wall-time. Нативный симулятор и обычный PyTorch работают на AMD EPYC 9V74, CPU quota 4; не GPU и не нейроморфный ASIC.

Top1 APEX: равенство пиков либо разрешается по фиксированному ID токена (не по ответу), либо считается воздержанием (строгий Top1). Top5 учитывает только ансамбли выше порога; Transformer выдаёт полное ранжирование. Частотный контроль — счётчики train, без физических вычислений. Режим context Transformer использует до 8 известных последовательных предыдущих токенов; это дополнительная информация, поэтому он не считается строго одинаковым входом.

| Модель | Top1 | Строгий Top1 | Top5 | Новые пары Top1 | Новые пары Top5 |
|---|---:|---:|---:|---:|---:|
| APEX BIO | 112/435 | 76/435 | 249/435 | 0/114 | 0/114 |
| Transformer, 279 предъявлений | 73/435 | 73/435 | 218/435 | 1/114 | 11/114 |
| Transformer, равный CPU, replay | 116/435 | 116/435 | 257/435 | 0/114 | 11/114 |
| Transformer, до 8 токенов, 279 целей | 70/435 | 70/435 | 229/435 | 2/114 | 14/114 |
| Частотный | 117/435 | 117/435 | 246/435 | 0/114 | 0/114 |

APEX воздерживается в 244/435 при строгом чтении. Уверенность Transformer не калибрована, отсутствие abstain не является преимуществом безопасности. 76/435 против 73/435 — всего три попадания разницы, нет доказанной статистической значимости. Частотный контроль имеет 39/145 Top1, 82/145 Top5. Повторение той же выборки по трём seed не увеличивает количество уникальных текстовых наблюдений. Перплексия и NLL между архитектурами не сравниваются: у APEX отсутствует единое нормированное распределение, а искусственное сглаживание изменило бы модель.

## 4. Равный процессорный бюджет и вычислительная стоимость

| Режим | Предъявления (3 seed) | CPU обучение, с | CPU вывод 29 уникальных входов/seed, с |
|---|---:|---:|---:|
| APEX BIO | 837 | 77.202887 | 12.189794 |
| Transformer — 1 проход | 837 | 2.315262 | 0.003560 |
| Transformer — CPU replay | 297,638 | 77.209164 | 0.002731 |

Режим replay продолжает с тех же весов, на тех же данных батчами до 16, до измеренного CPU-бюджета нативного обучения. Перерасход не более последнего батча; точность не используется для остановки. Равный CPU не означает равное число предъявлений. Нативный вывод выполняется по одному входу, Transformer — батч всех уникальных входов: это время конкретных реализаций, не сравнение single-token latency и не доказательство теоретической эффективности архитектуры. Пиковая RSS включает разные runtime и измерена внутри процессов. Нативный симулятор на CPU существенно медленнее. Энергия и стоимость GPU не измерялись.

## 5. Полная словарная архитектура 2600 — дополнительная проверка

Доверенный pin `eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787`, 62 700 клеток, 501 600 компартментов, 629 184 графовых контакта, 247 232 защищённых контакта. Восстановлен нативный snapshot, проверены 944 адресные лексические связи и точная история 2 600 переходов. Не меняется основной checkpoint. Код `apexbio.cli evaluate` исполнялся с `--count 32`; три свежих 16-мерных Transformer (51 256 параметров) обучены с одинаковым словарём 1 416 единиц и первыми 2 600 целевыми предъявлениями, одно обновление на предъявление. Тест — одинаковые 32 уникальные изученные пары и 32 внутренние будущие пары, ранее не предъявленные, источник известен. Все 64 строки у трёх Transformer идентичны нативным. Весь словарь 1 416 уже задан исторической архитектурой и одинаков для обеих моделей, в отличие от train-only словаря нового основного теста. Время 1 561,44 с из исторического манифеста — записанное wall-time языкового обучения, не полный lifetime и не строго сопоставимое CPU-время свежего обучения. Нативная сеть имеет дополнительную историческую подготовку; равенство полных бюджетов не утверждается.

| Модель | Изученные Top1 | Изученные Top5 | Новые Top1 | Новые Top5 |
|---|---:|---:|---:|---:|
| APEX 2600 | 13/32 | 23/32 | 0/32 | 0/32 |
| Частотный | 17/32 | 22/32 | 0/32 | 0/32 |
| Transformer seed 896011 | 0/32 | 4/32 | 2/32 | 3/32 |
| Transformer seed 896012 | 0/32 | 4/32 | 2/32 | 3/32 |
| Transformer seed 896013 | 0/32 | 3/32 | 1/32 | 3/32 |

Строгое чтение, отсутствие ошибок физической динамики. APEX лучше сохраняет ранее предъявленные пары, но частотный baseline превосходит его в Top1. Свежий Transformer плохо обучен за один проход при заданном LR/width; ненулевое угадывание новых переходов не означает полноценное понимание. Сравнение на полном snapshot не равно свежему контролируемому эксперименту.

## 6. Генерация гипотез — одинаковый внешний опыт и одинаковые синтетические учителя

Четыре прежних физические среды 894011–894014, 8 дискретных символов, 16 возбуждающих клеток/ансамбль, 16 компонент вектора Transformer, 4 792 параметра. Перепроверены исходные сырые трассы. Fresh Transformer получает точный порядок демонстраций двух физических операторных банков. Отдельные настройки рабочей памяти и истории APEX не уравнены, поэтому одинаковы только предъявления задачи перехода. У APEX программный синтез 1 344 аффинных обратимых программ на основе пяти наблюдений. Обе архитектуры получают один из двух потоков: только пять наблюдённых переходов, два банка = 10 предъявлений, либо восемь переходов из общей синтезированной программы, два банка = 16 предъявлений. Три реально скрытых перехода на среду, 12 всего. Проверяется первый переход и полная траектория до повторного состояния общим алгоритмом остановки; Transformer строит таблицу argmax из своих выходов. Новые результаты Transformer не являются дополнительными физическими испытаниями. В историческом запуске отсутствует отдельное CPU-время обучения банков, поэтому равный бюджет времени здесь не утверждается. 128 проходов — отдельный диагностический режим без равенства числа предъявлений.

| Поток | APEX первый/полный вывод | Transformer 1 проход | Transformer 128 проходов |
|---|---:|---:|---:|
| Только наблюдения | 0/12; 0/12 | 0/12; 0/12 | 0/12; 0/12 |
| Общий синтезированный prior | 12/12; 12/12 | 4/12; 0/12 | 12/12; 12/12 |

При равных 64 предъявлениях синтезированных учителей (суммарно четыре среды) APEX значительно эффективнее по усвоению. При 8 192 повторных предъявлениях Transformer сравнивается. Символический генератор уже даёт 12/12: это не доказательство самостоятельного нейронного открытия правила. Правильные псевдоцели на скрытых входах вычислены из общей гипотезы и предоставлены обеим моделям. Они не являются фактическими скрытыми наблюдениями, но являются обучающими целями, поэтому нельзя назвать этот результат чистым нейронным обобщением на не обученный вход. Идентификационные контрпримеры предыдущего этапа остаются: две ненаблюдаемые перестановки неразличимы при пяти наблюдениях, два согласованных ложных наблюдения могут обмануть repair.

## 7. Состояние всей системы и quality gate

| Область | Доказательное состояние | Ограничение |
|---|---|---|
| Биофизика | 8 компартментов, химические прокси, проводимости, пластичность | reduced model, не калиброванная ткань человека |
| Хранение и восстановление | ранее проверенные snapshot 4/4, 6/6 восстановлений малых рассуждений | не все контроллеры в общем формате; не доказана устойчивость к аварии питания |
| Грамматика | факторные/нелинейные ограниченные тесты | явно выделенные роли/ансамбли, неизвестный язык не освоен |
| Рекурсивный вывод | 162/162 на малых графах, до 15 переходов | внешний цифровой алгоритм управления |
| Непрерывная память | 229/229 окон с контекстом и независимой памятью | малые сети, engineered gating |
| Физическая история | причинное участие в остановке циклов | временная дискретная проверка целостности |
| Генерация и пересмотр гипотез | цифровой синтез + физическая компиляция, 19/19 после repair | narrow grammar, известный способ изменения |
| Большая сеть | 3/3 интеграции rule candidate, 631 488 контактов в отдельном снимке | новые контроллеры не интегрированы, 25 исторических регрессий с активными новыми путями не пройдены |
| Язык | 2 600/19 687 исторических пар (13,21%) | 0 новых переходов в свежем нативном тесте; не свободная речь |
| Сверхинтеллект | цель | не достигнут, метрики не доказывают AGI |

**Не promote.** Не наращивать число отдельных контроллеров без общего теста. Следующие P0: (1) нативный многотокенный контекст с обучаемым распределением выходов и физической калибровкой неопределённости; (2) независимый внешний лицензированный русский корпус с документным разделением, открытым словарём, Top1/Top5, NLL при нормированном распределении и ручным контролем генерации; (3) сравнение Transformer, n-gram и одинаково информированных цифровых/биофизических гибридов при равных данных, ширине, бюджете параметров, а также отдельно времени и энергии; (4) повторить 25 исторических регрессий с активными новыми контурами и оставшиеся 62 сценария изоляции; (5) лишь после этого продвигать новый физический snapshot и продолжать corpus cursor. На текущем проходе никаких изменений исходных больших состояний и дополнительного языкового обучения основного snapshot.

## 8. Воспроизведение и проверка

Исходный архив 1 139/1 139 payload hashes проверен перед изменениями. Существующие 12 библиотек взяты из проверенной локальной сборки; новые нативные исходники не менялись. Три новых маленьких физические сети и один большой read-only evaluation реально запускались. 316 прежних тестов прошли, 10 новых проверок протокола прошли отдельно (326/326). Отдельный verifier пересчитал все новые метрики, проверил состав данных, порядок демонстраций, бюджет, полноту тестов, импульсы и ранжирования. Это проверка отчёта, а не независимый rerun обучения. Ошибки первого запуска: число клеток 2 560 не кратно требуемым 100 — исправлено резервом 40 без изменения числа представлений; PyTorch `argsort` при stable требует `dim=` — исправлено до успешных запусков. Логи сохранены. Не использовались результаты test для настройки гиперпараметров. Код использует CPU PyTorch 2.10.0+cpu. Новые тесты используют сохранённые evidence и не требуют PyTorch для recount.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make build guarded novelty transaction isolation predictive auto-revision recursive continuous history self-history persistent
python -O -m unittest discover -s tests -v
python -O -m apexbio.transformer_audit_report --out /tmp/verified_audit.json
python tools/audit_versions.py
python -O -m apexbio.matched_transformer data --out /tmp/data.json
python -O -m apexbio.matched_transformer native --seed 895011 --out /tmp/native.json
python -O -m apexbio.matched_transformer transformer --seed 895011 --native-report /tmp/native.json --out /tmp/transformer.json
python -O -m apexbio.matched_transformer transformer_context --seed 895011 --native-report /tmp/native.json --out /tmp/context.json
# Repeat with seeds 895012 and 895013; timings will differ with environment.
python -O -m apexbio.cli evaluate --cp /path/to/TRANSACTION_PARENT_2600 --pin eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787 --threads 1 --count 32 --out /tmp/native2600.json
python -O -m apexbio.state2600_transformer --cp /path/to/TRANSACTION_PARENT_2600 --out /tmp/transformer2600.json
python -O -m apexbio.hypothesis_transformer --out /tmp/hypotheses.json
```

`evidence/transformer_audit/`: dataset.json, per-seed physical and Transformer reports, full snapshot native/Transformer reports, latest hypotheses comparator, inventory.json, versions.json, verified.json and logs. Historical results are archived, not newly benchmarked on current hardware. No explicit paired energy measurement. No independent external validation. No claims of brain equivalence or superintelligence.

## Appendix A. Inventory of local archives

| Архив | Тип | Проверка |
|---|---|---|
| APEX_BIO_ATTENTION_CANDIDATE_2588.zip | state | 5/5 SHA-256; cursor=2588; parent=True |
| APEX_BIO_AUDIT_EVIDENCE_2026-12-14.zip | other | CRC OK |
| APEX_BIO_CONTEXTUAL_STATE_2572.zip | state | 5/5 SHA-256; cursor=2572; parent=True |
| APEX_BIO_GUARDED_PARENT_2592.zip | state | 5/5 SHA-256; cursor=2592; parent=True |
| APEX_BIO_INDUCTION_CANDIDATE_2564.zip | state | 5/5 SHA-256; cursor=2564; parent=True |
| APEX_BIO_NOVELTY_PARENT_2596.zip | state | 5/5 SHA-256; cursor=2596; parent=True |
| APEX_BIO_OPEN_STATE_2580.zip | state | 5/5 SHA-256; cursor=2580; parent=True |
| APEX_BIO_PERSISTENT_CHECKPOINTS.zip | other | CRC OK |
| APEX_BIO_RECURRENT_CANDIDATE_2584.zip | state | 5/5 SHA-256; cursor=2584; parent=True |
| APEX_BIO_RECURRENT_STATE_2584.zip | state | 5/5 SHA-256; cursor=2584; parent=True |
| APEX_BIO_RULES_CANDIDATE_2600.zip | state | 5/5 SHA-256; cursor=2600; parent=True |
| APEX_BIO_TRANSACTION_PARENT_2600.zip | state | 5/5 SHA-256; cursor=2600; parent=True |
| APEX_BIO_UNIFIED_ABSTRACT_REASONING.zip | sources | 893/893 SHA-256 |
| APEX_BIO_UNIFIED_ATTENTION.zip | sources | 403/403 SHA-256 |
| APEX_BIO_UNIFIED_COMPOSITION.zip | other | CRC OK |
| APEX_BIO_UNIFIED_CONTEXTUAL.zip | sources | 223/223 SHA-256 |
| APEX_BIO_UNIFIED_CONTINUOUS_REASONING.zip | sources | 1017/1017 SHA-256 |
| APEX_BIO_UNIFIED_CORE.zip | other | CRC OK |
| APEX_BIO_UNIFIED_DELAYED_COMPOSITION.zip | sources | 815/815 SHA-256 |
| APEX_BIO_UNIFIED_FACTORIAL.zip | sources | 128/128 SHA-256 |
| APEX_BIO_UNIFIED_GENERATIVE_HYPOTHESES.zip | sources | 1139/1139 SHA-256 |
| APEX_BIO_UNIFIED_INDUCTION.zip | sources | 191/191 SHA-256 |
| APEX_BIO_UNIFIED_ISOLATION.zip | sources | 617/617 SHA-256 |
| APEX_BIO_UNIFIED_NONLINEAR_REASONING.zip | sources | 857/857 SHA-256 |
| APEX_BIO_UNIFIED_NOVELTY.zip | sources | 463/465 SHA-256; extra=52 |
| APEX_BIO_UNIFIED_OPEN_VOCAB.zip | sources | 272/272 SHA-256 |
| APEX_BIO_UNIFIED_PERSISTENT_REASONING.zip | sources | 1087/1087 SHA-256 |
| APEX_BIO_UNIFIED_PHASE_FEEDBACK.zip | sources | 758/758 SHA-256 |
| APEX_BIO_UNIFIED_PREDICTIVE.zip | sources | 694/694 SHA-256 |
| APEX_BIO_UNIFIED_RECURRENT.zip | sources | 342/342 SHA-256 |
| APEX_BIO_UNIFIED_RECURSIVE_REASONING.zip | sources | 952/952 SHA-256 |
| APEX_BIO_UNIFIED_REFLECTIVE_HYPOTHESES.zip | sources | 1100/1100 SHA-256 |
| APEX_BIO_UNIFIED_RULE_DISCOVERY.zip | sources | 930/930 SHA-256 |
| APEX_BIO_UNIFIED_SELF_REFERENTIAL.zip | sources | 1040/1040 SHA-256 |
| APEX_BIO_UNIFIED_SPIKE_GUARD.zip | sources | 465/465 SHA-256 |
| APEX_BIO_UNIFIED_STATE_2468.zip | state | 5/5 SHA-256; cursor=2468; parent=None |
| APEX_BIO_UNIFIED_STATE_2500.zip | state | 5/5 SHA-256; cursor=2500; parent=True |
| APEX_BIO_UNIFIED_STATE_2532.zip | state | 5/5 SHA-256; cursor=2532; parent=True |
| APEX_BIO_UNIFIED_STATE_2564.zip | state | 5/5 SHA-256; cursor=2564; parent=True |
| APEX_BIO_UNIFIED_TRANSACTION.zip | sources | 573/573 SHA-256 |

## Appendix B. Все 78 записей исторического реестра

Число явно маркированных файлов не является числом полных релизов. Полные пути и исходные записи в versions.json. `registry` — историческая ссылка, не новая проверка оригинального ZIP.

| Версия | Статус реестра | Явные маркировки файлов | Источников по маркировке |
|---|---|---:|---:|
| V01 | previously_reported_historical_or_recovery_package | 133 | 2 |
| V02 | previously_reported_historical_or_recovery_package | 14 | 7 |
| V03 | previously_reported_historical_or_recovery_package | 40 | 6 |
| V04 | previously_reported_historical_or_recovery_package | 23 | 6 |
| V05 | byte_exact_experiment_members_repackaged | 0 | 0 |
| V06 | byte_exact_experiment_members_repackaged | 0 | 0 |
| V07 | previously_reported_historical_or_recovery_package | 29 | 6 |
| V08 | previously_reported_historical_or_recovery_package | 45 | 3 |
| V09 | previously_reported_historical_or_recovery_package | 49 | 3 |
| V10 | previously_reported_historical_or_recovery_package | 14 | 4 |
| V11 | previously_reported_historical_or_recovery_package | 11 | 4 |
| V12 | previously_reported_historical_or_recovery_package | 133 | 2 |
| V13 | previously_reported_historical_or_recovery_package | 54 | 2 |
| V14 | previously_reported_historical_or_recovery_package | 3 | 1 |
| V15 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V16 | previously_reported_historical_or_recovery_package | 8 | 2 |
| V17 | previously_reported_historical_or_recovery_package | 21 | 2 |
| V18 | previously_reported_historical_or_recovery_package | 26 | 1 |
| V19 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V20 | previously_reported_historical_or_recovery_package | 15 | 1 |
| V21 | previously_reported_historical_or_recovery_package | 21 | 2 |
| V22 | previously_reported_historical_or_recovery_package | 44 | 1 |
| V23 | previously_reported_historical_or_recovery_package | 102 | 4 |
| V24 | previously_reported_historical_or_recovery_package | 96 | 4 |
| V25 | previously_reported_historical_or_recovery_package | 109 | 3 |
| V26 | previously_reported_historical_or_recovery_package | 141 | 2 |
| V27 | previously_reported_historical_or_recovery_package | 33 | 8 |
| V28 | previously_reported_historical_or_recovery_package | 3 | 3 |
| V29 | previously_reported_historical_or_recovery_package | 25 | 2 |
| V30 | previously_reported_historical_or_recovery_package | 20 | 1 |
| V31 | previously_reported_historical_or_recovery_package | 97 | 2 |
| V32 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V33 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V34 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V35 | previously_reported_historical_or_recovery_package | 40 | 4 |
| V36 | previously_reported_historical_or_recovery_package | 44 | 4 |
| V37 | previously_reported_historical_or_recovery_package | 195 | 2 |
| V38 | previously_reported_historical_or_recovery_package | 115 | 7 |
| V39 | previously_reported_historical_or_recovery_package | 12 | 1 |
| V40 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V41 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V42 | previously_reported_historical_or_recovery_package | 12 | 8 |
| V43 | previously_reported_historical_or_recovery_package | 58 | 1 |
| V44 | previously_reported_historical_or_recovery_package | 51 | 3 |
| V45 | previously_reported_historical_or_recovery_package | 117 | 2 |
| V46 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V47 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V48 | previously_reported_historical_or_recovery_package | 49 | 3 |
| V49 | previously_reported_historical_or_recovery_package | 37 | 1 |
| V50 | previously_reported_historical_or_recovery_package | 33 | 2 |
| V51 | previously_reported_historical_or_recovery_package | 34 | 1 |
| V52 | new_executable_reconstruction | 0 | 0 |
| V53 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V54 | previously_reported_historical_or_recovery_package | 30 | 1 |
| V55 | previously_reported_historical_or_recovery_package | 5 | 5 |
| V56 | previously_reported_historical_or_recovery_package | 5 | 5 |
| V57 | previously_reported_historical_or_recovery_package | 5 | 5 |
| V58 | previously_reported_historical_or_recovery_package | 26 | 1 |
| V59 | historical_successor_reconstruction | 0 | 0 |
| V60 | previously_reported_historical_or_recovery_package | 85 | 5 |
| V61 | previously_reported_historical_or_recovery_package | 169 | 5 |
| V62 | previously_reported_historical_or_recovery_package | 1602 | 20 |
| V63 | previously_reported_historical_or_recovery_package | 29 | 2 |
| V64 | new_native_checkpoint_reconstruction | 0 | 0 |
| V65 | previously_reported_historical_or_recovery_package | 79 | 2 |
| V66 | previously_reported_historical_or_recovery_package | 0 | 0 |
| V67 | previously_reported_historical_or_recovery_package | 55 | 2 |
| V68 | previously_reported_historical_or_recovery_package | 56 | 2 |
| V69 | previously_reported_historical_or_recovery_package | 11 | 2 |
| V70 | previously_reported_historical_or_recovery_package | 119 | 2 |
| V71 | previously_reported_historical_or_recovery_package | 104 | 2 |
| V72 | previously_reported_historical_or_recovery_package | 29 | 2 |
| V73 | previously_reported_historical_or_recovery_package | 48 | 3 |
| V74 | previously_reported_historical_or_recovery_package | 43 | 2 |
| V75 | previously_reported_historical_or_recovery_package | 55 | 3 |
| V76 | previously_reported_historical_or_recovery_package | 798 | 6 |
| V77 | previously_reported_historical_or_recovery_package | 140 | 4 |
| V78 | previously_reported_historical_or_recovery_package | 209 | 3 |
