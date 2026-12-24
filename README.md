# Оптимизация эмбеддингов BGE-small

Стенд для сравнения качества семантического поиска и производительности BGE-small на CPU. Поддерживает ONNX FP32, динамическую INT8-квантизацию, структурный прунинг FFN, сокращение глубины и дообучение. Основная метрика поиска — nDCG@10 на SciFact.

## Быстрый старт

Команды выполняются из корня проекта с Python 3.12.10 и uv. На Apple Silicon используется нативный ARM64 Python.

```bash
uv sync --locked
uv run python -m main data --train-pairs
uv run python -m main baseline --config configs/baseline.yaml
uv run python -m main evaluate --config configs/baseline.yaml --quality-only
uv run python -m main demo --config configs/baseline.yaml --query "Does exercise improve cardiovascular health?" --k 5
```

`uv run python -m main --help` выводит все команды. Для параметров конкретной команды, например `evaluate`, используй `uv run python -m main evaluate --help`.

SciFact содержит 5 183 документа. Из исходных 809 размеченных train-запросов 647 идут в train и 162 в validation по seed 42. Все 300 исходных test-запросов сохраняются. Оценки активаций и дообучение используют train. При обучении используется один положительный документ на запрос, а пары с общими известными положительными документами и дубликатами текста фильтруются.

## Валидационные серии

Версия BGE задана в `configs/baseline.yaml`, версии зависимостей — в `uv.lock`.

Общие пути и значения по умолчанию собраны в `src/config/settings.py`. Параметры из YAML конкретной модели имеют приоритет. Общие операции с файлами находятся в `src/utils/files.py`.

```bash
uv run python -m main sts
uv run python -m main series --through 4
uv run python -m main series --through 7
uv run python -m main plot --split validation
```

`--through 4` запускает базовые B0 и B1, динамический INT8 Q1 и прунинг по весам P1–P3. `--through 7` добавляет прунинг по активациям P4–P6, дообучение P7 и B2, эксперименты с глубиной D1–D8 и комбинации C1a/C1b и C2. Каждая модель оценивается в отдельном процессе. Серия повторно использует завершённые измерения для совпадающих конфигураций и записывает обоснование выбора родительских моделей в `results/validation_selection.json`. Допустимая потеря nDCG@10 задаётся через `--max-ndcg-loss` и по умолчанию составляет 0,02.

### Подготовка и оценка P2

```bash
uv run python -m main prune --config configs/pruning.yaml
uv run python -m main evaluate --config configs/pruning.yaml --sts
```

Команды `onnx`, `depth` и `train` также принимают `--config`. Демопоиск выводит сохранённые метрики модели с параметром `--metrics-split validation` или `--metrics-split test`. У каждого варианта собственные ID, конфигурация и каталог артефактов. Q1 использует профиль ARM64. Для x86 профиль задаётся в конфигурации модели.

## Измерения на CPU

По умолчанию оценка использует один поток, CLS-пулинг, L2-нормализацию и длину до 512 токенов. Префикс BGE применяется к поисковым запросам. Задержка измеряется по одному запросу за вызов после 30 прогревов, в три прохода по выборке. Пропускная способность вычисляется по медиане трёх кодирований корпуса с размером батча 32. Peak RSS опрашивается каждые 10 мс от загрузки модели до конца кодирования корпуса.

## Оценка на тестовой выборке

Состав тестовой серии и допустимая потеря nDCG@10 задаются при создании протокола. Пример включает B0 и Q1 с порогом 0,02.

```bash
uv run python -m main final freeze \
  --config configs/baseline.yaml --config configs/int8.yaml \
  --max-ndcg-loss 0.02 --approved-by "$(git config user.name)"
uv run python -m main final evaluate
```

`results/final_protocol.json` связывает оценку с весами, версиями данных и кода, параметрами запуска и автором протокола. Каждый прогон сохраняет метрики и условия запуска в `results/runs/<run_id>/run.json`, а поисковую выдачу — в `retrieval.json`. Из завершённых прогонов собираются локальная таблица `results/metrics.csv` и графики в `results/plots/`. Положительное значение `ndcg_delta_vs_baseline` означает снижение качества. В `summary.json` сохраняются Парето-варианты и модели, которые укладываются в порог потери качества на test.

## Источники и границы

Оценка относится к одной модели BGE-small, англоязычным SciFact и STS, фиксированному разбиению и конкретной машине. В журнале сохраняются модель CPU, RAM, архитектура, питание, версии библиотек и сырые времена. Первые проверки выполнены на Apple M4 с 16 ГиБ RAM, macOS 26.4 и Python 3.12.10 ARM64. Показатели скорости зависят от CPU, загрузки и температуры. Время подготовки и дообучения хранится в метаданных соответствующего checkpoint.

- BGE-small-en-v1.5 опубликована под MIT. [Карточка модели](https://huggingface.co/BAAI/bge-small-en-v1.5)
- BEIR SciFact и qrels опубликованы под CC BY-SA 4.0 согласно карточкам. [SciFact](https://huggingface.co/datasets/BeIR/scifact), [qrels](https://huggingface.co/datasets/BeIR/scifact-qrels)
- В карточке STS Benchmark на Hugging Face лицензия указана как неизвестная. [Карточка датасета](https://huggingface.co/datasets/mteb/stsbenchmark-sts)
