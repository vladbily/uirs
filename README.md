# Оптимизация эмбеддинг-моделей

Экспериментальный стенд УИРС и ВКР для измерения качества поиска и производительности BGE-small на CPU. Основная метрика — nDCG@10 на SciFact.

## Первый запуск

Работайте из корня проекта с Python 3.12.10 и uv. На Apple Silicon используйте нативный ARM64 Python.

```bash
uv sync --locked
uv run python -m src.data.dataset --train-pairs
uv run python -m src.models.embedding --config configs/baseline.yaml
uv run python -m src.experiments.run_experiment --config configs/baseline.yaml --quality-only
uv run python -m src.experiments.demo --config configs/baseline.yaml --query "Does exercise improve cardiovascular health?" --k 5
```

SciFact содержит 5 183 документа. Из исходных 809 размеченных train-запросов 647 идут в train и 162 в validation по seed 42. Все 300 исходных test-запросов сохраняются. Оценки активаций и дообучение используют train. При обучении используется один положительный документ на запрос, а пары с общими известными положительными документами и дубликатами текста фильтруются.

## Валидационные эксперименты

Зафиксируйте код и конфигурации в Git перед записью измерений. Версию BGE и зависимости фиксируют `configs/baseline.yaml` и `uv.lock`.

```bash
uv run python -m src.evaluation.sts
uv run python -m src.experiments.series --through 4
uv run python -m src.experiments.series --through 7
uv run python -m src.experiments.plot_results --split validation
```

`--through 4` готовит и измеряет B0, ONNX FP32 B1, динамический INT8 Q1 и magnitude-прунинг P1–P3. Фазы 5–7 добавляют activation-прунинг P4–P6, восстановление P7 и контроль B2, сокращение глубины D1–D8, комбинации C1a/C1b и C2 до и после обучения. Серия запускает каждую модель отдельно, повторно использует совпадающие готовые измерения и сохраняет причины выбора родителей в `results/validation_selection.json`. Конфигурации зависимых вариантов создаются в `configs/` после выбора по validation. Рабочий порог отбора задаёт `--max-ndcg-loss` (0,02 по умолчанию).

Для отдельной модели сначала выполните её преобразование, затем вызовите общую оценку. Чтобы увидеть метрики вместе с демопоиском, добавьте к команде demo параметр `--metrics-split validation` или `--metrics-split test`. Например, для P2:

```bash
uv run python -m src.optimization.pruning --config configs/pruning.yaml
uv run python -m src.experiments.run_experiment --config configs/pruning.yaml --sts
```

Преобразования находятся в модулях `src.optimization.quantization`, `src.optimization.pruning`, `src.optimization.depth` и `src.optimization.train`. Для новой архитектуры, новых весов или другого профиля ускорения задавайте отдельный ID и каталог. Q1 настроен на ARM64. Для x86 выберите профиль, поддерживаемый вашим CPU, в отдельной конфигурации. CPU-серия использует один поток, CLS-пулинг, L2-нормализацию и длину до 512 токенов. Префикс BGE добавляется поисковым запросам. Для latency используются по одному запросу за вызов, 30 прогревов и три прохода. Throughput берётся по медиане трёх кодирований корпуса с batch size 32. Peak RSS опрашивается каждые 10 мс от загрузки модели до окончания кодирования корпуса.

## Финальная оценка

Согласуйте с руководителем список моделей и порог допустимой потери nDCG@10. После завершения validation зафиксируйте итоговые YAML и код в Git. Перед первым использованием SciFact test сохраните согласованный протокол. В примере перечислены B0 и Q1, добавляйте `--config` для каждой модели утверждённой серии.

```bash
uv run python -m src.experiments.final_protocol freeze \
  --config configs/baseline.yaml --config configs/int8.yaml \
  --max-ndcg-loss 0.02 --approved-by "Имя руководителя"
uv run python -m src.experiments.final_protocol evaluate
```

`results/final_protocol.json` привязывает оценку к весам, версии данных, коду и параметрам. Для каждого варианта сохраняются `results/runs/<run_id>/run.json` и `retrieval.json`. Таблица `results/metrics.csv` и графики в `results/plots/` собираются из завершённых прогонов. Положительное значение `ndcg_delta_vs_baseline` означает снижение качества. В `summary.json` записываются Парето-варианты и, для test, модели в согласованном допуске по качеству.

## Источники и границы

Оценка относится к одной модели BGE-small, англоязычным SciFact и STS, фиксированному разбиению и конкретной машине. В журнале сохраняются модель CPU, RAM, архитектура, питание, версии библиотек и сырые времена. Первые проверки выполнены на Apple M4 с 16 ГиБ RAM, macOS 26.4 и Python 3.12.10 ARM64. Показатели скорости зависят от CPU, загрузки и температуры. Время подготовки и дообучения хранится в метаданных соответствующего checkpoint.

- BGE-small-en-v1.5 опубликована под MIT. [Карточка модели](https://huggingface.co/BAAI/bge-small-en-v1.5)
- BEIR SciFact и qrels опубликованы под CC BY-SA 4.0 согласно карточкам. [SciFact](https://huggingface.co/datasets/BeIR/scifact), [qrels](https://huggingface.co/datasets/BeIR/scifact-qrels)
- В карточке STS Benchmark на Hugging Face лицензия указана как неизвестная. [Карточка датасета](https://huggingface.co/datasets/mteb/stsbenchmark-sts)
