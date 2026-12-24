"""Демонстрационный семантический поиск по SciFact."""

from time import perf_counter

from src.config.settings import Settings
from src.data.dataset import load_scifact, prepare_splits
from src.experiments.records import completed_runs
from src.models.embedding import encode, load_model, verify_model_info
from src.retrieval.query import query_text
from src.retrieval.search import load_index, search


def run_demo(config, query, k=Settings.TOP_K):
    """Ищет документы по одному запросу и измеряет время векторизации и поиска."""
    text = query_text(query)
    if k < 1:
        raise ValueError("Число результатов k должно быть положительным.")
    splits = prepare_splits()
    corpus, _, _ = load_scifact(Settings.VALIDATION_SPLIT, splits=splits)
    info = verify_model_info(config)
    model = load_model(config)
    ids, matrix = load_index(model, corpus, config, info, splits["version"][Settings.SCIFACT_CORPUS])
    start = perf_counter()
    hits = search(encode(model, [text], batch_size=Settings.LATENCY_BATCH_SIZE)[0], ids, matrix, k)
    elapsed = (perf_counter() - start) * 1000
    return [(doc_id, corpus[doc_id]["title"], score) for doc_id, score in hits.items()], elapsed


def show_demo(config, query, k, metrics_split):
    """Печатает выдачу по запросу и при наличии запрошенные метрики модели."""
    hits, elapsed = run_demo(config, query, k)
    print(f"Векторизация запроса и поиск: {elapsed:.2f} мс")
    if metrics_split:
        weights = verify_model_info(config)["weight_hashes"]
        measured = next((run for run in reversed(completed_runs())
                         if run["config"] == config | {"split": metrics_split}
                         and run["model"]["weight_hashes"] == weights), None)
        if measured:
            values = measured["metrics"]
            print(f"{config['model_id']} {metrics_split} ({measured['run_id']})")
            print(f"nDCG@10 {values['ndcg_at_10']:.5f} | Recall@10 {values['recall_at_10']:.5f} "
                  f"| MRR@10 {values['mrr_at_10']:.5f}")
            if "latency_p50_ms" in measured["measurements"]:
                print(f"Задержка p50 по замерам: {measured['measurements']['latency_p50_ms']:.2f} мс")
        else:
            print(f"Для этой модели нет завершённого прогона на {metrics_split}.")
    for doc_id, title, score in hits:
        print(f"{score:.6f}\t{doc_id}\t{title}")
