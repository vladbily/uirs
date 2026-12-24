"""Точный косинусный поиск, индексы моделей и метрики BEIR."""

import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from beir.retrieval.evaluation import EvaluateRetrieval

from src.config.settings import Settings
from src.data.dataset import document_text
from src.models.embedding import encode, valid_matrix
from src.retrieval.query import query_text
from src.utils.files import read_json, write_json


def build_index(model, corpus, batch_size=Settings.BATCH_SIZE):
    """Кодирует корпус в матрицу эмбеддингов с фиксированным порядком ID."""
    doc_ids = sorted(corpus)
    matrix = encode(model, [document_text(corpus[doc_id]) for doc_id in doc_ids], batch_size=batch_size)
    return doc_ids, matrix


def load_index(model, corpus, config, model_info, corpus_hash, matrix=None):
    """Загружает или строит индекс модели с блокировкой на время обновления."""
    checkpoint = Path(config["checkpoint"])
    folder = checkpoint.parent / "index"
    doc_ids = sorted(corpus)
    info = {
        "model_id": config["model_id"],
        "weight_hashes": model_info["weight_hashes"],
        "encoding_files": model_info["encoding_files"],
        "corpus_hash": corpus_hash,
        "doc_ids": "doc_ids.json",
        "max_length": model.max_seq_length,
        "pooling": "cls",
        "normalization": "l2",
        "document_text": "title + space + text, stripped",
        "embedding_dim": model.embedding_dim,
        "threads": config["threads"],
        "batch_size": config["batch_size"],
    }
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return load_or_build_index(folder, info, doc_ids, model, corpus, config, matrix)


def load_or_build_index(folder, info, doc_ids, model, corpus, config, matrix):
    """Использует совместимый индекс или атомарно заменяет его файлы."""
    metadata = folder / "index_info.json"
    index_file = folder / "embeddings.npy"
    if matrix is None and metadata.exists() and index_file.exists():
        try:
            if read_json(metadata) == info and read_json(folder / info["doc_ids"]) == doc_ids:
                with index_file.open("rb") as file:
                    cached = np.load(file, allow_pickle=False)
                if valid_matrix(cached, len(doc_ids), model.embedding_dim):
                    return doc_ids, cached
        except (OSError, ValueError, EOFError):
            pass

    if matrix is None:
        _, matrix = build_index(model, corpus, config["batch_size"])
    if not valid_matrix(matrix, len(doc_ids), model.embedding_dim):
        raise ValueError("Некорректная форма, тип, значения или L2-нормы векторов индекса.")

    with NamedTemporaryFile(dir=folder, delete_on_close=False) as file:
        np.save(file, matrix, allow_pickle=False)
        file.close()
        # Убираем метаданные до завершения записи матрицы и порядка документов.
        metadata.unlink(missing_ok=True)
        Path(file.name).replace(index_file)
        write_json(folder / info["doc_ids"], doc_ids)
        write_json(metadata, info)
    return doc_ids, matrix


def search(vector, doc_ids, matrix, k=Settings.TOP_K):
    """Возвращает первые k документов по косинусному сходству с запросом."""
    if k < 1:
        raise ValueError("Число результатов k должно быть положительным.")
    scores = matrix @ vector
    top = np.argsort(-scores, kind="stable")[:k]
    return {doc_ids[i]: float(scores[i]) for i in top}


def retrieve(model, queries, doc_ids, matrix, k=Settings.TOP_K, batch_size=Settings.BATCH_SIZE):
    """Кодирует поисковые запросы и находит ближайшие документы для каждого из них."""
    query_ids = sorted(queries)
    vectors = encode(model, [query_text(queries[qid]) for qid in query_ids], batch_size=batch_size)
    if not valid_matrix(vectors, len(query_ids), model.embedding_dim):
        raise ValueError("Некорректные эмбеддинги поисковых запросов.")
    return {qid: search(vector, doc_ids, matrix, k) for qid, vector in zip(query_ids, vectors, strict=True)}


def evaluate(qrels, results, k=Settings.TOP_K):
    """Вычисляет Recall, nDCG и MRR на заданной глубине выдачи."""
    if not qrels or qrels.keys() != results.keys() or k < 1:
        raise ValueError("Для оценки нужны результаты каждого запроса и положительная глубина выдачи.")
    # Строго убывающие ранги сохраняют порядок выдачи BEIR при равном сходстве.
    ranked = {qid: {doc_id: -rank for rank, doc_id in enumerate(hits)}
              for qid, hits in results.items()}
    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(qrels, ranked, [k], ignore_identical_ids=False)
    mrr = EvaluateRetrieval.evaluate_custom(qrels, ranked, [k], metric="mrr")
    return {
        f"recall_at_{k}": recall[f"Recall@{k}"],
        f"ndcg_at_{k}": ndcg[f"NDCG@{k}"],
        f"mrr_at_{k}": mrr[f"MRR@{k}"],
    }
