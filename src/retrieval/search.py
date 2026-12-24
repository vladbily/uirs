"""Exact cosine search, checkpoint-specific indexes and BEIR metrics."""

import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile

from beir.retrieval.evaluation import EvaluateRetrieval
import numpy as np

from src.common import query_text, read_json, write_json
from src.data.dataset import document_text
from src.models.embedding import encode


def build_index(model, corpus, batch_size=32):
    doc_ids = sorted(corpus)
    matrix = encode(model, [document_text(corpus[doc_id]) for doc_id in doc_ids], batch_size=batch_size)
    return doc_ids, matrix


def load_index(model, corpus, config, model_info, corpus_hash, matrix=None):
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
    metadata = folder / "index_info.json"
    index_file = folder / "embeddings.npy"
    if matrix is None and metadata.exists() and index_file.exists():
        try:
            if read_json(metadata) == info and read_json(folder / info["doc_ids"]) == doc_ids:
                cached = np.load(index_file, allow_pickle=False)
                if valid_matrix(cached, len(doc_ids), model.embedding_dim):
                    return doc_ids, cached
        except (OSError, ValueError, EOFError):
            pass

    if matrix is None:
        _, matrix = build_index(model, corpus, config["batch_size"])
    if not valid_matrix(matrix, len(doc_ids), model.embedding_dim):
        raise ValueError("Invalid index shape, dtype, values or L2 norms")

    with NamedTemporaryFile(dir=folder, suffix=".npy", delete=False) as file:
        temporary = Path(file.name)
        try:
            np.save(file, matrix, allow_pickle=False)
            file.close()
            # Keep metadata absent while publishing the new matrix and row order.
            metadata.unlink(missing_ok=True)
            temporary.replace(index_file)
            write_json(folder / info["doc_ids"], doc_ids)
            write_json(metadata, info)
        finally:
            temporary.unlink(missing_ok=True)
    return doc_ids, matrix


def valid_matrix(matrix, size, dim):
    return (
        matrix.shape == (size, dim) and matrix.dtype == np.float32
        and np.isfinite(matrix).all()
        and np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
    )


def search(vector, doc_ids, matrix, k=10):
    if k < 1:
        raise ValueError("k must be positive")
    scores = matrix @ vector
    top = np.argsort(-scores, kind="stable")[:k]
    return {doc_ids[i]: float(scores[i]) for i in top}


def retrieve(model, queries, doc_ids, matrix, k=10, batch_size=32):
    query_ids = sorted(queries)
    vectors = encode(model, [query_text(queries[qid]) for qid in query_ids], batch_size=batch_size)
    if not valid_matrix(vectors, len(query_ids), model.embedding_dim):
        raise ValueError("Invalid search query embeddings")
    return {qid: search(vector, doc_ids, matrix, k) for qid, vector in zip(query_ids, vectors, strict=True)}


def evaluate(qrels, results, k=10):
    if not qrels or qrels.keys() != results.keys() or k < 1:
        raise ValueError("Evaluation requires a result for each query and a positive cutoff")
    # Use strictly descending ranks so BEIR keeps our document order even at equal cosine scores.
    ranked = {qid: {doc_id: -rank for rank, doc_id in enumerate(hits)}
              for qid, hits in results.items()}
    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(qrels, ranked, [k], ignore_identical_ids=False)
    mrr = EvaluateRetrieval.evaluate_custom(qrels, ranked, [k], metric="mrr")
    return {
        f"recall_at_{k}": recall[f"Recall@{k}"],
        f"ndcg_at_{k}": ndcg[f"NDCG@{k}"],
        f"mrr_at_{k}": mrr[f"MRR@{k}"],
    }
