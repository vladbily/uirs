"""Оценка косинусного сходства на тестовом разбиении STS Benchmark."""

import json

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr

from src.config.settings import Settings
from src.models.embedding import encode
from src.utils.files import file_hashes, write_text


def load_sts(data_dir=Settings.DATA_DIR):
    """Загружает локальное или скачивает зафиксированное разбиение STS Benchmark."""
    path = data_dir / f"sts_test_{Settings.STS_REVISION}.jsonl"
    if not path.exists():
        dataset = load_dataset(Settings.STS_ID, revision=Settings.STS_REVISION, split=Settings.TEST_SPLIT)
        write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dataset))
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) != Settings.STS_TEST_COUNT or any(row["split"] != Settings.TEST_SPLIT for row in rows):
        raise ValueError(f"Некорректное тестовое разбиение STS Benchmark: {path}")
    dataset = {key: [row[key] for row in rows] for key in ("sentence1", "sentence2", "score")}
    return dataset, {
        "id": Settings.STS_ID,
        "revision": Settings.STS_REVISION,
        "split": Settings.TEST_SPLIT,
        "version": file_hashes(data_dir, [path.name]),
    }


def evaluate_sts(model, dataset, batch_size=Settings.BATCH_SIZE):
    """Вычисляет корреляцию Спирмена между косинусным сходством и разметкой STS."""
    scores = np.asarray(dataset["score"], dtype=float)
    a = encode(model, list(dataset["sentence1"]), batch_size=batch_size)
    b = encode(model, list(dataset["sentence2"]), batch_size=batch_size)
    if a.shape != b.shape or len(scores) != len(a) or not np.all((0 <= scores) & (scores <= 5)):
        raise ValueError("Некорректные пары предложений или оценки STS.")
    similarity = np.sum(a * b, axis=1)
    result = float(spearmanr(similarity, scores).statistic)
    if not -1 <= result <= 1:
        raise ValueError("Корреляция Спирмена для STS не определена.")
    return result
