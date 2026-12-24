"""Подготовка SciFact, фиксированных разбиений и обучающих пар."""

import csv
import json
import random
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from beir import util
from beir.datasets.data_loader import GenericDataLoader
from datasets import load_dataset

from src.config.settings import Settings
from src.retrieval.query import query_text
from src.utils.files import file_hashes, read_json, write_json, write_text


def document_text(doc):
    """Объединяет заголовок и основной текст документа для векторизации."""
    return " ".join((doc.get("title") or "", doc.get("text") or "")).strip()


def download_scifact(destination):
    """Скачивает SciFact из BEIR с резервной загрузкой через Hugging Face."""
    try:
        return Path(util.download_and_unzip(Settings.SCIFACT_URL, str(destination)))
    except (OSError, ValueError, BadZipFile):
        root = destination / "scifact"
        (root / "qrels").mkdir(parents=True, exist_ok=True)
        for subset in ("corpus", "queries"):
            rows = load_dataset("BeIR/scifact", subset, split=subset)
            rows.to_json(str(root / f"{subset}.jsonl"))
        for split in ("train", "test"):
            rows = load_dataset("BeIR/scifact-qrels", split=split)
            with (root / "qrels" / f"{split}.tsv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file, delimiter="\t")
                writer.writerow(("query-id", "corpus-id", "score"))
                writer.writerows((row["query-id"], row["corpus-id"], row["score"]) for row in rows)
        return root


def read_scifact(data_dir):
    """Загружает и проверяет корпус, запросы и оценки релевантности SciFact."""
    loader = GenericDataLoader(data_folder=str(data_dir / "scifact"))
    corpus, train, train_qrels = loader.load("train")
    # BEIR оставляет в словаре только запросы последнего загруженного разбиения.
    loader.queries, loader.qrels = {}, {}
    _, test, test_qrels = loader.load("test")
    counts = (len(corpus), len(train), len(test))
    if counts != Settings.SCIFACT_COUNTS:
        raise ValueError(f"Неожиданное число документов и запросов train/test в SciFact: {counts}")
    for doc_id, doc in corpus.items():
        if not document_text(doc):
            raise ValueError(f"Пустой документ SciFact: {doc_id}")
    for queries, qrels in ((train, train_qrels), (test, test_qrels)):
        for qid, labels in qrels.items():
            if not queries[qid].strip() or labels.keys() - corpus.keys():
                raise ValueError(f"Пустой запрос SciFact или неизвестные ID его документов: {qid}")
    return corpus, train, train_qrels, test, test_qrels


def split_train_ids(query_ids, seed=Settings.SEED):
    """Делит идентификаторы обучающих запросов на train и validation по заданному seed."""
    ids = sorted(query_ids)
    random.Random(seed).shuffle(ids)
    count = round(len(ids) * Settings.SCIFACT_VALIDATION_FRACTION)
    return sorted(ids[count:]), sorted(ids[:count])


def prepare_splits(data_dir=Settings.DATA_DIR):
    """Создаёт или проверяет фиксированные разбиения запросов SciFact."""
    root = data_dir / "scifact"
    if not all((root / name).is_file() for name in Settings.SCIFACT_FILES):
        if root.exists():
            raise ValueError(f"Неполный набор файлов SciFact: {root}")
        data_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=data_dir) as temporary:
            download_scifact(Path(temporary)).rename(root)

    _, _, train_qrels, test, _ = read_scifact(data_dir)
    positive_ids = [qid for qid, labels in train_qrels.items() if any(rel > 0 for rel in labels.values())]
    train, validation = split_train_ids(positive_ids)
    expected = {
        "seed": Settings.SEED,
        "version": file_hashes(root, Settings.SCIFACT_FILES),
        "train": train,
        "validation": validation,
        "test": sorted(test),
    }
    groups = [set(expected[split]) for split in Settings.SCIFACT_SPLITS]
    if not all(groups) or any(left & right for left, right in combinations(groups, 2)):
        raise ValueError("Разбиения запросов SciFact должны быть непустыми и непересекающимися.")
    path = data_dir / "splits.json"
    if path.exists():
        saved = read_json(path)
        if saved != expected:
            raise ValueError(f"Сохранённые разбиения не соответствуют файлам SciFact или seed: {path}")
        return saved
    write_json(path, expected)
    return expected


def load_scifact(split, data_dir=Settings.DATA_DIR, *, splits=None):
    """Возвращает общий корпус и запросы с оценками релевантности для выбранного разбиения."""
    if split not in Settings.SCIFACT_SPLITS:
        raise ValueError(f"Неизвестное разбиение SciFact: {split}")
    if splits is None:
        splits = prepare_splits(data_dir)
    corpus, train, train_qrels, test, test_qrels = read_scifact(data_dir)
    queries, qrels = (test, test_qrels) if split == "test" else (train, train_qrels)
    ids = splits[split]
    return corpus, {qid: queries[qid] for qid in ids}, {qid: qrels[qid] for qid in ids}


def make_train_pairs(corpus, queries, qrels):
    """Формирует пары из запроса и первого релевантного документа по порядку ID."""
    rows = []
    for qid in sorted(queries):
        positives = sorted(doc_id for doc_id, score in qrels[qid].items() if score > 0)
        if positives:
            rows.append({
                "query_id": qid,
                "positive_id": positives[0],
                "positive_ids": positives,
                "anchor": query_text(queries[qid]),
                "positive": document_text(corpus[positives[0]]),
            })
    return rows


def prepare_train_pairs(data_dir=Settings.DATA_DIR, *, splits=None):
    """Формирует и сохраняет обучающие пары из разбиения train."""
    rows = make_train_pairs(*load_scifact("train", data_dir, splits=splits))
    if not rows:
        raise ValueError("В SciFact нет обучающих пар.")
    write_text(data_dir / "train_pairs.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    return rows