"""SciFact preparation, fixed query splits and training pairs."""

import argparse
import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from beir import util
from beir.datasets.data_loader import GenericDataLoader

from src.common import file_hashes, query_text, read_json, write_json, write_text

DATA = Path("data")
SCIFACT = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
FILES = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")
SPLITS = ("train", "validation", "test")


def document_text(doc):
    return " ".join((doc.get("title") or "", doc.get("text") or "")).strip()


def download_scifact(destination):
    try:
        return Path(util.download_and_unzip(SCIFACT, str(destination)))
    except (OSError, ValueError, BadZipFile):
        from datasets import load_dataset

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
    loader = GenericDataLoader(data_folder=str(data_dir / "scifact"))
    corpus, train, train_qrels = loader.load("train")
    # BEIR filters its query dictionary after loading a split.
    loader.queries, loader.qrels = {}, {}
    _, test, test_qrels = loader.load("test")
    counts = (len(corpus), len(train), len(test))
    if counts != (5183, 809, 300):
        raise ValueError(f"Unexpected SciFact document/train/test counts: {counts}")
    for doc_id, doc in corpus.items():
        if not document_text(doc):
            raise ValueError(f"Empty SciFact document: {doc_id}")
    for queries, qrels in ((train, train_qrels), (test, test_qrels)):
        for qid, labels in qrels.items():
            if not queries[qid].strip() or labels.keys() - corpus.keys():
                raise ValueError(f"Invalid SciFact query or document IDs: {qid}")
    return corpus, train, train_qrels, test, test_qrels


def split_train_ids(query_ids, seed=42):
    ids = sorted(query_ids)
    random.Random(seed).shuffle(ids)
    count = round(len(ids) * 0.2)
    return sorted(ids[count:]), sorted(ids[:count])


def prepare_splits(data_dir=DATA):
    root = data_dir / "scifact"
    if not all((root / name).is_file() for name in FILES):
        if root.exists():
            raise ValueError(f"Incomplete SciFact dataset: {root}")
        data_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=data_dir) as temporary:
            download_scifact(Path(temporary)).rename(root)

    _, _, train_qrels, test, _ = read_scifact(data_dir)
    positive_ids = [qid for qid, labels in train_qrels.items() if any(rel > 0 for rel in labels.values())]
    train, validation = split_train_ids(positive_ids)
    expected = {
        "seed": 42,
        "version": file_hashes(root, FILES),
        "train": train,
        "validation": validation,
        "test": sorted(test),
    }
    groups = [set(expected[split]) for split in SPLITS]
    if not all(groups) or any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("SciFact query splits must be nonempty and disjoint")
    path = data_dir / "splits.json"
    if path.exists():
        saved = read_json(path)
        if saved != expected:
            raise ValueError(f"Saved splits do not match SciFact files or seed: {path}")
        return saved
    write_json(path, expected)
    return expected


def load_scifact(split, data_dir=DATA, *, splits=None):
    if split not in SPLITS:
        raise ValueError(f"Unknown SciFact split: {split}")
    if splits is None:
        splits = prepare_splits(data_dir)
    corpus, train, train_qrels, test, test_qrels = read_scifact(data_dir)
    queries, qrels = (test, test_qrels) if split == "test" else (train, train_qrels)
    ids = splits[split]
    return corpus, {qid: queries[qid] for qid in ids}, {qid: qrels[qid] for qid in ids}


def make_train_pairs(corpus, queries, qrels):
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


def prepare_train_pairs(data_dir=DATA):
    rows = make_train_pairs(*load_scifact("train", data_dir))
    if not rows:
        raise ValueError("No SciFact training pairs")
    write_text(data_dir / "train_pairs.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pairs", action="store_true")
    args = parser.parse_args()
    splits = prepare_splits()
    print({split: len(splits[split]) for split in SPLITS})
    if args.train_pairs:
        print(f"Training pairs: {len(prepare_train_pairs())}")


if __name__ == "__main__":
    main()
