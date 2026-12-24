"""Evaluate cosine similarity against the official STS Benchmark test split."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.common import file_hashes, write_text
from src.models.embedding import encode

STS_ID = "mteb/stsbenchmark-sts"
STS_REVISION = "96943a16ea6a35129e253c659081cb59daf81b30"


def load_sts(data_dir=Path("data")):
    path = data_dir / f"sts_test_{STS_REVISION}.jsonl"
    if not path.exists():
        from datasets import load_dataset

        dataset = load_dataset(STS_ID, revision=STS_REVISION, split="test")
        write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dataset))
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) != 1379 or any(row["split"] != "test" for row in rows):
        raise ValueError(f"Unexpected STS test split: {path}")
    dataset = {key: [row[key] for row in rows] for key in ("sentence1", "sentence2", "score")}
    return dataset, {"id": STS_ID, "revision": STS_REVISION, "split": "test",
                     "version": file_hashes(data_dir, [path.name])}


def evaluate_sts(model, dataset, batch_size=32):
    scores = np.asarray(dataset["score"], dtype=float)
    a = encode(model, list(dataset["sentence1"]), batch_size=batch_size)
    b = encode(model, list(dataset["sentence2"]), batch_size=batch_size)
    if a.shape != b.shape or len(scores) != len(a) or not np.all((0 <= scores) & (scores <= 5)):
        raise ValueError("Invalid STS pairs or scores")
    similarity = np.sum(a * b, axis=1)
    result = float(spearmanr(similarity, scores).statistic)
    if not -1 <= result <= 1:
        raise ValueError("STS Spearman is undefined")
    return result


def main():
    parser = argparse.ArgumentParser(description="Cache the official STS test split")
    parser.parse_args()
    dataset, version = load_sts()
    print(f"{version['id']} {version['revision']}: {len(dataset['score'])} pairs")


if __name__ == "__main__":
    main()
