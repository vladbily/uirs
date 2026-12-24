"""Small helpers shared by the experiment modules."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


def read_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return {
        "split": "validation", "seed": 42, "threads": 1,
        "batch_size": 32, "max_length": 512, "embedding_dim": 384,
    } | config


def read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def write_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(value)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def file_hashes(directory, names):
    hashes = {}
    for name in sorted(names):
        with (directory / name).open("rb") as file:
            hashes[str(name)] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def query_text(text):
    text = text.strip()
    prefix = QUERY_PREFIX.rstrip()
    while text.startswith(prefix):
        text = text[len(prefix):].lstrip()
    if not text:
        raise ValueError("The search query is empty")
    return QUERY_PREFIX + text
