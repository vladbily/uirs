"""Чтение, атомарная запись и проверка файлов."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_json(path):
    """Читает JSON-файл в кодировке UTF-8."""
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def write_text(path, value):
    """Атомарно записывает текст в UTF-8 и создаёт родительский каталог при необходимости."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete_on_close=False) as file:
        file.write(value)
        file.close()
        Path(file.name).replace(path)


def write_json(path, value):
    """Атомарно сохраняет объект в форматированный JSON."""
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def file_hashes(directory, names):
    """Вычисляет SHA-256 файлов в порядке их имён."""
    hashes = {}
    for name in sorted(names):
        with (directory / name).open("rb") as file:
            hashes[str(name)] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes
