"""Идентификаторы кода и моделей для журналов и финального протокола."""

import hashlib
import subprocess
from pathlib import Path

from src.config.settings import Settings
from src.utils.files import file_hashes


def git_version():
    """Возвращает коммит, признак незакоммиченных изменений и хеш исходников стенда."""

    def git(*args):
        """Выполняет команду Git и возвращает её текстовый вывод."""
        return subprocess.check_output(["git", *args], text=True).strip()

    source_status = git(
        "status", "--porcelain", "--untracked-files=all", "--",
        "main.py", "src", str(Settings.CONFIGS_DIR), "pyproject.toml", "uv.lock", ".python-version",
    )
    sources = [Path(name) for name in ("main.py", "uv.lock", "pyproject.toml", ".python-version")]
    sources.extend(Path("src").rglob("*.py"))
    digest = hashlib.sha256(repr(file_hashes(Path("."), sources)).encode()).hexdigest()
    return {"commit": git("rev-parse", "HEAD"), "source_dirty": bool(source_status), "source_sha256": digest}


def protocol_entry(config, model_info):
    """Формирует запись модели с её тестовой конфигурацией и контрольными суммами файлов."""
    return {
        "config": config | {"split": Settings.TEST_SPLIT},
        "weights": model_info["weight_hashes"],
        "encoding_files": model_info["encoding_files"],
        "revision": model_info["revision"],
    }
