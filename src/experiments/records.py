"""Чтение и проверка сопоставимости завершённых прогонов."""

from src.config.settings import Settings
from src.utils.files import read_json


def completed_runs(results=Settings.RESULTS_DIR):
    """Возвращает завершённые прогоны с сохранённой выдачей в порядке времени запуска."""
    runs = []
    for path in sorted((results / Settings.RUNS_DIRNAME).glob(f"*/{Settings.RUN_FILENAME}")):
        run = read_json(path)
        if run.get("status") == "complete" and (path.parent / Settings.RETRIEVAL_FILENAME).is_file():
            runs.append(run)
    return sorted(runs, key=lambda run: run["started_utc"])


def comparable(run, other):
    """Проверяет сопоставимость прогонов по коду, данным, окружению и схеме замеров."""
    if run["git"].get("source_sha256") != other["git"].get("source_sha256"):
        return False
    for key in ("split", "seed", "threads", "batch_size", "max_length", "embedding_dim"):
        if run["config"][key] != other["config"][key]:
            return False
    for key in ("scifact", "query_ids"):
        if run["data"][key] != other["data"][key]:
            return False
    for key in ("arch", "cpu", "os", "ram_bytes", "hostname", "python", "packages", "thread_env"):
        if run["environment"][key] != other["environment"][key]:
            return False
    if (run["environment"].get("power") or {}).get("plugged_in") != (
        other["environment"].get("power") or {}
    ).get("plugged_in"):
        return False

    timing = run["measurements"]
    control = other["measurements"]
    for key in ("latency_warmup", "latency_batch_size", "rss_interval_sec"):
        if timing.get(key) != control.get(key):
            return False
    return all(
        len(timing.get(key, [])) == len(control.get(key, []))
        for key in ("latency_samples_ms", "corpus_samples_sec")
    )
