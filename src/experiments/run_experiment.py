"""Оценка одной подготовленной модели в отдельном процессе."""

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter
from uuid import uuid4

from src.config.settings import Settings
from src.experiments.metadata import git_version, protocol_entry
from src.utils.files import read_json, write_json


def cpu_name():
    """Возвращает название процессора для журнала эксперимента."""
    if platform.system() == "Darwin":
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                text=True, capture_output=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return platform.processor()


def environment(model):
    """Собирает сведения о машине, библиотеках и фактических потоках модели."""
    import psutil
    import torch

    if model.backend == "onnx":
        options = model[0].auto_model.session.get_session_options()
        runtime_threads = {"intra_op": options.intra_op_num_threads, "inter_op": options.inter_op_num_threads}
    else:
        runtime_threads = {"intra_op": torch.get_num_threads(), "inter_op": torch.get_num_interop_threads()}
    battery = psutil.sensors_battery()
    packages = ("torch", "sentence-transformers", "transformers", "beir", "numpy",
                "onnx", "onnxruntime", "optimum-onnx", "datasets", "scipy", "psutil")
    return {
        "os": platform.platform(),
        "cpu": cpu_name(),
        "arch": platform.machine(),
        "ram_bytes": psutil.virtual_memory().total,
        "hostname": platform.node(),
        "power": {"plugged_in": battery.power_plugged, "percent": battery.percent} if battery else None,
        "python": platform.python_version(),
        "packages": {package: version(package) for package in packages},
        "thread_env": {key: os.environ.get(key) for key in Settings.THREAD_ENV},
        "runtime_threads": runtime_threads,
        "provider": Settings.ONNX_PROVIDER if model.backend == "onnx" else None,
    }


def check_protocol(config, model_info, splits, code, with_sts, quality_only):
    """Проверяет соответствие тестового прогона зафиксированному финальному протоколу."""
    path = Settings.RESULTS_DIR / Settings.FINAL_PROTOCOL_FILENAME
    if not path.is_file():
        raise ValueError(f"Перед оценкой на test зафиксируйте финальный протокол: {path}")
    protocol = read_json(path)
    if (protocol["git"] != code or code["source_dirty"]
            or protocol["data_version"] != splits["version"]
            or protocol["models"].get(config["model_id"]) != protocol_entry(config, model_info)
            or not with_sts or quality_only):
        raise ValueError("Тестовый прогон не соответствует зафиксированному финальному протоколу.")
    return protocol


def run_experiment(config, *, quality_only=False, with_sts=False):
    """Оценивает модель и сохраняет метрики, замеры и поисковую выдачу."""
    # Численные библиотеки читают переменные окружения при импорте.
    for key in Settings.THREAD_ENV:
        os.environ.setdefault(key, "false" if key == "TOKENIZERS_PARALLELISM" else str(config["threads"]))

    from src.data.dataset import document_text, load_scifact, prepare_splits
    from src.evaluation.benchmark import PeakRSS, benchmark_corpus, benchmark_latency
    from src.evaluation.sts import evaluate_sts, load_sts
    from src.models.embedding import check_embeddings, load_model, verify_model_info
    from src.retrieval.query import query_text
    from src.retrieval.search import evaluate, load_index, retrieve

    split = config["split"]
    code = git_version()
    splits = prepare_splits()
    info = verify_model_info(config)
    protocol = None
    if split == Settings.TEST_SPLIT:
        protocol = check_protocol(config, info, splits, code, with_sts, quality_only)
    elif split != Settings.VALIDATION_SPLIT:
        raise ValueError("Доступна оценка на validation и на test по зафиксированному протоколу.")

    sts_version = None
    if with_sts:
        sts_data, sts_version = load_sts()
        if protocol is not None and protocol["sts"] != sts_version:
            raise ValueError("Набор STS отличается от версии в финальном протоколе.")

    corpus, queries, qrels = load_scifact(split, splits=splits)
    query_ids = sorted(queries)
    if not quality_only:
        doc_texts = [document_text(corpus[doc_id]) for doc_id in sorted(corpus)]
        query_texts = [query_text(queries[qid]) for qid in query_ids]

    run = datetime.now(timezone.utc)
    run_id = f"{run:%Y%m%dT%H%M%SZ}-{config['model_id']}-{uuid4().hex[:8]}"
    measurements = {}
    matrix = None
    with PeakRSS() as memory:
        start = perf_counter()
        model = load_model(config)
        load_sec = perf_counter() - start
        check_embeddings(model)
        if not quality_only:
            measurements.update(benchmark_latency(model, query_texts))
            throughput, matrix = benchmark_corpus(model, doc_texts, config["batch_size"])
            measurements.update(throughput)
    if not quality_only:
        measurements.update({"peak_rss_mib": memory.peak_bytes / 1024**2, "rss_interval_sec": memory.interval})

    start = perf_counter()
    doc_ids, matrix = load_index(model, corpus, config, info, splits["version"][Settings.SCIFACT_CORPUS], matrix)
    index_sec = perf_counter() - start
    start = perf_counter()
    results = retrieve(model, queries, doc_ids, matrix, batch_size=config["batch_size"])
    retrieval_sec = perf_counter() - start
    metrics = evaluate(qrels, results)
    if with_sts:
        metrics["sts_spearman"] = evaluate_sts(model, sts_data, config["batch_size"])

    folder = Settings.RESULTS_DIR / Settings.RUNS_DIRNAME / run_id
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / Settings.RETRIEVAL_FILENAME, results)
    write_json(folder / Settings.RUN_FILENAME, {
        "run_id": run_id, "started_utc": run.isoformat(), "status": "complete",
        "config": config, "git": code, "environment": environment(model),
        "data": {"scifact": splits["version"], "sts": sts_version, "query_ids": query_ids,
                 "documents": len(doc_ids), "split_seed": splits["seed"]},
        "model": info,
        "measurements": measurements | {"model_load_sec": load_sec, "index_sec": index_sec,
                                         "retrieval_sec": retrieval_sec},
        "metrics": metrics,
    })
    return folder, metrics


def evaluate_in_subprocess(config_path, *flags):
    """Измеряет одну модель в свежем Python-процессе."""
    subprocess.run([sys.executable, "-m", "main", "evaluate", "--config", str(config_path), *flags], check=True)

