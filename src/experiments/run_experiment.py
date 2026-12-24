"""Evaluate one prepared checkpoint in a fresh process."""

import argparse
import hashlib
from datetime import datetime, timezone
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from uuid import uuid4

import psutil

from src.common import file_hashes, query_text, read_config, read_json, write_json

RESULTS = Path("results")
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "TOKENIZERS_PARALLELISM")


def git_version():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    source_status = git("status", "--porcelain", "--untracked-files=all", "--",
                        "src", "configs", "pyproject.toml", "uv.lock", ".python-version")
    sources = [*Path("src").rglob("*.py"), Path("uv.lock"), Path("pyproject.toml"), Path(".python-version")]
    digest = hashlib.sha256(repr(file_hashes(Path("."), sources)).encode()).hexdigest()
    return {"commit": git("rev-parse", "HEAD"), "source_dirty": bool(source_status), "source_sha256": digest}


def cpu_name():
    if platform.system() == "Darwin":
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                text=True, capture_output=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return platform.processor()


def environment(model):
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
        "thread_env": {key: os.environ.get(key) for key in THREAD_ENV},
        "runtime_threads": runtime_threads,
        "provider": "CPUExecutionProvider" if model.backend == "onnx" else None,
    }


def protocol_entry(config, model_info):
    return {"config": config | {"split": "test"}, "weights": model_info["weight_hashes"],
            "encoding_files": model_info["encoding_files"], "revision": model_info["revision"]}


def check_protocol(config, model_info, splits, code, with_sts, quality_only):
    path = RESULTS / "final_protocol.json"
    if not path.is_file():
        raise ValueError(f"Freeze the final protocol before evaluating test: {path}")
    protocol = read_json(path)
    if (protocol["git"] != code or code["source_dirty"]
            or protocol["data_version"] != splits["version"]
            or protocol["models"].get(config["model_id"]) != protocol_entry(config, model_info)
            or not with_sts or quality_only):
        raise ValueError("This test run does not match the frozen final protocol")
    return protocol


def run_experiment(config, *, quality_only=False, with_sts=False):
    for key in THREAD_ENV:
        os.environ.setdefault(key, "false" if key == "TOKENIZERS_PARALLELISM" else str(config["threads"]))

    from src.data.dataset import document_text, load_scifact, prepare_splits
    from src.evaluation.benchmark import PeakRSS, benchmark_corpus, benchmark_latency
    from src.models.embedding import check_embeddings, load_model, verify_model_info
    from src.retrieval.search import evaluate, load_index, retrieve

    split = config["split"]
    code = git_version()
    splits = prepare_splits()
    info = verify_model_info(config)
    protocol = None
    if split == "test":
        protocol = check_protocol(config, info, splits, code, with_sts, quality_only)
    elif split != "validation":
        raise ValueError("Experiments support validation and frozen test runs")

    sts_version = None
    if with_sts:
        from src.evaluation.sts import evaluate_sts, load_sts

        sts_data, sts_version = load_sts()
        if protocol is not None and protocol["sts"] != sts_version:
            raise ValueError("STS dataset differs from the frozen final protocol")

    corpus, queries, qrels = load_scifact(split, splits=splits)
    doc_ids = sorted(corpus)
    query_ids = sorted(queries)
    doc_texts = [document_text(corpus[doc_id]) for doc_id in doc_ids]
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
    doc_ids, matrix = load_index(model, corpus, config, info, splits["version"]["corpus.jsonl"], matrix)
    index_sec = perf_counter() - start
    start = perf_counter()
    results = retrieve(model, queries, doc_ids, matrix, batch_size=config["batch_size"])
    retrieval_sec = perf_counter() - start
    metrics = evaluate(qrels, results)
    if with_sts:
        metrics["sts_spearman"] = evaluate_sts(model, sts_data, config["batch_size"])

    folder = RESULTS / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "retrieval.json", results)
    write_json(folder / "run.json", {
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--sts", action="store_true")
    parser.add_argument("--quality-only", action="store_true")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.split:
        config["split"] = args.split
    folder, metrics = run_experiment(config, quality_only=args.quality_only, with_sts=args.sts)
    print(folder, metrics)


if __name__ == "__main__":
    main()
