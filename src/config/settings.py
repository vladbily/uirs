"""Пути и значения по умолчанию для экспериментов."""

from pathlib import Path
from types import MappingProxyType

import yaml


class Settings:
    """Хранит общие настройки, дополняемые YAML-файлом каждой модели."""

    DATA_DIR = Path("data")
    CONFIGS_DIR = Path("configs")
    ARTIFACTS_DIR = Path("artifacts")
    RESULTS_DIR = Path("results")
    RUNS_DIRNAME = "runs"
    RUN_FILENAME = "run.json"
    RETRIEVAL_FILENAME = "retrieval.json"
    MODEL_INFO_FILENAME = "model_info.json"
    FINAL_PROTOCOL_FILENAME = "final_protocol.json"
    VALIDATION_SELECTION_FILENAME = "validation_selection.json"

    # Данные и фиксированные разбиения.
    VALIDATION_SPLIT = "validation"
    TEST_SPLIT = "test"
    EVALUATION_SPLITS = (VALIDATION_SPLIT, TEST_SPLIT)
    SCIFACT_SPLITS = ("train", *EVALUATION_SPLITS)
    SEED = 42
    SCIFACT_VALIDATION_FRACTION = 0.2
    SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
    SCIFACT_CORPUS = "corpus.jsonl"
    SCIFACT_FILES = (SCIFACT_CORPUS, "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")
    SCIFACT_COUNTS = (5183, 809, 300)
    STS_ID = "mteb/stsbenchmark-sts"
    STS_REVISION = "96943a16ea6a35129e253c659081cb59daf81b30"
    STS_TEST_COUNT = 1379

    # Модель, векторизация и поиск.
    BASELINE_ID = "B0"
    DEVICE = "cpu"
    ONNX_PROVIDER = "CPUExecutionProvider"
    THREADS = 1
    INTER_OP_THREADS = 1
    BATCH_SIZE = 32
    MAX_LENGTH = 512
    EMBEDDING_DIM = 384
    EMBEDDING_NORM_ATOL = 1e-5
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
    TOP_K = 10
    BGE_DOWNLOAD_PATTERNS = ("*.json", "vocab.txt", "model.safetensors", "1_Pooling/*")
    SMOKE_TEXTS = ("A clinical trial compared two treatments.", "Trees store carbon.")

    # Замеры и отбор моделей.
    THREAD_ENV = (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        "TOKENIZERS_PARALLELISM",
    )
    LATENCY_BATCH_SIZE = 1
    LATENCY_WARMUP = 30
    LATENCY_REPEATS = 3
    CORPUS_REPEATS = 3
    RSS_INTERVAL = 0.01
    MAX_NDCG_LOSS = 0.02
    NDCG_LOSS_TOLERANCE = 1e-12
    LAST_VALIDATION_PHASE = 7

    # Параметры структурных преобразований и дообучения.
    FFN_ALIGNMENT = 64
    ACTIVATION_SAMPLE_SIZE = 200
    ACTIVATION_SAMPLE_RANGE = (100, 300)
    ACTIVATION_BATCH_SIZE = 16
    ONNX_FP32_ATOL = 1e-4
    ONNX_FP32_RTOL = 1e-3
    TRAIN_LOGGING_STEPS = 10
    ADAPTIVE_DEFAULTS = MappingProxyType({
        "n_layers_per_step": 1,
        "last_layer_weight": 1.0,
        "prior_layers_weight": 1.0,
        "kl_div_weight": 1.0,
        "kl_temperature": 0.3,
        "layer_weighting": "uniform",
    })

    SUMMARY_FIELDS = (
        "run_id", "model_id", "parent_checkpoint", "split", "seed", "backend", "device",
        "threads", "batch_size", "max_length", "num_layers", "ffn_width", "prune_ratio",
        "prune_criterion", "quantization", "training_loss", "train_epochs", "params",
        "weight_bytes", "peak_rss_mib", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms",
        "corpus_sec", "docs_per_sec", "recall_at_10", "ndcg_at_10", "mrr_at_10", "sts_spearman",
        "speedup_vs_baseline", "ndcg_delta_vs_baseline", "compression_vs_baseline",
        "quantization_control", "speedup_vs_onnx_fp32", "ndcg_loss_vs_onnx_fp32", "compression_vs_onnx_fp32",
    )


def read_config(path):
    """Читает YAML конфигурации модели и заполняет пропущенные общие параметры."""
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return {
        "split": Settings.VALIDATION_SPLIT,
        "seed": Settings.SEED,
        "threads": Settings.THREADS,
        "batch_size": Settings.BATCH_SIZE,
        "max_length": Settings.MAX_LENGTH,
        "embedding_dim": Settings.EMBEDDING_DIM,
    } | config
