"""Загрузка, векторизация и проверка моделей SentenceTransformer."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling

from src.config.settings import Settings
from src.utils.files import file_hashes, read_json, write_json


def configure_threads(threads):
    """Настраивает число потоков вычислений PyTorch."""
    if threads < 1:
        raise ValueError("Число потоков должно быть положительным.")
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != Settings.INTER_OP_THREADS:
        torch.set_num_interop_threads(Settings.INTER_OP_THREADS)


def onnx_options(threads):
    """Готовит параметры сессии ONNX Runtime для CPU."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = Settings.INTER_OP_THREADS
    return {"provider": Settings.ONNX_PROVIDER, "session_options": options}


def load_model(config):
    """Загружает локальную модель и проверяет её бэкенд, пулинг и размерность эмбеддингов."""
    checkpoint = Path(config["checkpoint"])
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Сначала подготовьте модель: {checkpoint}")
    threads = config.get("threads", Settings.THREADS)
    configure_threads(threads)
    backend = config["backend"]
    options = {}
    if backend == "onnx":
        active = (checkpoint / config["onnx_file"]).resolve()
        if not active.is_relative_to(checkpoint.resolve()) or not active.is_file():
            raise FileNotFoundError(f"Некорректный путь к активному файлу ONNX: {active}")
        options = onnx_options(threads) | {"file_name": config["onnx_file"], "export": False}
    elif backend != "torch":
        raise ValueError(f"Неизвестный бэкенд модели: {backend}")

    model = SentenceTransformer(
        str(checkpoint), device=Settings.DEVICE, backend=backend, model_kwargs=options, local_files_only=True,
    )
    model.max_seq_length = config.get("max_length", Settings.MAX_LENGTH)
    model.eval()
    pooling = [module for module in model if isinstance(module, Pooling)]
    if len(pooling) != 1 or pooling[0].pooling_mode != "cls":
        raise ValueError(f"Для модели требуется CLS-пулинг: {checkpoint}")
    model.embedding_dim = config.get("embedding_dim", Settings.EMBEDDING_DIM)
    if model.get_embedding_dimension() != model.embedding_dim:
        raise ValueError(f"Ожидалась размерность эмбеддингов {model.embedding_dim}: {checkpoint}")
    if backend == "onnx":
        runtime = model[0].auto_model
        if runtime.path.resolve() != active or runtime.providers != [Settings.ONNX_PROVIDER]:
            raise ValueError(f"Неожиданный файл модели ONNX или провайдер: {runtime.path}, {runtime.providers}")
    return model


def encode(model, texts, batch_size=Settings.BATCH_SIZE):
    """Кодирует тексты в матрицу L2-нормализованных векторов NumPy типа float32."""
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Для векторизации нужны непустые тексты.")
    if batch_size < 1:
        raise ValueError("Размер батча должен быть положительным.")
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
        prompt="", show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def check_embeddings(model):
    """Проверяет форму, конечность значений и L2-нормы векторов на контрольных текстах."""
    texts = list(Settings.SMOKE_TEXTS)
    vectors = encode(model, texts, batch_size=len(texts))
    if not valid_matrix(vectors, len(texts), model.embedding_dim):
        raise ValueError("Некорректная форма, значения или L2-нормы эмбеддингов.")
    return vectors


def valid_matrix(matrix, size, dim):
    """Проверяет форму, тип, конечность и единичные нормы векторов."""
    return (
        isinstance(matrix, np.ndarray) and matrix.shape == (size, dim) and matrix.dtype == np.float32
        and np.isfinite(matrix).all()
        and np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=Settings.EMBEDDING_NORM_ATOL)
    )


def count_parameters(model):
    """Подсчитывает число параметров модели."""
    return sum(parameter.numel() for parameter in model.parameters())


def bert_encoder(model):
    """Возвращает энкодер BERT из модели PyTorch."""
    encoder = model[0].auto_model
    if model.backend != "torch" or encoder.config.model_type != "bert":
        raise ValueError("Для этой операции требуется модель BERT в формате PyTorch.")
    return encoder


def torch_structure(model):
    """Проверяет фактическую структуру BERT и возвращает её параметры."""
    encoder = bert_encoder(model)
    blocks = encoder.encoder.layer
    width = encoder.config.intermediate_size
    if len(blocks) != encoder.config.num_hidden_layers or any(
        block.intermediate.dense.out_features != width or block.output.dense.in_features != width
        for block in blocks
    ):
        raise ValueError("Конфигурация BERT не соответствует фактическим размерам слоёв.")
    return {"params": count_parameters(model), "num_layers": len(blocks), "ffn_width": width}


def active_files(config):
    """Определяет файлы активных весов PyTorch или графа ONNX."""
    checkpoint = Path(config["checkpoint"])
    if config["backend"] == "onnx":
        graph_file = Path(config["onnx_file"])
        graph = onnx.load(checkpoint / graph_file, load_external_data=False)
        files = {graph_file}
        for tensor in graph.graph.initializer:
            for entry in tensor.external_data:
                if entry.key == "location":
                    files.add(graph_file.parent / entry.value)
        return files

    files = set()
    for module in read_json(checkpoint / "modules.json"):
        folder = checkpoint / module["path"]
        for name in ("model.safetensors", "pytorch_model.bin"):
            if (folder / name).is_file():
                files.add((folder / name).relative_to(checkpoint))
                break
            index = folder / f"{name}.index.json"
            if index.is_file():
                shards = read_json(index)["weight_map"].values()
                files.update((folder / shard).relative_to(checkpoint) for shard in shards)
                break
    if not files:
        raise FileNotFoundError(f"Активные файлы весов не найдены: {checkpoint}")
    return files


def read_model_info(checkpoint):
    """Читает метаданные из каталога артефакта модели."""
    return read_json(Path(checkpoint).parent / Settings.MODEL_INFO_FILENAME)


def model_identity(config):
    """Вычисляет размер и хеши весов и файлов, влияющих на векторизацию."""
    checkpoint = Path(config["checkpoint"])
    weights = active_files(config)
    return {
        "weight_hashes": file_hashes(checkpoint, weights),
        "weight_bytes": sum((checkpoint / name).stat().st_size for name in weights),
        "encoding_files": file_hashes(checkpoint, [
            path.relative_to(checkpoint) for path in checkpoint.rglob("*")
            if path.is_file() and path.suffix in {".json", ".txt", ".model"}
        ]),
    }


def verify_model_info(config):
    """Сверяет активные файлы и параметры модели с сохранёнными метаданными."""
    checkpoint = config["checkpoint"]
    info = read_model_info(checkpoint)
    identity = model_identity(config)
    if info["model_id"] != config["model_id"] or any(info[key] != value for key, value in identity.items()):
        raise ValueError(f"ID модели, файлы весов или файлы векторизации отличаются от метаданных: {checkpoint}")
    if any(info["config"].get(key) != config.get(key) for key in ("backend", "precision", "onnx_file")):
        raise ValueError(f"Бэкенд, точность или активный файл отличаются от метаданных: {checkpoint}")
    return info


def source_config(config):
    """Собирает конфигурацию родительской модели с параметрами текущего запуска."""
    checkpoint = Path(config["source_checkpoint"])
    parent = read_model_info(checkpoint)
    return parent["config"] | {
        "checkpoint": str(checkpoint),
        "max_length": config["max_length"],
        "threads": config["threads"],
    }


@contextmanager
def new_checkpoint(config, parent=None):
    """Подготавливает временный каталог и публикует модель после проверки повторной загрузки."""
    checkpoint = Path(config["checkpoint"])
    artifact = checkpoint.parent
    if checkpoint.resolve() == Path(config["source_checkpoint"]).resolve() or artifact.exists():
        raise FileExistsError(f"Укажите новый ID модели и путь сохранения: {checkpoint}")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=artifact.parent) as temp:
        staging = Path(temp) / artifact.name
        staging.mkdir()
        staged = config | {"checkpoint": str(staging / checkpoint.name)}
        details = {}
        yield staged, details
        reloaded = load_model(staged)
        check_embeddings(reloaded)
        if config["backend"] == "torch":
            actual = torch_structure(reloaded)
            if any(key in details and details[key] != value for key, value in actual.items()):
                raise ValueError("Структура BERT после повторной загрузки отличается от сохранённой.")
            details.update(actual)
        write_json(staging / Settings.MODEL_INFO_FILENAME, {
            "model_id": config["model_id"],
            "parent_model_id": parent["model_id"] if parent else None,
            "parent_weight_hashes": parent["weight_hashes"] if parent else None,
            "revision": parent["revision"] if parent else config["revision"],
            "config": config,
            **details,
            **model_identity(staged),
        })
        staging.rename(artifact)


def prepare_baseline(config):
    """Скачивает зафиксированную ревизию BGE и сохраняет базовую модель PyTorch FP32."""
    if not config.get("revision") or config["backend"] != "torch" or config["precision"] != "fp32":
        raise ValueError("Для базовой модели PyTorch FP32 нужно указать точную ревизию весов.")
    configure_threads(config["threads"])
    source = snapshot_download(
        config["source_checkpoint"], revision=config["revision"],
        allow_patterns=Settings.BGE_DOWNLOAD_PATTERNS,
    )
    model = SentenceTransformer(source, device=Settings.DEVICE, local_files_only=True)
    model.max_seq_length = config["max_length"]
    with new_checkpoint(config) as (staged, _):
        model.save_pretrained(staged["checkpoint"])

