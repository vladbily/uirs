"""Load, encode and verify the project’s SentenceTransformer checkpoints."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling
import torch

from src.common import file_hashes, read_config, read_json, write_json

SMOKE_TEXTS = ["A clinical trial compared two treatments.", "Trees store carbon."]
BGE_FILES = ["*.json", "vocab.txt", "model.safetensors", "1_Pooling/*"]


def configure_threads(threads):
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def onnx_options(threads):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return {"provider": "CPUExecutionProvider", "session_options": options}


def load_model(config):
    checkpoint = Path(config["checkpoint"])
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Prepare the model first: {checkpoint}")
    threads = config.get("threads", 1)
    configure_threads(threads)
    backend = config["backend"]
    options = {}
    if backend == "onnx":
        active = (checkpoint / config["onnx_file"]).resolve()
        if not active.is_relative_to(checkpoint.resolve()) or not active.is_file():
            raise FileNotFoundError(f"Invalid active ONNX file: {active}")
        options = onnx_options(threads) | {"file_name": config["onnx_file"], "export": False}
    elif backend != "torch":
        raise ValueError(f"Unknown model backend: {backend}")

    model = SentenceTransformer(str(checkpoint), device="cpu", backend=backend, model_kwargs=options,
                                local_files_only=True)
    model.max_seq_length = config.get("max_length", 512)
    model.eval()
    pooling = [module for module in model if isinstance(module, Pooling)]
    if len(pooling) != 1 or pooling[0].pooling_mode != "cls":
        raise ValueError(f"Expected CLS pooling: {checkpoint}")
    model.embedding_dim = config.get("embedding_dim", 384)
    if model.get_embedding_dimension() != model.embedding_dim:
        raise ValueError(f"Expected embedding dimension {model.embedding_dim}: {checkpoint}")
    if backend == "onnx":
        runtime = model[0].auto_model
        if runtime.path.resolve() != active or runtime.providers != ["CPUExecutionProvider"]:
            raise ValueError(f"Unexpected ONNX model or provider: {runtime.path}, {runtime.providers}")
    return model


def encode(model, texts, batch_size=32):
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Encoding requires nonempty texts")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
        prompt="", show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def check_embeddings(model):
    vectors = encode(model, SMOKE_TEXTS, batch_size=2)
    if (vectors.shape != (len(SMOKE_TEXTS), model.embedding_dim)
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid embedding shape, values or L2 norms")
    return vectors


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def bert_encoder(model):
    encoder = model[0].auto_model
    if model.backend != "torch" or encoder.config.model_type != "bert":
        raise ValueError("This operation requires a PyTorch BERT checkpoint")
    return encoder


def torch_structure(model):
    encoder = bert_encoder(model)
    blocks = encoder.encoder.layer
    width = encoder.config.intermediate_size
    if len(blocks) != encoder.config.num_hidden_layers or any(
        block.intermediate.dense.out_features != width or block.output.dense.in_features != width
        for block in blocks
    ):
        raise ValueError("BERT config does not match the actual layer dimensions")
    return {"params": count_parameters(model), "num_layers": len(blocks), "ffn_width": width}


def active_files(config):
    checkpoint = Path(config["checkpoint"])
    if config["backend"] == "onnx":
        import onnx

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
        raise FileNotFoundError(f"No active weights found: {checkpoint}")
    return files


def read_model_info(checkpoint):
    return read_json(Path(checkpoint).parent / "model_info.json")


def model_identity(config):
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
    info = read_model_info(config["checkpoint"])
    identity = model_identity(config)
    if info["model_id"] != config["model_id"] or any(info[key] != value for key, value in identity.items()):
        raise ValueError(f"Checkpoint identity changed: {config['checkpoint']}")
    if any(info["config"].get(key) != config.get(key) for key in ("backend", "precision", "onnx_file")):
        raise ValueError(f"Checkpoint backend, precision or active file differs: {config['checkpoint']}")
    return info


def source_config(config):
    checkpoint = Path(config["source_checkpoint"])
    parent = read_model_info(checkpoint)
    return parent["config"] | {
        "checkpoint": str(checkpoint),
        "max_length": config["max_length"],
        "threads": config["threads"],
    }


@contextmanager
def new_checkpoint(config, parent=None):
    checkpoint = Path(config["checkpoint"])
    artifact = checkpoint.parent
    if checkpoint.resolve() == Path(config["source_checkpoint"]).resolve() or artifact.exists():
        raise FileExistsError(f"Choose a new model ID and checkpoint: {checkpoint}")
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
                raise ValueError("Reloaded BERT structure differs from the saved model")
            details.update(actual)
        write_json(staging / "model_info.json", {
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
    from huggingface_hub import snapshot_download

    if not config.get("revision") or config["backend"] != "torch" or config["precision"] != "fp32":
        raise ValueError("The PyTorch FP32 baseline needs a pinned checkpoint revision")
    configure_threads(config["threads"])
    source = snapshot_download(
        config["source_checkpoint"], revision=config["revision"],
        allow_patterns=BGE_FILES,
    )
    model = SentenceTransformer(source, device="cpu", local_files_only=True)
    model.max_seq_length = config["max_length"]
    with new_checkpoint(config) as (staged, _):
        model.save_pretrained(staged["checkpoint"])


def main():
    parser = argparse.ArgumentParser(description="Prepare the pinned PyTorch baseline")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    prepare_baseline(config)
    print(config["checkpoint"])


if __name__ == "__main__":
    main()
