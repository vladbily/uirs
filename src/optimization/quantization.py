"""Export PyTorch checkpoints and apply dynamic ONNX INT8 quantization."""

import argparse
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import onnx
from sentence_transformers import SentenceTransformer, export_dynamic_quantized_onnx_model

from src.common import read_config
from src.models.embedding import (
    active_files, check_embeddings, load_model, new_checkpoint, onnx_options,
    source_config, verify_model_info,
)


def export_onnx(source_checkpoint, output_dir, threads=1):
    model = SentenceTransformer(
        str(source_checkpoint), backend="onnx", device="cpu", local_files_only=True,
        model_kwargs=onnx_options(threads) | {"export": True},
    )
    model.save_pretrained(str(output_dir))


def quantize_onnx(fp32_model, output_dir, profile):
    export_dynamic_quantized_onnx_model(
        model=fp32_model, quantization_config=profile, model_name_or_path=str(output_dir),
    )


def is_quantized(graph_path):
    graph = onnx.load(graph_path, load_external_data=False).graph
    return any(tensor.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8)
               for tensor in graph.initializer) and any(
        node.op_type in {"MatMulInteger", "DynamicQuantizeLinear", "QLinearMatMul"} for node in graph.node
    )


def prepare_onnx(config):
    source = source_config(config)
    parent = verify_model_info(source)
    mode = config["precision"]
    if config["backend"] != "onnx" or mode not in {"fp32", "int8"}:
        raise ValueError("Expected an ONNX FP32 or INT8 destination")
    if source["precision"] != "fp32" or source["backend"] != {"fp32": "torch", "int8": "onnx"}[mode]:
        raise ValueError("Export requires PyTorch FP32 and quantization requires ONNX FP32")

    with new_checkpoint(config, parent) as (staged, details):
        checkpoint = Path(staged["checkpoint"])
        start = perf_counter()
        if mode == "fp32":
            export_onnx(source["checkpoint"], checkpoint, config["threads"])
        else:
            # Copy the SentenceTransformer modules and tokenizer, leaving out the FP32 graph.
            ignored = {name.name for name in active_files(source)}
            shutil.copytree(source["checkpoint"], checkpoint,
                            ignore=lambda _, names: ignored.intersection(names))
            quantize_onnx(load_model(source), checkpoint, config["quantization_config"])

        active = checkpoint / config["onnx_file"]
        if not active.is_file():
            raise FileNotFoundError(f"Expected active ONNX graph: {active}")
        if is_quantized(active) != (mode == "int8"):
            raise ValueError(f"Unexpected precision in ONNX graph: {active}")
        if mode == "fp32":
            pytorch_vectors = check_embeddings(load_model(source))
            onnx_vectors = check_embeddings(load_model(staged))
            if not np.allclose(pytorch_vectors, onnx_vectors, atol=1e-4, rtol=1e-3):
                raise ValueError("ONNX FP32 embeddings differ from PyTorch FP32")
        for key in ("params", "num_layers", "ffn_width", "prune_ratio", "prune_criterion",
                    "training_loss", "train_epochs"):
            if key in parent:
                details[key] = parent[key]
        details["preparation_sec"] = perf_counter() - start
        if mode == "int8":
            details["quantization"] = config["quantization_config"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    prepare_onnx(config)
    print(config["checkpoint"])


if __name__ == "__main__":
    main()
