"""Physically prune BERT FFN neurons by weight magnitude or token activations."""

import argparse
import hashlib
import json
import random
from time import perf_counter

import torch
from transformers.pytorch_utils import prune_linear_layer

from src.common import read_config
from src.data.dataset import prepare_train_pairs
from src.models.embedding import bert_encoder, load_model, new_checkpoint, source_config, verify_model_info


def magnitude_scores(block):
    return block.intermediate.dense.weight.detach().abs().mean(dim=1)


def collect_activation_scores(model, texts, batch_size=16):
    if not texts or batch_size < 1:
        raise ValueError("Activation scoring requires texts and a positive batch size")
    encoder = bert_encoder(model)
    model.eval()
    blocks = encoder.encoder.layer
    sums = [torch.zeros(block.intermediate.dense.out_features, dtype=torch.float64) for block in blocks]
    mask = None
    token_count = 0

    def accumulate(index):
        def hook(_module, _inputs, output):
            sums[index].add_(output[mask].abs().sum(dim=0, dtype=torch.float64).cpu())
        return hook

    handles = []
    try:
        for index, block in enumerate(blocks):
            handles.append(block.intermediate.register_forward_hook(accumulate(index)))
        with torch.inference_mode():
            for offset in range(0, len(texts), batch_size):
                features = model[0].preprocess(texts[offset:offset + batch_size])
                mask = features["attention_mask"].bool()
                token_count += int(mask.sum())
                model[0](features)
    finally:
        for handle in handles:
            handle.remove()
    if not token_count or any(not torch.isfinite(total).all() for total in sums):
        raise ValueError("Invalid activation scores")
    return [total / token_count for total in sums]


def prune_ffn(model, ratio, scores_by_layer=None):
    encoder = bert_encoder(model)
    blocks = encoder.encoder.layer
    width = encoder.config.intermediate_size
    if not 0 < ratio < 1:
        raise ValueError("The pruning ratio must be between zero and one")
    alignment = 64 if width > 64 else 1
    keep = round(width * (1 - ratio) / alignment) * alignment
    if not 0 < keep < width:
        raise ValueError(f"Pruning ratio {ratio} yields invalid width {keep} from {width}")

    scores = [magnitude_scores(block) for block in blocks] if scores_by_layer is None else scores_by_layer
    if len(scores) != len(blocks) or any(
        values.shape != (width,) or not torch.isfinite(values).all() for values in scores
    ):
        raise ValueError("Expected one finite importance score per neuron and layer")
    selected = []
    for block, values in zip(blocks, scores, strict=True):
        indices = torch.argsort(values, descending=True, stable=True)[:keep].sort().values
        block.intermediate.dense = prune_linear_layer(block.intermediate.dense, indices, dim=0)
        block.output.dense = prune_linear_layer(block.output.dense, indices, dim=1)
        selected.append(indices.tolist())
    encoder.config.intermediate_size = keep
    return {"kept_indices": selected, "ffn_width": keep, "prune_ratio": 1 - keep / width}


def prepare_pruned(config):
    source = source_config(config)
    parent = verify_model_info(source)
    model = load_model(source)
    criterion = config["prune_criterion"]
    start = perf_counter()
    scores = None
    sampling = None
    if criterion == "activation":
        pairs = prepare_train_pairs()
        texts = sorted({row[key] for row in pairs for key in ("anchor", "positive")})
        seed = config["seed"]
        count = config.get("activation_sample_size", 200)
        batch = config.get("activation_batch_size", 16)
        if not 100 <= count <= 300 or len(texts) < count:
            raise ValueError("Activation scoring requires 100–300 unique training texts")
        texts = random.Random(seed).sample(texts, count)
        sampling = {"seed": seed, "texts": count, "batch_size": batch,
                    "texts_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest()}
        scores = collect_activation_scores(model, texts, batch)
    elif criterion != "magnitude":
        raise ValueError(f"Unknown pruning criterion: {criterion}")
    outcome = prune_ffn(model, config["prune_ratio"], scores)
    with new_checkpoint(config, parent) as (staged, details):
        model.save_pretrained(staged["checkpoint"])
        details.update(outcome, prune_criterion=criterion, activation_sampling=sampling,
                       preparation_sec=perf_counter() - start)
        for key in ("training_loss", "train_epochs"):
            if key in parent:
                details[key] = parent[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    prepare_pruned(config)
    print(config["checkpoint"])


if __name__ == "__main__":
    main()
