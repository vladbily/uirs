"""Keep a fixed prefix of the BERT encoder blocks."""

import argparse
from time import perf_counter

from torch import nn

from src.common import read_config
from src.models.embedding import bert_encoder, load_model, new_checkpoint, source_config, verify_model_info


def truncate_layers(model, depth):
    encoder = bert_encoder(model)
    blocks = encoder.encoder.layer
    if not isinstance(depth, int) or not 1 <= depth <= len(blocks):
        raise ValueError(f"Invalid BERT depth: {depth}")
    encoder.encoder.layer = nn.ModuleList(blocks[:depth])
    encoder.config.num_hidden_layers = depth
    return model


def prepare_depth(config):
    source = source_config(config)
    parent = verify_model_info(source)
    model = load_model(source)
    depth = config["num_layers"]
    if depth >= parent["num_layers"]:
        raise ValueError("The depth variant must remove at least one layer")
    start = perf_counter()
    truncate_layers(model, depth)
    with new_checkpoint(config, parent) as (staged, details):
        model.save_pretrained(staged["checkpoint"])
        details.update(num_layers=depth, preparation_sec=perf_counter() - start)
        for key in ("training_loss", "train_epochs", "prune_ratio", "prune_criterion"):
            if key in parent:
                details[key] = parent[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    prepare_depth(config)
    print(config["checkpoint"])


if __name__ == "__main__":
    main()
