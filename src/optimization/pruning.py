"""Структурный прунинг нейронов FFN по весам или активациям."""

import hashlib
import json
import random
from contextlib import ExitStack
from time import perf_counter

import torch
from transformers.pytorch_utils import prune_linear_layer

from src.config.settings import Settings
from src.data.dataset import prepare_train_pairs
from src.models.embedding import bert_encoder, load_model, new_checkpoint, source_config, verify_model_info


def magnitude_scores(block):
    """Оценивает важность каждого нейрона FFN по среднему модулю его весов."""
    return block.intermediate.dense.weight.detach().abs().mean(dim=1)


def collect_activation_scores(model, texts, batch_size=Settings.ACTIVATION_BATCH_SIZE):
    """Усредняет модули активаций нейронов FFN по токенам без заполнителей."""
    if not texts or batch_size < 1:
        raise ValueError("Для оценки активаций нужны тексты и положительный размер батча.")
    encoder = bert_encoder(model)
    model.eval()
    sums = {
        block.intermediate: torch.zeros(block.intermediate.dense.out_features, dtype=torch.float64)
        for block in encoder.encoder.layer
    }
    mask = None
    token_count = 0

    def accumulate(module, _inputs, output):
        sums[module].add_(output[mask].abs().sum(dim=0, dtype=torch.float64).cpu())

    with ExitStack() as hooks, torch.inference_mode():
        for module in sums:
            handle = module.register_forward_hook(accumulate)
            hooks.callback(handle.remove)
        for offset in range(0, len(texts), batch_size):
            features = model[0].preprocess(texts[offset:offset + batch_size])
            mask = features["attention_mask"].bool()
            token_count += int(mask.sum())
            model[0](features)
    if not token_count or any(not torch.isfinite(total).all() for total in sums.values()):
        raise ValueError("Некорректные оценки активаций.")
    return [total / token_count for total in sums.values()]


def prune_ffn(model, ratio, scores_by_layer=None):
    """Удаляет наименее важные нейроны каждого FFN и возвращает фактические параметры прунинга."""
    encoder = bert_encoder(model)
    blocks = encoder.encoder.layer
    width = encoder.config.intermediate_size
    if not 0 < ratio < 1:
        raise ValueError("Доля удаляемых нейронов должна быть строго между нулём и единицей.")
    alignment = Settings.FFN_ALIGNMENT if width > Settings.FFN_ALIGNMENT else 1
    keep = round(width * (1 - ratio) / alignment) * alignment
    if not 0 < keep < width:
        raise ValueError(f"При доле прунинга {ratio} получена недопустимая ширина FFN {keep} из {width}.")

    scores = [magnitude_scores(block) for block in blocks] if scores_by_layer is None else scores_by_layer
    if len(scores) != len(blocks) or any(
        values.shape != (width,) or not torch.isfinite(values).all() for values in scores
    ):
        raise ValueError("Для каждого нейрона каждого слоя нужна одна конечная оценка важности.")
    selected = []
    for block, values in zip(blocks, scores, strict=True):
        indices = torch.argsort(values, descending=True, stable=True)[:keep].sort().values
        block.intermediate.dense = prune_linear_layer(block.intermediate.dense, indices, dim=0)
        block.output.dense = prune_linear_layer(block.output.dense, indices, dim=1)
        selected.append(indices.tolist())
    encoder.config.intermediate_size = keep
    return {"kept_indices": selected, "ffn_width": keep, "prune_ratio": 1 - keep / width}


def prepare_pruned(config):
    """Применяет выбранный критерий прунинга и сохраняет проверенную модель."""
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
        count = config.get("activation_sample_size", Settings.ACTIVATION_SAMPLE_SIZE)
        batch = config.get("activation_batch_size", Settings.ACTIVATION_BATCH_SIZE)
        minimum, maximum = Settings.ACTIVATION_SAMPLE_RANGE
        if not minimum <= count <= maximum or len(texts) < count:
            raise ValueError(f"Для оценки активаций нужно от {minimum} до {maximum} уникальных обучающих текстов.")
        texts = random.Random(seed).sample(texts, count)
        sampling = {"seed": seed, "texts": count, "batch_size": batch,
                    "texts_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest()}
        scores = collect_activation_scores(model, texts, batch)
    elif criterion != "magnitude":
        raise ValueError(f"Неизвестный критерий прунинга: {criterion}")
    outcome = prune_ffn(model, config["prune_ratio"], scores)
    with new_checkpoint(config, parent) as (staged, details):
        model.save_pretrained(staged["checkpoint"])
        details.update(outcome, prune_criterion=criterion, activation_sampling=sampling,
                       preparation_sec=perf_counter() - start)
        for key in ("training_loss", "train_epochs"):
            if key in parent:
                details[key] = parent[key]

