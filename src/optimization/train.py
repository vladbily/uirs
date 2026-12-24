"""Ранжирующее и адаптивное дообучение эмбеддинг-моделей на SciFact."""

import hashlib
import json
from time import perf_counter

from datasets import Dataset
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
from sentence_transformers.base.sampler import BatchSamplers

from src.config.settings import Settings
from src.data.dataset import prepare_train_pairs
from src.models.embedding import load_model, new_checkpoint, source_config, torch_structure, verify_model_info


def filter_pairs(rows):
    """Исключает повторяющиеся тексты и конфликтующие положительные документы из обучающих пар."""
    selected = []
    selected_ids, known_positives, texts = set(), set(), set()
    for row in rows:
        pair_texts = {row["anchor"], row["positive"]}
        positives = set(row["positive_ids"])
        if (row["positive_id"] in known_positives or positives & selected_ids
                or pair_texts & texts or len(pair_texts) != 2):
            continue
        selected.append(row)
        selected_ids.add(row["positive_id"])
        known_positives.update(positives)
        texts.update(pair_texts)
    return selected


def make_loss(model, training_loss, adaptive_config=None):
    """Создаёт ранжирующую или адаптивную функцию потерь."""
    ranking = losses.MultipleNegativesRankingLoss(model)
    if training_loss == "ranking":
        return ranking
    if training_loss == "adaptive":
        return losses.AdaptiveLayerLoss(model, ranking, **(Settings.ADAPTIVE_DEFAULTS | (adaptive_config or {})))
    raise ValueError(f"Неизвестная функция потерь: {training_loss}")


def train_embedding_model(config, train_dataset):
    """Дообучает модель и сохраняет веса и фактические параметры обучения."""
    source = source_config(config)
    parent = verify_model_info(source)
    if source["backend"] != "torch" or source["precision"] != "fp32":
        raise ValueError("Для дообучения требуется модель PyTorch FP32.")
    model = load_model(source)
    objective = config["training_loss"]
    adaptive = {}
    if objective == "adaptive":
        adaptive = Settings.ADAPTIVE_DEFAULTS | config.get("adaptive_config", {})
    seed = config["seed"]
    with new_checkpoint(config, parent) as (staged, details):
        args = SentenceTransformerTrainingArguments(
            output_dir=staged["checkpoint"],
            num_train_epochs=config["train_epochs"],
            per_device_train_batch_size=config["train_batch_size"],
            learning_rate=config["learning_rate"],
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            seed=seed, data_seed=seed,
            use_cpu=config.get("train_device", Settings.DEVICE) == Settings.DEVICE,
            fp16=False, bf16=False, logging_steps=Settings.TRAIN_LOGGING_STEPS,
            save_strategy="no", report_to="none",
            dataloader_pin_memory=False,
        )
        trainer = SentenceTransformerTrainer(
            model=model, args=args, train_dataset=train_dataset,
            loss=make_loss(model, objective, adaptive),
        )
        start = perf_counter()
        training = trainer.train()
        elapsed = perf_counter() - start
        model.save_pretrained(staged["checkpoint"])
        details.update(torch_structure(model), training_loss=objective, train_epochs=config["train_epochs"],
                       training_sec=elapsed, training_steps=training.global_step,
                       training_device=str(args.device), adaptive_config=adaptive,
                       train_pairs_used=len(train_dataset),
                       train_pairs_sha256=hashlib.sha256(
                           json.dumps(train_dataset.to_dict(), sort_keys=True).encode()
                       ).hexdigest())
        if "train_pairs_total" in config:
            details["train_pairs_total"] = config["train_pairs_total"]
        for key in ("prune_ratio", "prune_criterion"):
            if key in parent:
                details[key] = parent[key]


def prepare_training(config):
    """Готовит обучающие пары SciFact и запускает дообучение."""
    pairs = prepare_train_pairs()
    selected = filter_pairs(pairs)
    if len(selected) < 2:
        raise ValueError("Для ранжирующей функции потерь нужны хотя бы две неконфликтующие обучающие пары.")
    dataset = Dataset.from_list([{key: row[key] for key in ("anchor", "positive")} for row in selected])
    train_embedding_model(config | {"train_pairs_total": len(pairs)}, dataset)

