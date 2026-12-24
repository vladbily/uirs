"""Подготовка моделей и валидационные замеры по порядку фаз."""

from pathlib import Path

import yaml

from src.config.settings import Settings, read_config
from src.experiments.metadata import git_version
from src.experiments.plot_results import collect_results
from src.experiments.records import comparable, completed_runs
from src.experiments.run_experiment import evaluate_in_subprocess
from src.models.embedding import verify_model_info
from src.utils.files import read_json, write_json, write_text


def measure(name, preparation, *, quality_only=False):
    """Подготавливает модель и возвращает подходящий сохранённый или новый валидационный прогон."""
    path = Settings.CONFIGS_DIR / f"{name}.yaml"
    config = read_config(path)
    if not Path(config["checkpoint"]).exists():
        preparation(config)
        print(config["checkpoint"])
    info = verify_model_info(config)
    source = git_version()["source_sha256"]

    def matching_runs():
        for run in reversed(completed_runs()):
            if (run["config"] == config and run["model"]["weight_hashes"] == info["weight_hashes"]
                    and run["model"]["encoding_files"] == info["encoding_files"]
                    and run["git"].get("source_sha256") == source
                    and (quality_only or ("latency_p50_ms" in run["measurements"] and run["data"]["sts"]))):
                yield run

    saved = next(matching_runs(), None)
    if saved is not None:
        return saved
    print(f"{config['model_id']}: запуск оценки на validation SciFact", flush=True)
    evaluate_in_subprocess(path, "--quality-only" if quality_only else "--sts")
    collect_results(Settings.VALIDATION_SPLIT)
    return next(matching_runs())


def choose(control, candidates, max_loss):
    """Выбирает модель по скорости в пределах допустимой потери качества или по максимальному nDCG."""
    if not candidates or not all(comparable(run, control) for run in candidates):
        raise ValueError("Для выбора модели нужны сопоставимые замеры CPU по всем кандидатам.")
    tolerated_loss = max_loss + Settings.NDCG_LOSS_TOLERANCE
    eligible = [
        run for run in candidates
        if control["metrics"]["ndcg_at_10"] - run["metrics"]["ndcg_at_10"] <= tolerated_loss
        and run["measurements"]["latency_p50_ms"] < control["measurements"]["latency_p50_ms"]
    ]
    if eligible:
        choice = min(eligible, key=lambda run: (
            run["measurements"]["latency_p50_ms"], -run["metrics"]["ndcg_at_10"],
            -run["metrics"]["recall_at_10"], run["model"]["weight_bytes"], run["measurements"]["peak_rss_mib"],
        ))
        return choice, "Наименьшая задержка p50 среди более быстрых моделей в пределах порога потери nDCG."

    choice = max(candidates, key=lambda run: (
        run["metrics"]["ndcg_at_10"], run["metrics"]["recall_at_10"],
        -run["measurements"]["latency_p50_ms"], -run["model"]["weight_bytes"],
        -run["measurements"]["peak_rss_mib"],
    ))
    return choice, "Максимальный nDCG, поскольку ни один кандидат не прошёл одновременно по скорости и качеству."


def record_selection(name, control, candidates, choice, reason, max_loss):
    """Сохраняет идентификаторы прогонов и обоснование выбора модели."""
    path = Settings.RESULTS_DIR / Settings.VALIDATION_SELECTION_FILENAME
    records = read_json(path) if path.exists() else {}
    records[name] = {
        "baseline_run": control["run_id"],
        "candidates": [run["run_id"] for run in candidates],
        "selected_model": choice["config"]["model_id"],
        "selected_run": choice["run_id"],
        "reason": reason,
        "max_ndcg_loss": max_loss,
    }
    write_json(path, records)


def selected_config(name, template, model_id, parent, **changes):
    """Создаёт YAML для производной модели или сверяет его с существующим."""
    config = read_config(Settings.CONFIGS_DIR / f"{template}.yaml") | {
        "model_id": model_id,
        "source_checkpoint": parent["config"]["checkpoint"],
        "checkpoint": str(Settings.ARTIFACTS_DIR / model_id / "model"),
    } | changes
    path = Settings.CONFIGS_DIR / f"{name}.yaml"
    if path.exists():
        if read_config(path) != config:
            raise ValueError(f"В {path} уже сохранён другой вариант. Для нового варианта укажите новый ID модели.")
    else:
        write_text(path, yaml.safe_dump(config, sort_keys=False))


def validation_series(through, max_loss):
    """Запускает валидационную серию до заданной фазы включительно."""
    from src.models.embedding import prepare_baseline

    base = measure("baseline", prepare_baseline, quality_only=through == 1)
    if through < 2:
        return

    from src.optimization.quantization import prepare_onnx

    measure("onnx_fp32", prepare_onnx)
    if through < 3:
        return
    measure("int8", prepare_onnx)
    if through < 4:
        return

    from src.optimization.pruning import prepare_pruned

    pruned = [measure(name, prepare_pruned) for name in ("pruning", "pruning_10", "pruning_50")]
    if through < 5:
        return

    from src.optimization.train import prepare_training

    pruned += [measure(f"pruning_activation_{n}", prepare_pruned) for n in (10, 25, 50)]
    parent, reason = choose(base, pruned, max_loss)
    record_selection("P7", base, pruned, parent, reason, max_loss)
    selected_config("pruning_recovery", "train", "P7", parent)
    ordinary = measure("train", prepare_training)
    recovered = measure("pruning_recovery", prepare_training)
    if through < 6:
        return

    from src.optimization.depth import prepare_depth

    for name in ("depth_8", "depth", "depth_4"):
        measure(name, prepare_depth)
    measure("adaptive_depth", prepare_training)
    adaptive = [measure(f"depth_adaptive_{n}", prepare_depth) for n in (8, 6, 4)]
    depth, reason = choose(base, adaptive, max_loss)
    record_selection("D8", base, adaptive, depth, reason, max_loss)
    selected_config("depth_ranking", "depth", "D8", ordinary, num_layers=depth["model"]["num_layers"])
    measure("depth_ranking", prepare_depth)
    if through < 7:
        return

    candidates = pruned + [recovered]
    parent, reason = choose(base, candidates, max_loss)
    record_selection("C1", base, candidates, parent, reason, max_loss)
    selected_config("combined_pruning_onnx", "onnx_fp32", "C1a", parent)
    control = measure("combined_pruning_onnx", prepare_onnx)
    selected_config("combined_pruning_int8", "int8", "C1b", control)
    measure("combined_pruning_int8", prepare_onnx)
    record_selection("C2-depth", base, adaptive, depth,
                     "На validation выбрана та же глубина, что и у D8.", max_loss)
    pruning = parent["model"]
    selected_config("combined_depth_pruning", "pruning", "C2-before", depth,
                    prune_ratio=pruning["prune_ratio"], prune_criterion=pruning["prune_criterion"])
    before = measure("combined_depth_pruning", prepare_pruned)
    selected_config("combined_depth_recovery", "train", "C2", before)
    measure("combined_depth_recovery", prepare_training)

