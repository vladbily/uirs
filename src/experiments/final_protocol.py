"""Фиксация финального протокола и запуск тестовой серии."""

from src.config.settings import Settings, read_config
from src.data.dataset import prepare_splits
from src.evaluation.sts import load_sts
from src.experiments.metadata import git_version, protocol_entry
from src.experiments.plot_results import collect_results
from src.experiments.records import comparable, completed_runs
from src.experiments.run_experiment import evaluate_in_subprocess
from src.models.embedding import verify_model_info
from src.utils.files import read_json, write_json


def freeze(paths, max_ndcg_loss, approved_by):
    """Фиксирует состав тестовой серии, версии данных и условия замеров."""
    protocol_path = Settings.RESULTS_DIR / Settings.FINAL_PROTOCOL_FILENAME
    if protocol_path.exists():
        raise FileExistsError(f"Финальный протокол уже существует: {protocol_path}")
    if not approved_by.strip() or not 0 <= max_ndcg_loss <= 1:
        raise ValueError("Укажите согласованный порог потери nDCG от 0 до 1 и имя согласовавшего.")
    code = git_version()
    if code["source_dirty"]:
        raise ValueError("Перед фиксацией протокола закоммитьте исходники и конфигурации выбранных моделей.")
    splits = prepare_splits()
    _, sts = load_sts()
    models, validation = {}, {}
    runs = completed_runs()
    for path in paths:
        config = read_config(path)
        model_id = config["model_id"]
        if model_id in models:
            raise ValueError(f"Модель указана в финальном протоколе дважды: {model_id}")
        info = verify_model_info(config)
        models[model_id] = protocol_entry(config, info)
        run = next((run for run in reversed(runs)
                    if run["config"] == config | {"split": Settings.VALIDATION_SPLIT}
                    and run["model"]["weight_hashes"] == info["weight_hashes"]
                    and run["model"]["encoding_files"] == info["encoding_files"]
                    and run["git"].get("source_sha256") == code["source_sha256"]
                    and run["data"]["scifact"] == splits["version"]
                    and "latency_p50_ms" in run["measurements"]), None)
        if run is None:
            raise ValueError(f"Нет завершённого валидационного прогона для {model_id}.")
        validation[model_id] = run
    baseline_id = Settings.BASELINE_ID
    if baseline_id not in models or not all(
        comparable(run, validation[baseline_id]) for run in validation.values()
    ):
        raise ValueError("Для тестовой серии нужны B0 и сопоставимые валидационные замеры.")
    protocol = {
        "models": models, "configs": paths, "git": code, "data_version": splits["version"], "sts": sts,
        "approved_by": approved_by, "max_ndcg_loss": max_ndcg_loss,
        "baseline": baseline_id, "validation_runs": {key: run["run_id"] for key, run in validation.items()},
        "device": Settings.DEVICE,
        "measurements": {
            "warmup": Settings.LATENCY_WARMUP,
            "latency_repeats": Settings.LATENCY_REPEATS,
            "corpus_repeats": Settings.CORPUS_REPEATS,
            "rss_interval_sec": Settings.RSS_INTERVAL,
        },
    }
    write_json(protocol_path, protocol)
    return protocol_path


def evaluate_final():
    """Запускает отсутствующие тестовые прогоны из протокола и собирает сводку."""
    protocol = read_json(Settings.RESULTS_DIR / Settings.FINAL_PROTOCOL_FILENAME)
    runs = completed_runs()
    for path in protocol["configs"]:
        config = read_config(path) | {"split": Settings.TEST_SPLIT}
        entry = protocol_entry(config, verify_model_info(config))
        if (git_version() != protocol["git"] or protocol["models"].get(config["model_id"]) != entry):
            raise ValueError(f"Конфигурация, код или веса отличаются от финального протокола: {path}")
        if not any(run["config"] == config and run["git"] == protocol["git"]
                   and run["data"]["scifact"] == protocol["data_version"]
                   and run["data"]["sts"] == protocol["sts"]
                   and protocol_entry(run["config"], run["model"]) == entry for run in runs):
            evaluate_in_subprocess(path, "--split", Settings.TEST_SPLIT, "--sts")
    print(f"Собрано завершённых прогонов: {len(collect_results(Settings.TEST_SPLIT))}")

