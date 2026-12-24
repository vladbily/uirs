"""Сбор завершённых прогонов, сравнение моделей и построение графиков."""

import csv
import json
from io import StringIO

from matplotlib.figure import Figure

from src.config.settings import Settings
from src.experiments.metadata import protocol_entry
from src.experiments.records import comparable, completed_runs
from src.utils.files import read_json, write_json, write_text


def make_row(run, runs):
    """Формирует строку сводки и рассчитывает отклонения от сопоставимых контрольных моделей."""
    config, model, timing = (run[key] for key in ("config", "model", "measurements"))
    row = config | model | timing | run["metrics"] | {
        "run_id": run["run_id"],
        "parent_checkpoint": model["config"]["source_checkpoint"],
        "device": Settings.DEVICE,
    }
    baseline = next(
        (candidate for candidate in reversed(runs)
         if candidate["config"]["model_id"] == Settings.BASELINE_ID and comparable(run, candidate)),
        None,
    )
    if baseline:
        row["ndcg_delta_vs_baseline"] = baseline["metrics"]["ndcg_at_10"] - row["ndcg_at_10"]
        row["compression_vs_baseline"] = baseline["model"]["weight_bytes"] / row["weight_bytes"]
        if "latency_p50_ms" in timing:
            row["speedup_vs_baseline"] = baseline["measurements"]["latency_p50_ms"] / row["latency_p50_ms"]

    if config["precision"] == "int8":
        control = next((candidate for candidate in reversed(runs)
                        if candidate["config"]["model_id"] == model["parent_model_id"]
                        and candidate["model"]["weight_hashes"] == model["parent_weight_hashes"]
                        and comparable(run, candidate)), None)
        if control:
            row["quantization_control"] = control["config"]["model_id"]
            row["ndcg_loss_vs_onnx_fp32"] = control["metrics"]["ndcg_at_10"] - row["ndcg_at_10"]
            row["compression_vs_onnx_fp32"] = control["model"]["weight_bytes"] / row["weight_bytes"]
            if "latency_p50_ms" in timing:
                row["speedup_vs_onnx_fp32"] = control["measurements"]["latency_p50_ms"] / row["latency_p50_ms"]
    return {key: row.get(key) for key in Settings.SUMMARY_FIELDS}


def dominates(a, b):
    """Проверяет преимущество модели по задержке и nDCG для отбора Парето-вариантов."""
    a_time, b_time = (row["latency_p50_ms"] for row in (a, b))
    a_quality, b_quality = (row["ndcg_at_10"] for row in (a, b))
    return a_time <= b_time and a_quality >= b_quality and (a_time < b_time or a_quality > b_quality)


def plot_series(rows, folder, max_ndcg_loss=None):
    """Строит графики по выбранным прогонам и записывает сводку Парето-вариантов."""

    def save(fig, name):
        """Сохраняет фигуру в PNG с плотной компоновкой."""
        fig.tight_layout()
        fig.savefig(folder / f"{name}.png", dpi=150)

    folder.mkdir(parents=True, exist_ok=True)
    timed = [row for row in rows if row["latency_p50_ms"] is not None]
    pareto = [row for row in timed if not any(dominates(other, row) for other in timed)]
    if timed:
        fig = Figure(figsize=(8, 5))
        ax = fig.subplots()
        for row in timed:
            x, y = row["latency_p50_ms"], row["ndcg_at_10"]
            ax.scatter(x, y, color="tab:blue" if row in pareto else "0.55")
            ax.annotate(row["model_id"], (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8)
        ax.set(xlabel="Задержка p50 (мс)", ylabel="nDCG@10")
        save(fig, "quality_latency")

    pruning = [row for row in rows if row["model_id"] in {"P1", "P2", "P3", "P4", "P5", "P6"}]
    if pruning:
        fig = Figure(figsize=(9, 4))
        axes = fig.subplots(1, 2)
        for criterion, criterion_label in (("magnitude", "По весам"), ("activation", "По активациям")):
            series = sorted((row for row in pruning if row["prune_criterion"] == criterion),
                            key=lambda row: row["prune_ratio"])
            if series:
                x = [100 * row["prune_ratio"] for row in series]
                for ax, metric, label in zip(axes, ("ndcg_at_10", "recall_at_10"), ("nDCG@10", "Recall@10")):
                    ax.plot(x, [row[metric] for row in series], marker="o", label=criterion_label)
                    ax.set(xlabel="Удалено нейронов FFN (%)", ylabel=label)
                    ax.legend()
        save(fig, "pruning_quality")

    fig = Figure()
    ax = fig.subplots()
    for ids, label in (
        ((Settings.BASELINE_ID, "D1", "D2", "D3"), "Исходная BGE"),
        (("D4", "D5", "D6", "D7"), "AdaptiveLayerLoss"),
    ):
        series = sorted((row for row in rows if row["model_id"] in ids), key=lambda row: row["num_layers"])
        if len(series) > 1:
            depths = [row["num_layers"] for row in series]
            qualities = [row["ndcg_at_10"] for row in series]
            ax.plot(depths, qualities, "o-", label=label)
    if ax.lines:
        ax.set(xlabel="Блоки трансформера", ylabel="nDCG@10", xticks=[4, 6, 8, 12])
        ax.legend()
        save(fig, "depth_quality")

    for keys, labels, name in (
        (("weight_bytes", "peak_rss_mib"), ("Активные веса (МиБ)", "Пиковая RSS (МиБ)"), "resources"),
        (("docs_per_sec",), ("Документов в секунду",), "throughput"),
        (("sts_spearman",), ("Корреляция Спирмена (STS)",), "sts"),
    ):
        fig = Figure(figsize=(max(7, len(rows) * 0.48), 3 * len(keys)))
        axes = fig.subplots(len(keys), 1, squeeze=False)
        has_data = False
        for ax, key, label in zip(axes[:, 0], keys, labels, strict=True):
            values = [(row["model_id"], row[key]) for row in rows if row[key] is not None]
            if values:
                ids, scores = zip(*values)
                if key == "weight_bytes":
                    scores = [score / 1024**2 for score in scores]
                ax.bar(ids, scores)
                has_data = True
            ax.set_ylabel(label)
            ax.tick_params(axis="x", labelrotation=45)
        if has_data:
            save(fig, name)

    summary = {"plot_runs": [row["run_id"] for row in rows],
               "pareto_models": [row["model_id"] for row in pareto]}
    if rows:
        summary["max_quality"] = max(rows, key=lambda row: row["ndcg_at_10"])["model_id"]
    if max_ndcg_loss is not None:
        eligible = [row for row in timed if row["ndcg_delta_vs_baseline"] is not None
                    and row["ndcg_delta_vs_baseline"] <= max_ndcg_loss]
        if eligible:
            summary["fastest_within_loss"] = min(eligible, key=lambda row: row["latency_p50_ms"])["model_id"]
            summary["smallest_within_loss"] = min(eligible, key=lambda row: row["weight_bytes"])["model_id"]
    write_json(folder / "summary.json", summary)


def collect_results(split, results=Settings.RESULTS_DIR):
    """Сохраняет общую таблицу прогонов и строит графики для выбранного разбиения."""
    runs = completed_runs(results)
    if not runs:
        raise ValueError(f"В каталоге {results / Settings.RUNS_DIRNAME} нет завершённых прогонов.")
    rows = [make_row(run, runs) for run in runs]
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=Settings.SUMMARY_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    write_text(results / "metrics.csv", output.getvalue())
    write_text(results / "raw_runs.jsonl", "".join(json.dumps(run, ensure_ascii=False) + "\n" for run in runs))

    pool = [run for run in runs if run["config"]["split"] == split]
    loss = None
    if split == Settings.TEST_SPLIT:
        protocol = read_json(results / Settings.FINAL_PROTOCOL_FILENAME)
        loss = protocol["max_ndcg_loss"]
        pool = [
            run for run in pool
            if run["git"] == protocol["git"]
            and run["data"]["sts"] == protocol["sts"]
            and protocol_entry(run["config"], run["model"]) == protocol["models"].get(run["config"]["model_id"])
        ]
    controls = [run for run in pool if run["config"]["model_id"] == Settings.BASELINE_ID]
    if controls:
        control = max(controls, key=lambda run: ("latency_p50_ms" in run["measurements"], run["started_utc"]))
        chosen = {run["config"]["model_id"]: run for run in pool if comparable(run, control)}
        plot_runs = list(chosen.values())
        plot_series([make_row(run, plot_runs) for run in plot_runs], results / "plots" / split, loss)
    return rows
