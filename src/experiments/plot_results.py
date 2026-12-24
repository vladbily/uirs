"""Summarize completed runs, compare matched measurements and plot the quality trade-offs."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from src.common import read_json, write_json, write_text

FIELDS = (
    "run_id", "model_id", "parent_checkpoint", "split", "seed", "backend", "device",
    "threads", "batch_size", "max_length", "num_layers", "ffn_width", "prune_ratio",
    "prune_criterion", "quantization", "training_loss", "train_epochs", "params",
    "weight_bytes", "peak_rss_mib", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms",
    "corpus_sec", "docs_per_sec", "recall_at_10", "ndcg_at_10", "mrr_at_10", "sts_spearman",
    "speedup_vs_baseline", "ndcg_delta_vs_baseline", "compression_vs_baseline",
    "quantization_control", "speedup_vs_onnx_fp32", "ndcg_loss_vs_onnx_fp32", "compression_vs_onnx_fp32",
)


def completed_runs(results=Path("results")):
    runs = []
    for path in sorted((results / "runs").glob("*/run.json")):
        run = read_json(path)
        if run.get("status") == "complete" and (path.parent / "retrieval.json").is_file():
            runs.append(run)
    return sorted(runs, key=lambda run: run["started_utc"])


def comparable(run, other):
    if run["git"].get("source_sha256") != other["git"].get("source_sha256"):
        return False
    for key in ("split", "seed", "threads", "batch_size", "max_length", "embedding_dim"):
        if run["config"][key] != other["config"][key]:
            return False
    for key in ("scifact", "query_ids"):
        if run["data"][key] != other["data"][key]:
            return False
    for key in ("arch", "cpu", "os", "ram_bytes", "hostname", "python", "packages", "thread_env"):
        if run["environment"][key] != other["environment"][key]:
            return False
    if (run["environment"].get("power") or {}).get("plugged_in") != (
        other["environment"].get("power") or {}
    ).get("plugged_in"):
        return False

    timing = run["measurements"]
    control = other["measurements"]
    for key in ("latency_warmup", "latency_batch_size", "rss_interval_sec"):
        if timing.get(key) != control.get(key):
            return False
    return all(len(timing.get(key, [])) == len(control.get(key, []))
               for key in ("latency_samples_ms", "corpus_samples_sec"))


def make_row(run, runs):
    config, model, timing = (run[key] for key in ("config", "model", "measurements"))
    row = config | model | timing | run["metrics"] | {
        "run_id": run["run_id"], "parent_checkpoint": model["config"]["source_checkpoint"], "device": "cpu",
    }
    baseline = next((candidate for candidate in reversed(runs)
                     if candidate["config"]["model_id"] == "B0" and comparable(run, candidate)), None)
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
    return {key: row.get(key) for key in FIELDS}


def dominates(a, b):
    a_time, b_time = (row["latency_p50_ms"] for row in (a, b))
    a_quality, b_quality = (row["ndcg_at_10"] for row in (a, b))
    return a_time <= b_time and a_quality >= b_quality and (a_time < b_time or a_quality > b_quality)


def plot_series(rows, folder, max_ndcg_loss=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / f"{name}.png", dpi=150)
        plt.close(fig)

    folder.mkdir(parents=True, exist_ok=True)
    timed = [row for row in rows if row["latency_p50_ms"] is not None]
    pareto = [row for row in timed if not any(dominates(other, row) for other in timed)]
    if timed:
        fig, ax = plt.subplots(figsize=(8, 5))
        for row in timed:
            x, y = row["latency_p50_ms"], row["ndcg_at_10"]
            ax.scatter(x, y, color="tab:blue" if row in pareto else "0.55")
            ax.annotate(row["model_id"], (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8)
        ax.set(xlabel="Latency p50 (ms)", ylabel="nDCG@10")
        save(fig, "quality_latency")

    pruning = [row for row in rows if row["model_id"] in {"P1", "P2", "P3", "P4", "P5", "P6"}]
    if pruning:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for criterion in ("magnitude", "activation"):
            series = sorted((row for row in pruning if row["prune_criterion"] == criterion),
                            key=lambda row: row["prune_ratio"])
            if series:
                x = [100 * row["prune_ratio"] for row in series]
                for ax, metric, label in zip(axes, ("ndcg_at_10", "recall_at_10"), ("nDCG@10", "Recall@10")):
                    ax.plot(x, [row[metric] for row in series], marker="o", label=criterion)
                    ax.set(xlabel="FFN neurons removed (%)", ylabel=label)
                    ax.legend()
        save(fig, "pruning_quality")

    fig, ax = plt.subplots()
    for ids, label in (("B0 D1 D2 D3", "Original BGE"), ("D4 D5 D6 D7", "AdaptiveLayerLoss")):
        series = sorted((row for row in rows if row["model_id"] in ids.split()), key=lambda row: row["num_layers"])
        if len(series) > 1:
            ax.plot([row["num_layers"] for row in series], [row["ndcg_at_10"] for row in series], "o-", label=label)
    if ax.lines:
        ax.set(xlabel="Transformer blocks", ylabel="nDCG@10", xticks=[4, 6, 8, 12])
        ax.legend()
        save(fig, "depth_quality")
    else:
        plt.close(fig)

    for keys, labels, name in (
        (("weight_bytes", "peak_rss_mib"), ("Active weights (MiB)", "Peak RSS (MiB)"), "resources"),
        (("docs_per_sec",), ("Documents / second",), "throughput"),
        (("sts_spearman",), ("STS Spearman",), "sts"),
    ):
        fig, axes = plt.subplots(len(keys), 1, figsize=(max(7, len(rows) * 0.48), 3 * len(keys)), squeeze=False)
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
        else:
            plt.close(fig)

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


def collect_results(split, results=Path("results")):
    runs = completed_runs(results)
    if not runs:
        raise ValueError(f"No completed runs in {results / 'runs'}")
    rows = [make_row(run, runs) for run in runs]
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    write_text(results / "metrics.csv", output.getvalue())
    write_text(results / "raw_runs.jsonl", "".join(json.dumps(run, ensure_ascii=False) + "\n" for run in runs))

    pool = [run for run in runs if run["config"]["split"] == split]
    loss = None
    if split == "test":
        from src.experiments.run_experiment import protocol_entry

        protocol = read_json(results / "final_protocol.json")
        loss = protocol["max_ndcg_loss"]
        pool = [run for run in pool if run["git"] == protocol["git"] and run["data"]["sts"] == protocol["sts"]
                and protocol_entry(run["config"], run["model"]) == protocol["models"].get(run["config"]["model_id"])]
    controls = [run for run in pool if run["config"]["model_id"] == "B0"]
    if controls:
        control = max(controls, key=lambda run: ("latency_p50_ms" in run["measurements"], run["started_utc"]))
        chosen = {run["config"]["model_id"]: run for run in pool if comparable(run, control)}
        plot_series([make_row(run, list(chosen.values())) for run in chosen.values()], results / "plots" / split, loss)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    print(f"Summarized {len(collect_results(args.split))} completed runs")


if __name__ == "__main__":
    main()
