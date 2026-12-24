"""Prepare and measure the validation series in roadmap order."""

import argparse
from pathlib import Path
import subprocess
import sys

import yaml

from src.common import read_config, read_json, write_json, write_text
from src.experiments.plot_results import collect_results, comparable, completed_runs
from src.experiments.run_experiment import git_version

CONFIGS = Path("configs")
RESULTS = Path("results")


def command(module, *flags):
    subprocess.run([sys.executable, "-m", module, *map(str, flags)], check=True)


def measure(name, preparation, *, quality_only=False):
    from src.models.embedding import verify_model_info

    path = CONFIGS / f"{name}.yaml"
    config = read_config(path)
    if not Path(config["checkpoint"]).exists():
        command(preparation, "--config", path)
    info = verify_model_info(config)
    source = git_version()["source_sha256"]
    for run in reversed(completed_runs()):
        if (run["config"] == config and run["model"]["weight_hashes"] == info["weight_hashes"]
                and run["model"]["encoding_files"] == info["encoding_files"]
                and run["git"].get("source_sha256") == source
                and (quality_only or ("latency_p50_ms" in run["measurements"] and run["data"]["sts"]))):
            return run

    flags = ["--quality-only"] if quality_only else ["--sts"]
    print(f"{config['model_id']}: starting SciFact validation", flush=True)
    command("src.experiments.run_experiment", "--config", path, *flags)
    collect_results("validation")
    return next(run for run in reversed(completed_runs()) if run["config"] == config)


def choose(control, candidates, max_loss):
    if not candidates or not all(comparable(run, control) for run in candidates):
        raise ValueError("Validation selection requires comparable CPU measurements for all candidates")
    eligible = [
        run for run in candidates
        if control["metrics"]["ndcg_at_10"] - run["metrics"]["ndcg_at_10"] <= max_loss + 1e-12
        and run["measurements"]["latency_p50_ms"] < control["measurements"]["latency_p50_ms"]
    ]
    if eligible:
        return min(eligible, key=lambda run: (
            run["measurements"]["latency_p50_ms"], -run["metrics"]["ndcg_at_10"],
            -run["metrics"]["recall_at_10"], run["model"]["weight_bytes"], run["measurements"]["peak_rss_mib"],
        )), "lowest p50 among faster models within the validation nDCG loss threshold"

    return max(candidates, key=lambda run: (
        run["metrics"]["ndcg_at_10"], run["metrics"]["recall_at_10"],
        -run["measurements"]["latency_p50_ms"], -run["model"]["weight_bytes"],
        -run["measurements"]["peak_rss_mib"],
    )), "highest validation nDCG because no candidate met both the quality and speed targets"


def record_selection(name, control, candidates, choice, reason, max_loss):
    path = RESULTS / "validation_selection.json"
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
    config = read_config(CONFIGS / f"{template}.yaml") | {
        "model_id": model_id,
        "source_checkpoint": parent["config"]["checkpoint"],
        "checkpoint": f"artifacts/{model_id}/model",
    } | changes
    path = CONFIGS / f"{name}.yaml"
    if path.exists() and read_config(path) != config:
        raise ValueError(f"{path} records a different selection. Use a new model ID for a different variant.")
    if not path.exists():
        write_text(path, yaml.safe_dump(config, sort_keys=False))


def validation_series(through, max_loss):
    base = measure("baseline", "src.models.embedding", quality_only=through == 1)
    if through >= 2:
        measure("onnx_fp32", "src.optimization.quantization")
    if through >= 3:
        measure("int8", "src.optimization.quantization")
    if through >= 4:
        magnitude = [measure(name, "src.optimization.pruning")
                     for name in ("pruning", "pruning_10", "pruning_50")]
    if through >= 5:
        pruned = magnitude + [measure(f"pruning_activation_{n}", "src.optimization.pruning")
                              for n in (10, 25, 50)]
        parent, reason = choose(base, pruned, max_loss)
        record_selection("P7", base, pruned, parent, reason, max_loss)
        selected_config("pruning_recovery", "train", "P7", parent)
        ordinary = measure("train", "src.optimization.train")
        recovered = measure("pruning_recovery", "src.optimization.train")
    if through >= 6:
        for name in ("depth_8", "depth", "depth_4"):
            measure(name, "src.optimization.depth")
        measure("adaptive_depth", "src.optimization.train")
        adaptive = [measure(f"depth_adaptive_{n}", "src.optimization.depth") for n in (8, 6, 4)]
        depth, reason = choose(base, adaptive, max_loss)
        record_selection("D8", base, adaptive, depth, reason, max_loss)
        selected_config("depth_ranking", "depth", "D8", ordinary, num_layers=depth["model"]["num_layers"])
        measure("depth_ranking", "src.optimization.depth")
    if through >= 7:
        candidates = pruned + [recovered]
        parent, reason = choose(base, candidates, max_loss)
        record_selection("C1", base, candidates, parent, reason, max_loss)
        selected_config("combined_pruning_onnx", "onnx_fp32", "C1a", parent)
        control = measure("combined_pruning_onnx", "src.optimization.quantization")
        selected_config("combined_pruning_int8", "int8", "C1b", control)
        measure("combined_pruning_int8", "src.optimization.quantization")
        record_selection("C2-depth", base, adaptive, depth, "same validation depth as D8", max_loss)
        pruning = parent["model"]
        selected_config("combined_depth_pruning", "pruning", "C2-before", depth,
                        prune_ratio=pruning["prune_ratio"], prune_criterion=pruning["prune_criterion"])
        before = measure("combined_depth_pruning", "src.optimization.pruning")
        selected_config("combined_depth_recovery", "train", "C2", before)
        measure("combined_depth_recovery", "src.optimization.train")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=range(1, 8), default=7)
    parser.add_argument("--max-ndcg-loss", type=float, default=0.02)
    args = parser.parse_args()
    if not 0 <= args.max_ndcg_loss <= 1:
        parser.error("--max-ndcg-loss must be between 0 and 1")
    validation_series(args.through, args.max_ndcg_loss)


if __name__ == "__main__":
    main()
