"""Freeze an approved test series, then run its measurements in separate processes."""

import argparse
from pathlib import Path

from src.common import read_config, read_json, write_json
from src.data.dataset import prepare_splits
from src.evaluation.benchmark import CORPUS_REPEATS, LATENCY_REPEATS, RSS_INTERVAL, WARMUP
from src.evaluation.sts import load_sts
from src.experiments.plot_results import comparable, completed_runs
from src.experiments.run_experiment import RESULTS, git_version, protocol_entry
from src.experiments.series import command
from src.models.embedding import verify_model_info

PROTOCOL = RESULTS / "final_protocol.json"


def freeze(paths, max_ndcg_loss, approved_by):
    if PROTOCOL.exists():
        raise FileExistsError(f"A final protocol already exists: {PROTOCOL}")
    if not approved_by.strip() or not 0 <= max_ndcg_loss <= 1:
        raise ValueError("Provide the approved nDCG loss threshold and approver")
    code = git_version()
    if code["source_dirty"]:
        raise ValueError("Commit the sources and chosen model configurations before freezing the protocol")
    splits = prepare_splits()
    _, sts = load_sts()
    models, validation = {}, {}
    runs = completed_runs()
    for path in paths:
        config = read_config(path)
        model_id = config["model_id"]
        if model_id in models:
            raise ValueError(f"Duplicate model in final protocol: {model_id}")
        info = verify_model_info(config)
        models[model_id] = protocol_entry(config, info)
        run = next((run for run in reversed(runs)
                    if run["config"] == config | {"split": "validation"}
                    and run["model"]["weight_hashes"] == info["weight_hashes"]
                    and run["model"]["encoding_files"] == info["encoding_files"]
                    and run["git"].get("source_sha256") == code["source_sha256"]
                    and run["data"]["scifact"] == splits["version"]
                    and "latency_p50_ms" in run["measurements"]), None)
        if run is None:
            raise ValueError(f"No completed validation benchmark for {model_id}")
        validation[model_id] = run
    if "B0" not in models or not all(comparable(run, validation["B0"]) for run in validation.values()):
        raise ValueError("The test series must have B0 and comparable validation benchmarks")
    protocol = {
        "models": models, "configs": paths, "git": code, "data_version": splits["version"], "sts": sts,
        "approved_by": approved_by, "max_ndcg_loss": max_ndcg_loss,
        "baseline": "B0", "validation_runs": {key: run["run_id"] for key, run in validation.items()},
        "device": "cpu",
        "measurements": {"warmup": WARMUP, "latency_repeats": LATENCY_REPEATS,
                         "corpus_repeats": CORPUS_REPEATS, "rss_interval_sec": RSS_INTERVAL},
    }
    write_json(PROTOCOL, protocol)
    return PROTOCOL


def evaluate_final():
    protocol = read_json(PROTOCOL)
    runs = completed_runs()
    for path in protocol["configs"]:
        config = read_config(path) | {"split": "test"}
        entry = protocol_entry(config, verify_model_info(config))
        if (git_version() != protocol["git"] or protocol["models"].get(config["model_id"]) != entry):
            raise ValueError(f"Config, code or weights differ from the final protocol: {path}")
        if not any(run["config"] == config and run["git"] == protocol["git"]
                   and run["data"]["scifact"] == protocol["data_version"]
                   and run["data"]["sts"] == protocol["sts"]
                   and protocol_entry(run["config"], run["model"]) == entry for run in runs):
            command("src.experiments.run_experiment", "--config", Path(path), "--split", "test", "--sts")
    command("src.experiments.plot_results", "--split", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parsers = parser.add_subparsers(dest="action", required=True)
    prepare = parsers.add_parser("freeze")
    prepare.add_argument("--config", action="append", required=True)
    prepare.add_argument("--max-ndcg-loss", type=float, required=True)
    prepare.add_argument("--approved-by", required=True)
    parsers.add_parser("evaluate")
    args = parser.parse_args()
    if args.action == "freeze":
        print(freeze(args.config, args.max_ndcg_loss, args.approved_by))
    else:
        evaluate_final()


if __name__ == "__main__":
    main()
