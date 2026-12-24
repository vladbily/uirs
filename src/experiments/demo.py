"""Search SciFact with a prepared model."""

import argparse
from time import perf_counter

from src.common import query_text, read_config
from src.data.dataset import load_scifact, prepare_splits
from src.experiments.plot_results import completed_runs
from src.models.embedding import encode, load_model, verify_model_info
from src.retrieval.search import load_index, search


def run_demo(config, query, k=10):
    text = query_text(query)
    if k < 1:
        raise ValueError("k must be positive")
    splits = prepare_splits()
    corpus, _, _ = load_scifact("validation", splits=splits)
    info = verify_model_info(config)
    model = load_model(config)
    ids, matrix = load_index(model, corpus, config, info, splits["version"]["corpus.jsonl"])
    start = perf_counter()
    hits = search(encode(model, [text], batch_size=1)[0], ids, matrix, k)
    elapsed = (perf_counter() - start) * 1000
    return [(doc_id, corpus[doc_id]["title"], score) for doc_id, score in hits.items()], elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metrics-split", choices=("validation", "test"))
    args = parser.parse_args()
    try:
        config = read_config(args.config)
        hits, elapsed = run_demo(config, args.query, args.k)
    except ValueError as error:
        parser.error(str(error))
    print(f"Query encoding and search: {elapsed:.2f} ms")
    if args.metrics_split:
        weights = verify_model_info(config)["weight_hashes"]
        measured = next((run for run in reversed(completed_runs())
                         if run["config"] == config | {"split": args.metrics_split}
                         and run["model"]["weight_hashes"] == weights), None)
        if measured:
            values = measured["metrics"]
            print(f"{config['model_id']} {args.metrics_split} ({measured['run_id']})")
            print(f"nDCG@10 {values['ndcg_at_10']:.5f} | Recall@10 {values['recall_at_10']:.5f} "
                  f"| MRR@10 {values['mrr_at_10']:.5f}")
            if "latency_p50_ms" in measured["measurements"]:
                print(f"Benchmark p50: {measured['measurements']['latency_p50_ms']:.2f} ms")
        else:
            print(f"No completed {args.metrics_split} run for this checkpoint.")
    for doc_id, title, score in hits:
        print(f"{score:.6f}\t{doc_id}\t{title}")


if __name__ == "__main__":
    main()
