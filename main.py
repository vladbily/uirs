"""Единая точка входа для экспериментов с BGE-small."""

import argparse
import sys
from importlib import import_module

from src.config.settings import Settings, read_config


PREPARATION = {
    "baseline": ("src.models.embedding", "prepare_baseline", "Подготовить базовую модель"),
    "onnx": ("src.optimization.quantization", "prepare_onnx", "Экспортировать или квантовать ONNX"),
    "prune": ("src.optimization.pruning", "prepare_pruned", "Выполнить прунинг FFN"),
    "depth": ("src.optimization.depth", "prepare_depth", "Сократить глубину BERT"),
    "train": ("src.optimization.train", "prepare_training", "Дообучить модель"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("data", help="Подготовить SciFact")
    data.add_argument("--train-pairs", action="store_true", help="Сохранить обучающие пары")
    commands.add_parser("sts", help="Подготовить STS Benchmark")

    for name, (_, _, help_text) in PREPARATION.items():
        commands.add_parser(name, help=help_text, description=help_text).add_argument("--config", required=True)

    evaluate = commands.add_parser("evaluate", help="Оценить одну модель")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--split", choices=Settings.EVALUATION_SPLITS)
    evaluate.add_argument("--sts", action="store_true")
    evaluate.add_argument("--quality-only", action="store_true")

    demo = commands.add_parser("demo", help="Найти документы по одному запросу")
    demo.add_argument("--config", required=True)
    demo.add_argument("--query", required=True)
    demo.add_argument("--k", type=int, default=Settings.TOP_K)
    demo.add_argument("--metrics-split", choices=Settings.EVALUATION_SPLITS)

    series = commands.add_parser("series", help="Запустить валидационную серию")
    series.add_argument("--through", type=int, choices=range(1, Settings.LAST_VALIDATION_PHASE + 1),
                        default=Settings.LAST_VALIDATION_PHASE)
    series.add_argument("--max-ndcg-loss", type=float, default=Settings.MAX_NDCG_LOSS)

    plot = commands.add_parser("plot", help="Собрать таблицу и графики")
    plot.add_argument("--split", choices=Settings.EVALUATION_SPLITS, default=Settings.VALIDATION_SPLIT)

    final = commands.add_parser("final", help="Работать с финальным протоколом")
    actions = final.add_subparsers(dest="action", required=True)
    freeze_parser = actions.add_parser("freeze", help="Зафиксировать протокол")
    freeze_parser.add_argument("--config", action="append", required=True)
    freeze_parser.add_argument("--max-ndcg-loss", type=float, required=True)
    freeze_parser.add_argument("--approved-by", required=True)
    actions.add_parser("evaluate", help="Оценить модели из протокола")

    args = parser.parse_args(argv)
    command = args.command
    if command in PREPARATION:
        module, function, _ = PREPARATION[command]
        config = read_config(args.config)
        getattr(import_module(module), function)(config)
        print(config["checkpoint"])
    elif command == "data":
        from src.data.dataset import prepare_splits, prepare_train_pairs

        splits = prepare_splits()
        print({split: len(splits[split]) for split in Settings.SCIFACT_SPLITS})
        if args.train_pairs:
            print(f"Обучающих пар: {len(prepare_train_pairs(splits=splits))}")
    elif command == "sts":
        from src.evaluation.sts import load_sts

        dataset, version = load_sts()
        print(f"{version['id']} {version['revision']}, число пар: {len(dataset['score'])}")
    elif command == "evaluate":
        from src.experiments.run_experiment import run_experiment

        config = read_config(args.config)
        if args.split:
            config["split"] = args.split
        folder, metrics = run_experiment(config, quality_only=args.quality_only, with_sts=args.sts)
        print(folder, metrics)
    elif command == "demo":
        from src.experiments.demo import show_demo

        show_demo(read_config(args.config), args.query, args.k, args.metrics_split)
    elif command == "series":
        if not 0 <= args.max_ndcg_loss <= 1:
            series.error("Значение --max-ndcg-loss должно быть от 0 до 1.")
        from src.experiments.series import validation_series

        validation_series(args.through, args.max_ndcg_loss)
    elif command == "plot":
        from src.experiments.plot_results import collect_results

        print(f"Собрано завершённых прогонов: {len(collect_results(args.split))}")
    elif command == "final":
        from src.experiments.final_protocol import evaluate_final, freeze

        if args.action == "freeze":
            print(freeze(args.config, args.max_ndcg_loss, args.approved_by))
        else:
            evaluate_final()


if __name__ == "__main__":
    main()
