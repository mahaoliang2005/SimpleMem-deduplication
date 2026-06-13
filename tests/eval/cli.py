import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path so top-level packages (models, config, core, etc.)
# are importable when this script is run directly.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from eval_core.config import EvalConfig
from eval_core.reporter import Reporter
from eval_core.runner import ExperimentRunner


MVP_EXPERIMENTS = [
    "pair_quality",
    "threshold_sweep",
    "cross_window",
    "qa_benchmark",
    "temporal_update",
]


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path, default=Path("./eval_results"))
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--strategy", type=str, default="keep_longer")
    parser.add_argument("--embedding-model", type=str, default=None)


def main(argv=None) -> Any:
    parser = argparse.ArgumentParser(description="SimpleMem Dedup Evaluation Framework")
    subparsers = parser.add_subparsers(dest="command", required=True)

    mvp_parser = subparsers.add_parser("mvp", help="Run all MVP experiments")
    _add_common_args(mvp_parser)

    single_parser = subparsers.add_parser("single", help="Run a single experiment")
    single_parser.add_argument("experiment", choices=MVP_EXPERIMENTS)
    _add_common_args(single_parser)

    args = parser.parse_args(argv)

    config = EvalConfig(
        threshold=args.threshold,
        strategy=args.strategy,
        output_dir=args.output_dir,
        embedding_model_name=args.embedding_model,
    )
    runner = ExperimentRunner(config)
    reporter = Reporter()

    if args.command == "mvp":
        results = []
        failed = []
        for name in MVP_EXPERIMENTS:
            try:
                result = runner.run(name)
                results.append(result)
            except Exception as e:
                print(f"Experiment {name} failed: {e}")
                failed.append(name)
        reporter.print_table(results)
        out_path = config.output_dir / f"eval_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        reporter.write_json(results, out_path)
        print(f"\nReport written to {out_path}")
        if failed:
            print(f"Failed experiments: {', '.join(failed)}")
            return 1
    elif args.command == "single":
        result = runner.run(args.experiment)
        reporter.print_table([result])
        out_path = config.output_dir / f"{args.experiment}_report.json"
        reporter.write_json([result], out_path)
        print(f"\nReport written to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
