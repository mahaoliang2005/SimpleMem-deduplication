import argparse
import sys
from pathlib import Path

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


def main(argv=None):
    parser = argparse.ArgumentParser(description="SimpleMem Dedup Evaluation Framework")
    subparsers = parser.add_subparsers(dest="command", required=True)

    mvp_parser = subparsers.add_parser("mvp", help="Run all MVP experiments")
    mvp_parser.add_argument("--output-dir", type=Path, default=Path("./eval_results"))
    mvp_parser.add_argument("--threshold", type=float, default=0.85)
    mvp_parser.add_argument("--strategy", type=str, default="keep_longer")

    single_parser = subparsers.add_parser("single", help="Run a single experiment")
    single_parser.add_argument("experiment", choices=MVP_EXPERIMENTS)
    single_parser.add_argument("--output-dir", type=Path, default=Path("./eval_results"))
    single_parser.add_argument("--threshold", type=float, default=0.85)
    single_parser.add_argument("--strategy", type=str, default="keep_longer")

    args = parser.parse_args(argv)

    config = EvalConfig(
        threshold=args.threshold,
        strategy=args.strategy,
        output_dir=args.output_dir,
    )
    runner = ExperimentRunner(config)
    reporter = Reporter()

    if args.command == "mvp":
        results = []
        for name in MVP_EXPERIMENTS:
            try:
                result = runner.run(name)
                results.append(result)
            except Exception as e:
                print(f"Experiment {name} failed: {e}")
        reporter.print_table(results)
        out_path = config.output_dir / f"eval_report_{__import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        reporter.write_json(results, out_path)
        print(f"\nReport written to {out_path}")
    elif args.command == "single":
        result = runner.run(args.experiment)
        reporter.print_table([result])
        out_path = config.output_dir / f"{args.experiment}_report.json"
        reporter.write_json([result], out_path)
        print(f"\nReport written to {out_path}")


if __name__ == "__main__":
    main()
