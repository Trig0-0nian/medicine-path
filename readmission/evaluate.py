"""Command-line entry point for the reproducible historical-data evaluation."""

import argparse
import json

from readmission.pipeline import evaluate, load_dataset, write_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Path to diabetic_data.csv.")
    source.add_argument(
        "--download",
        action="store_true",
        help="Download the UCI archive if it is not already cached.",
    )
    parser.add_argument(
        "--output",
        default="results/evaluation.json",
        help="Where to write actual evaluation metrics (default: results/evaluation.json).",
    )
    args = parser.parse_args()

    data = load_dataset(data_path=args.data, download=args.download)
    results = evaluate(data)
    write_results(results, args.output)
    print(json.dumps(results, indent=2))
    print(f"\nWrote evaluation results to {args.output}")


if __name__ == "__main__":
    main()
