"""CLI wrapper for evaluation and baseline comparison."""

import argparse
from pathlib import Path
import sys

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hrmt.config import load_config
from hrmt.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model against baseline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--adapter-path", type=str, default=None, help="Path to fine-tuned LoRA adapter")
    parser.add_argument("--test-file", type=str, default=None, help="Path to test CSV split")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save evaluation reports")

    args = parser.parse_args()
    config = load_config(args.config)

    print("Running evaluation on test set...")
    metrics = evaluate(
        config=config,
        adapter_path=args.adapter_path,
        test_file=args.test_file,
        output_dir=args.output_dir,
    )

    print("\n========================= Evaluation Results =========================")
    print(f"{'Metric':<15} | {'Baseline (NLLB Base)':<20} | {'Fine-Tuned Punjabi MT':<22} | {'Delta':<10}")
    print("-" * 75)
    print(
        f"{'chrF++':<15} | {metrics['baseline']['chrf_pp']:<20.2f} | "
        f"{metrics['finetuned']['chrf_pp']:<20.2f} | {metrics['delta']['chrf_pp']:+<10.2f}"
    )
    print(
        f"{'BLEU':<15} | {metrics['baseline']['bleu']:<20.2f} | "
        f"{metrics['finetuned']['bleu']:<20.2f} | {metrics['delta']['bleu']:+<10.2f}"
    )
    print("======================================================================")
    print("Artifacts saved to:")
    for name, path in metrics["paths"].items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
