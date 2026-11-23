"""CLI wrapper for training and smoke testing."""

import argparse
from pathlib import Path
import sys

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hrmt.config import load_config
from hrmt.train import train


def main():
    parser = argparse.ArgumentParser(description="Fine-tune NLLB on English -> Punjabi (Gurmukhi) translation.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--smoke", action="store_true", help="Run quick 20-step smoke test on CPU")
    parser.add_argument("--model-name", type=str, default=None, help="Override base model name or path")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing train/val CSVs")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save checkpoints")

    args = parser.parse_args()
    config = load_config(args.config)
    if args.model_name:
        config.model.name_or_path = args.model_name

    saved_path = train(
        config=config,
        smoke=args.smoke,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
    print(f"\n[SUCCESS] Model training finished! Best checkpoint saved to: {saved_path}")


if __name__ == "__main__":
    main()
