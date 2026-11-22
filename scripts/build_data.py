"""CLI wrapper for data building and splitting."""

import argparse
import json
from pathlib import Path
import sys

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hrmt.config import load_config
from hrmt.data.build import build_pipeline


def main():
    parser = argparse.ArgumentParser(description="Build and process dataset for HRMT.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument(
        "--use-placeholder",
        action="store_true",
        help="Explicitly use placeholder data",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to specific raw CSV or JSONL file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write processed split CSVs",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    print("Building dataset...")
    report = build_pipeline(
        config=config,
        use_placeholder=args.use_placeholder,
        custom_data_path=args.data_path,
        output_dir=args.output_dir,
    )

    print("\n=== Dataset Build Report ===")
    print(f"Source: {report['input_source']}")
    print(f"Raw count: {report['counts']['raw_samples']}")
    print(f"Duplicates dropped: {report['counts']['dropped_duplicates']}")
    print(f"Ratio/bounds dropped: {report['counts']['dropped_ratio_or_bounds']}")
    print(f"Clean samples: {report['counts']['final_clean_samples']}")
    print(
        f"Splits -> Train: {report['counts']['train_samples']} | "
        f"Val: {report['counts']['val_samples']} | "
        f"Test: {report['counts']['test_samples']}"
    )
    print(
        f"Devanagari unique chars: {report['devanagari_coverage']['unique_characters']} "
        f"(total chars: {report['devanagari_coverage']['total_devanagari_chars']})"
    )
    print("Done! Processed files written to:", report["output_paths"])


if __name__ == "__main__":
    main()
