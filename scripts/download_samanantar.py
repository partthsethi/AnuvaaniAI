"""CLI script to download and extract the English-Punjabi subset of AI4Bharat Samanantar."""

import argparse
from pathlib import Path
import sys

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hrmt.data.samanantar import save_samanantar_dataset
from hrmt.utils import setup_logger

logger = setup_logger("download_samanantar")


def main():
    parser = argparse.ArgumentParser(
        description="Download AI4Bharat Samanantar English-Punjabi parallel corpus."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/samanantar_pa.csv",
        help="Path where processed CSV will be saved (default: data/raw/samanantar_pa.csv)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=25000,
        help="Number of pairs to extract (default: 25000). Use -1 or --all for full 2.98M pairs.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download the entire 2.98M pair Samanantar English-Punjabi corpus.",
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Disable streaming and download the complete dataset archive first.",
    )

    args = parser.parse_args()

    sample_size = None if (args.all or args.sample_size <= 0) else args.sample_size
    streaming = not args.no_streaming

    print("\n=======================================================")
    print("  AI4Bharat Samanantar: English → Punjabi Corpus Tool  ")
    print("=======================================================")
    print(f"Target Output: {args.output}")
    print(f"Requested Size: {'Full (~2.98M pairs)' if sample_size is None else f'{sample_size} pairs'}")
    print(f"Streaming: {streaming}")
    print("Downloading and filtering for Gurmukhi script...\n")

    saved_path = save_samanantar_dataset(
        output_path=args.output,
        sample_size=sample_size,
        streaming=streaming,
    )

    print(f"\n[SUCCESS] Samanantar English-Punjabi dataset ready at: {saved_path}")


if __name__ == "__main__":
    main()
