"""Convert user feedback corrections into the HRMT data-contract format."""

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional, Union
import pandas as pd

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hrmt.config import load_config
from hrmt.data.normalize import normalize_text
from hrmt.data.schema import validate_dataframe


def convert_feedback_to_dataset(
    feedback_file: Union[str, Path],
    output_path: Union[str, Path],
    format: str = "csv",
) -> pd.DataFrame:
    """Read corrections JSONL, normalize, and save in data-contract format.

    Output Schema:
      - en: English source sentence
      - hr: Suggested Haryanvi translation
      - source: 'feedback'
      - verified: False (ready for human review)
    """
    in_p = Path(feedback_file)
    if not in_p.exists():
        raise FileNotFoundError(f"Feedback file not found at: {in_p}")

    records: List[dict] = []
    with open(in_p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                en = normalize_text(data.get("en", ""), lang="en")
                pa = normalize_text(data.get("user_correction", ""), lang="pa")
                if en and pa:
                    records.append({
                        "english": en,
                        "punjabi": pa,
                        "en": en,
                        "hr": pa,
                        "pa": pa,
                        "source": "feedback",
                        "verified": False,
                    })
            except Exception:
                continue

    if not records:
        print(f"No valid records found in '{in_p}'.")
        return pd.DataFrame(columns=["en", "hr", "source", "verified"])

    df = pd.DataFrame(records)
    # Deduplicate feedback on same en + hr
    df = df.drop_duplicates(subset=["en", "hr"]).reset_index(drop=True)

    # Validate against data contract
    validated_df = validate_dataframe(df)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if format.lower() == "jsonl":
        validated_df.to_json(out_p, orient="records", lines=True, force_ascii=False)
    else:
        validated_df.to_csv(out_p, index=False, encoding="utf-8")

    print(f"Successfully processed {len(validated_df)} feedback pairs to: {out_p}")
    return validated_df


def main():
    parser = argparse.ArgumentParser(description="Convert corrections.jsonl to training-ready data.")
    parser.add_argument("--feedback-path", type=str, default=None, help="Path to corrections.jsonl")
    parser.add_argument("--output-path", type=str, default=None, help="Output file path (CSV or JSONL)")
    parser.add_argument("--format", type=str, default="csv", choices=["csv", "jsonl"], help="Output format")

    args = parser.parse_args()
    config = load_config()

    fb_path = args.feedback_path or config.data.feedback_path
    out_path = args.output_path or (Path(config.data.processed_dir) / f"feedback_pairs.{args.format}")

    convert_feedback_to_dataset(
        feedback_file=fb_path,
        output_path=out_path,
        format=args.format,
    )


if __name__ == "__main__":
    main()
