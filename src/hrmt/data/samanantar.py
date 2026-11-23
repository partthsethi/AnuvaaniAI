"""Download and extraction utilities for AI4Bharat Samanantar English-Punjabi corpus."""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union
import pandas as pd

from hrmt.utils import setup_logger

logger = setup_logger(__name__)

GURMUKHI_REGEX = re.compile(r"[\u0A00-\u0A7F]")


def fetch_samanantar_punjabi(
    sample_size: Optional[int] = 25000,
    streaming: bool = True,
    verify_gurmukhi: bool = True,
) -> pd.DataFrame:
    """Fetch the English-Punjabi parallel corpus from ai4bharat/samanantar on Hugging Face.

    Args:
        sample_size: Number of valid pairs to extract. Set to None for full dataset (~2.98M pairs).
        streaming: Whether to stream data (avoids large local disk downloads if taking a subset).
        verify_gurmukhi: Ensure target text contains Gurmukhi script characters.

    Returns:
        DataFrame with columns: ['english', 'punjabi', 'source', 'verified']
    """
    from datasets import load_dataset

    logger.info(
        "Loading Samanantar English-Punjabi ('pa') corpus (sample_size=%s, streaming=%s)...",
        sample_size,
        streaming,
    )

    records: List[Dict[str, Any]] = []
    seen_pairs = set()

    if streaming or (sample_size is not None and sample_size <= 100000):
        # Stream the dataset to avoid downloading the entire ~450MB file when a sample is requested
        dataset = load_dataset("ai4bharat/samanantar", "pa", split="train", streaming=True)
        iterator = iter(dataset)

        count = 0
        for item in iterator:
            src = str(item.get("src", "")).strip()
            tgt = str(item.get("tgt", "")).strip()

            if not src or not tgt:
                continue

            if verify_gurmukhi and not GURMUKHI_REGEX.search(tgt):
                continue

            # Deduplication key: lower-cased English + stripped Punjabi
            key = (src.lower(), tgt)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

            records.append({
                "english": src,
                "punjabi": tgt,
                "source": "samanantar",
                "verified": False,
            })
            count += 1

            if sample_size is not None and count >= sample_size:
                break
    else:
        # Full download mode
        dataset = load_dataset("ai4bharat/samanantar", "pa", split="train")
        for item in dataset:
            src = str(item.get("src", "")).strip()
            tgt = str(item.get("tgt", "")).strip()

            if not src or not tgt:
                continue

            if verify_gurmukhi and not GURMUKHI_REGEX.search(tgt):
                continue

            key = (src.lower(), tgt)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

            records.append({
                "english": src,
                "punjabi": tgt,
                "source": "samanantar",
                "verified": False,
            })

            if sample_size is not None and len(records) >= sample_size:
                break

    logger.info("Successfully fetched %d verified English-Punjabi pairs from Samanantar.", len(records))
    return pd.DataFrame(records)


def save_samanantar_dataset(
    output_path: Union[str, Path],
    sample_size: Optional[int] = 25000,
    streaming: bool = True,
) -> Path:
    """Download and save the Samanantar Punjabi dataset to a CSV file."""
    df = fetch_samanantar_punjabi(sample_size=sample_size, streaming=streaming)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False, encoding="utf-8")
    logger.info("Saved %d pairs to %s", len(df), out_p)
    return out_p
