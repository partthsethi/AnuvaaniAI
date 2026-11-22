"""Data build pipeline: raw -> validated -> cleaned -> deduplicated -> split."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple, Union
import pandas as pd

from hrmt.config import AppConfig, load_config
from hrmt.data.normalize import load_orthography_mapping, normalize_text
from hrmt.data.schema import validate_dataframe, validate_file


DEVANAGARI_CHAR_REGEX = re.compile(r"[\u0900-\u097F]")


def get_devanagari_coverage(texts: list[str]) -> Dict[str, Any]:
    """Compute Devanagari character frequency and unique count."""
    counter = Counter()
    for text in texts:
        for ch in text:
            if DEVANAGARI_CHAR_REGEX.match(ch):
                counter[ch] += 1
    return {
        "unique_characters": len(counter),
        "total_devanagari_chars": sum(counter.values()),
        "character_frequencies": dict(counter.most_common()),
    }


def compute_length_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute length statistics for English and Haryanvi sentences."""
    en_char_lens = df["en"].str.len()
    hr_char_lens = df["hr"].str.len()
    en_word_lens = df["en"].apply(lambda s: len(s.split()))
    hr_word_lens = df["hr"].apply(lambda s: len(s.split()))

    return {
        "num_samples": len(df),
        "en_char_length": {
            "min": int(en_char_lens.min()) if len(df) else 0,
            "max": int(en_char_lens.max()) if len(df) else 0,
            "mean": float(en_char_lens.mean()) if len(df) else 0.0,
            "median": float(en_char_lens.median()) if len(df) else 0.0,
        },
        "hr_char_length": {
            "min": int(hr_char_lens.min()) if len(df) else 0,
            "max": int(hr_char_lens.max()) if len(df) else 0,
            "mean": float(hr_char_lens.mean()) if len(df) else 0.0,
            "median": float(hr_char_lens.median()) if len(df) else 0.0,
        },
        "en_word_length": {
            "min": int(en_word_lens.min()) if len(df) else 0,
            "max": int(en_word_lens.max()) if len(df) else 0,
            "mean": float(en_word_lens.mean()) if len(df) else 0.0,
            "median": float(en_word_lens.median()) if len(df) else 0.0,
        },
        "hr_word_length": {
            "min": int(hr_word_lens.min()) if len(df) else 0,
            "max": int(hr_word_lens.max()) if len(df) else 0,
            "mean": float(hr_word_lens.mean()) if len(df) else 0.0,
            "median": float(hr_word_lens.median()) if len(df) else 0.0,
        },
    }


def deduplicate_pairs(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove exact duplicates and near-duplicates on the hr target."""
    initial_count = len(df)

    # 1. Exact pair deduplication (case-insensitive for English)
    df_dedup = df.copy()
    df_dedup["_en_clean"] = df_dedup["en"].str.strip().str.lower()
    df_dedup["_hr_clean"] = df_dedup["hr"].str.strip()
    df_dedup = df_dedup.drop_duplicates(subset=["_en_clean", "_hr_clean"], keep="first")

    # 2. Near-duplicate removal on target (same English, minor punctuation/whitespace diffs in hr)
    def clean_target_key(text: str) -> str:
        # Strip all punctuation and whitespace to create near-duplicate fingerprint
        return re.sub(r"[\s\u0964\u0965.,!?;:\'\"\-]", "", text)

    df_dedup["_hr_fingerprint"] = df_dedup["_hr_clean"].apply(clean_target_key)
    df_dedup = df_dedup.drop_duplicates(subset=["_en_clean", "_hr_fingerprint"], keep="first")

    # Clean temporary helper columns
    df_clean = df_dedup.drop(columns=["_en_clean", "_hr_clean", "_hr_fingerprint"])
    dropped_count = initial_count - len(df_clean)
    return df_clean, dropped_count


def filter_by_length_and_ratio(
    df: pd.DataFrame,
    min_length: int = 1,
    max_length: int = 200,
    max_length_ratio: float = 3.5,
) -> Tuple[pd.DataFrame, int]:
    """Filter out pairs with extreme length ratios or outside length bounds."""
    initial_count = len(df)

    en_words = df["en"].apply(lambda s: len(s.split()))
    hr_words = df["hr"].apply(lambda s: len(s.split()))

    # Basic length bounds
    valid_len = (
        (en_words >= min_length)
        & (en_words <= max_length)
        & (hr_words >= min_length)
        & (hr_words <= max_length)
    )

    # Ratio filtering (en / hr and hr / en)
    ratio = en_words / hr_words.replace(0, 1)
    inv_ratio = hr_words / en_words.replace(0, 1)
    valid_ratio = (ratio <= max_length_ratio) & (inv_ratio <= max_length_ratio)

    filtered_df = df[valid_len & valid_ratio].copy()
    dropped_count = initial_count - len(filtered_df)
    return filtered_df, dropped_count


def create_deterministic_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    max_test_samples: int = 500,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset deterministically into train, val, and test sets with NO leakage.

    Guarantees:
      - Deterministic shuffle based on seed.
      - Disjoint source English sentences (no train/test/val leakage).
      - Test set capped at max_test_samples.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Split ratios must sum to 1.0"

    total_samples = len(df)
    if total_samples < 3:
        # Trivial edge case for very small data
        return df.copy(), df.iloc[:0].copy(), df.iloc[:0].copy()

    # Shuffle deterministically
    shuffled_df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Group unique English texts to guarantee zero overlap across splits
    unique_en = shuffled_df["en"].drop_duplicates().tolist()
    total_unique = len(unique_en)

    test_count = min(int(round(total_unique * test_ratio)), max_test_samples)
    test_count = max(1, test_count) if total_unique >= 3 else 0

    val_count = int(round(total_unique * val_ratio))
    val_count = max(1, val_count) if total_unique >= 3 else 0

    test_en = set(unique_en[:test_count])
    val_en = set(unique_en[test_count : test_count + val_count])
    train_en = set(unique_en[test_count + val_count :])

    # Assert no leakage between English sentence groups
    assert len(train_en.intersection(test_en)) == 0, "Train-test leakage detected!"
    assert len(train_en.intersection(val_en)) == 0, "Train-val leakage detected!"
    assert len(val_en.intersection(test_en)) == 0, "Val-test leakage detected!"

    train_df = shuffled_df[shuffled_df["en"].isin(train_en)].reset_index(drop=True)
    val_df = shuffled_df[shuffled_df["en"].isin(val_en)].reset_index(drop=True)
    test_df = shuffled_df[shuffled_df["en"].isin(test_en)].reset_index(drop=True)

    # Double check final split leakage
    assert len(set(train_df["en"]).intersection(set(test_df["en"]))) == 0, "Split leakage in DataFrames!"

    return train_df, val_df, test_df


def build_pipeline(
    config: Optional[AppConfig] = None,
    use_placeholder: bool = False,
    custom_data_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Execute the end-to-end data build and split pipeline.

    Args:
        config: AppConfig instance.
        use_placeholder: If True, load placeholder CSV.
        custom_data_path: Custom input file path.
        output_dir: Custom output directory for processed files.

    Returns:
        Dictionary containing build report, statistics, and counts.
    """
    if config is None:
        config = load_config()

    # Determine input source
    if custom_data_path is not None:
        input_path = Path(custom_data_path)
        df = validate_file(input_path)
        source_label = str(input_path)
    elif use_placeholder:
        input_path = Path(config.data.placeholder_path)
        df = validate_file(input_path)
        source_label = str(input_path)
    else:
        # Check raw_dir for files (.csv, .tsv, .jsonl)
        raw_dir = Path(config.data.raw_dir)
        raw_files = sorted(
            list(raw_dir.glob("*.csv"))
            + list(raw_dir.glob("*.tsv"))
            + list(raw_dir.glob("*.jsonl"))
        )
        if raw_files:
            dfs = [validate_file(f) for f in raw_files]
            df = pd.concat(dfs, ignore_index=True)
            source_label = f"{len(raw_files)} files from {raw_dir}"
        else:
            # Fall back to placeholder if raw_dir has no data
            input_path = Path(config.data.placeholder_path)
            df = validate_file(input_path)
            source_label = str(input_path)

    raw_count = len(df)

    # 2. Normalize
    orthography_map = load_orthography_mapping(config.data.orthography_mapping_path)
    df["en"] = df["en"].apply(lambda s: normalize_text(s, lang="en"))
    df["hr"] = df["hr"].apply(
        lambda s: normalize_text(s, lang="hr", orthography_mapping=orthography_map)
    )

    # 3. Deduplicate
    df_dedup, dropped_duplicates = deduplicate_pairs(df)

    # 4. Length and ratio filtering
    df_filtered, dropped_ratio = filter_by_length_and_ratio(
        df_dedup,
        min_length=config.data.min_length,
        max_length=config.data.max_length,
        max_length_ratio=config.data.max_length_ratio,
    )

    final_clean_count = len(df_filtered)

    # 5. Create deterministic splits
    train_df, val_df, test_df = create_deterministic_splits(
        df_filtered,
        train_ratio=config.data.train_split,
        val_ratio=config.data.val_split,
        test_ratio=config.data.test_split,
        max_test_samples=config.data.max_test_samples,
        seed=config.training.seed,
    )

    # 6. Save processed splits
    out_dir = Path(output_dir or config.data.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / "train.csv"
    val_path = out_dir / "val.csv"
    test_path = out_dir / "test.csv"

    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    # 7. Compute statistics and coverage
    length_stats = compute_length_stats(df_filtered)
    devanagari_coverage = get_devanagari_coverage(df_filtered["hr"].tolist())

    report = {
        "input_source": source_label,
        "counts": {
            "raw_samples": raw_count,
            "dropped_duplicates": dropped_duplicates,
            "dropped_ratio_or_bounds": dropped_ratio,
            "final_clean_samples": final_clean_count,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
        },
        "output_paths": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
        },
        "length_stats": length_stats,
        "devanagari_coverage": {
            "unique_characters": devanagari_coverage["unique_characters"],
            "total_devanagari_chars": devanagari_coverage["total_devanagari_chars"],
        },
    }

    return report
