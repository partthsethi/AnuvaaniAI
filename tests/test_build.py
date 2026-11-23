"""Unit tests for dataset building, deduplication, and leakage-free splitting for Punjabi MT."""

from pathlib import Path
import pandas as pd
import pytest

from hrmt.config import load_config
from hrmt.data.build import (
    build_pipeline,
    create_deterministic_splits,
    deduplicate_pairs,
    filter_by_length_and_ratio,
)


@pytest.fixture
def sample_pairs_df():
    data = [
        {"english": f"English sentence number {i}", "punjabi": f"ਪੰਜਾਬੀ ਵਾਕ ਨੰਬਰ {i}", "source": "test", "verified": True}
        for i in range(1, 31)
    ]
    return pd.DataFrame(data)


def test_no_train_test_overlap(sample_pairs_df):
    """Guarantees zero overlap between train, val, and test splits."""
    train_df, val_df, test_df = create_deterministic_splits(
        sample_pairs_df,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        max_test_samples=500,
        seed=42,
    )

    src_col = "english" if "english" in train_df.columns else "en"
    train_en = set(train_df[src_col])
    val_en = set(val_df[src_col])
    test_en = set(test_df[src_col])

    assert len(train_en.intersection(test_en)) == 0, "Train-test leakage detected!"
    assert len(train_en.intersection(val_en)) == 0, "Train-val leakage detected!"
    assert len(val_en.intersection(test_en)) == 0, "Val-test leakage detected!"
    assert len(train_df) + len(val_df) + len(test_df) == len(sample_pairs_df)


def test_split_determinism(sample_pairs_df):
    """Same seed produces identical splits; different seed produces different splits."""
    t1, v1, s1 = create_deterministic_splits(sample_pairs_df, seed=42)
    t2, v2, s2 = create_deterministic_splits(sample_pairs_df, seed=42)
    t3, v3, s3 = create_deterministic_splits(sample_pairs_df, seed=999)

    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(v1, v2)
    pd.testing.assert_frame_equal(s1, s2)

    src_col = "english" if "english" in t1.columns else "en"
    assert not t1[src_col].equals(t3[src_col])


def test_deduplication():
    """Exact and near duplicates should be detected and filtered."""
    df = pd.DataFrame({
        "english": ["Where are you going?", "Where are you going?", "Where are you going?"],
        "punjabi": ["ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ ।"],
        "source": ["test", "test", "test"],
        "verified": [True, True, True],
    })
    deduped, dropped = deduplicate_pairs(df)
    assert len(deduped) == 1
    assert dropped == 2


def test_length_and_ratio_filter():
    """Sentences with extreme length ratios should be filtered out."""
    df = pd.DataFrame({
        "english": [
            "Hi.",
            "This is a reasonably matched English sentence.",
            "One word.",
        ],
        "punjabi": [
            "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ।",
            "ਇਹ ਇੱਕ ਸਹੀ ਪੰਜਾਬੀ ਵਾਕ ਹੈ।",
            "ਇਹ ਬਹੁਤ ਲੰਮਾ ਪੰਜਾਬੀ ਵਾਕ ਹੈ ਜਿਸ ਵਿੱਚ ਬਹੁਤ ਸਾਰੇ ਫਾਲਤੂ ਸ਼ਬਦ ਅਨੁਪਾਤ ਵਿਗਾੜਨ ਲਈ ਲਿਖੇ ਗਏ ਹਨ।",
        ],
    })
    filtered, dropped = filter_by_length_and_ratio(df, max_length_ratio=3.0)
    assert len(filtered) == 2
    assert dropped == 1
    src_col = "english" if "english" in filtered.columns else "en"
    assert "One word." not in filtered[src_col].values


def test_build_pipeline_runs_on_placeholder(tmp_path):
    """The full build pipeline should run on placeholder data and save split CSVs."""
    config = load_config()
    out_dir = tmp_path / "processed"

    report = build_pipeline(
        config=config,
        use_placeholder=True,
        output_dir=out_dir,
    )

    assert (out_dir / "train.csv").exists()
    assert (out_dir / "val.csv").exists()
    assert (out_dir / "test.csv").exists()

    train_df = pd.read_csv(out_dir / "train.csv")
    val_df = pd.read_csv(out_dir / "val.csv")
    test_df = pd.read_csv(out_dir / "test.csv")

    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0
    src_col = "english" if "english" in train_df.columns else "en"
    assert set(train_df[src_col]).isdisjoint(set(test_df[src_col]))
    assert report["gurmukhi_coverage"]["unique_characters"] > 0


def test_build_pipeline_multiple_raw_files(tmp_path):
    """Multiple raw files in raw directory should be concatenated and processed."""
    config = load_config()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "processed"

    # Write two distinct raw files
    part1 = pd.DataFrame({
        "english": [f"English part one {i}" for i in range(10)],
        "punjabi": [f"ਪੰਜਾਬੀ ਭਾਗ ਇੱਕ {i}" for i in range(10)],
        "source": ["p1"] * 10,
        "verified": [True] * 10,
    })
    part2 = pd.DataFrame({
        "english": [f"English part two {i}" for i in range(10)],
        "punjabi": [f"ਪੰਜਾਬੀ ਭਾਗ ਦੋ {i}" for i in range(10)],
        "source": ["p2"] * 10,
        "verified": [True] * 10,
    })
    part1.to_csv(raw_dir / "part1.csv", index=False, encoding="utf-8")
    part2.to_csv(raw_dir / "part2.csv", index=False, encoding="utf-8")

    config.data.raw_dir = str(raw_dir)
    report = build_pipeline(config=config, use_placeholder=False, output_dir=out_dir)

    assert report["counts"]["raw_samples"] == 20
    assert (out_dir / "train.csv").exists()
