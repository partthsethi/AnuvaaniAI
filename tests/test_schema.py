"""Unit tests for English -> Punjabi data contract schema validation."""

import json
from pathlib import Path
import pandas as pd
import pytest

from hrmt.data.schema import DataValidationError, validate_dataframe, validate_file


@pytest.fixture
def placeholder_path():
    path = Path(__file__).resolve().parents[1] / "data" / "placeholder" / "placeholder_pairs_punjabi.csv"
    if not path.exists():
        path = Path(__file__).resolve().parents[1] / "data" / "placeholder" / "placeholder_pairs_NOT_FOR_TRAINING.csv"
    assert path.exists(), f"Placeholder file does not exist at {path}"
    return path


def test_placeholder_validation_passes(placeholder_path):
    """Placeholder CSV must pass schema validation and contain ~30 rows in Gurmukhi."""
    df = validate_file(placeholder_path)
    assert len(df) >= 25, f"Expected ~30 placeholder rows, got {len(df)}"
    assert "english" in df.columns
    assert "punjabi" in df.columns
    assert df["english"].notna().all()
    assert df["punjabi"].notna().all()
    assert (df["verified"] == True).all()


def test_missing_required_columns_fails():
    """Missing required columns must raise DataValidationError with helpful message."""
    bad_df_1 = pd.DataFrame({"source_text": ["Hello"], "target_text": ["ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ"]})
    with pytest.raises(DataValidationError) as exc1:
        validate_dataframe(bad_df_1)
    assert "Missing required columns" in str(exc1.value)

    bad_df_2 = pd.DataFrame({"english": ["Hello"]})
    with pytest.raises(DataValidationError) as exc2:
        validate_dataframe(bad_df_2)
    assert "Missing required columns" in str(exc2.value)


def test_empty_dataset_fails():
    """Empty dataframe must raise DataValidationError."""
    empty_df = pd.DataFrame(columns=["english", "punjabi"])
    with pytest.raises(DataValidationError) as exc:
        validate_dataframe(empty_df)
    assert "empty" in str(exc.value).lower()


def test_empty_or_whitespace_strings_fail():
    """Empty or whitespace-only English or Punjabi text must fail with row index."""
    df_empty_en = pd.DataFrame({
        "english": ["   ", "Valid English"],
        "punjabi": ["ਹਾਂ", "ਹਾਂ"]
    })
    with pytest.raises(DataValidationError) as exc1:
        validate_dataframe(df_empty_en)
    assert "Row 0: 'english' must be a non-empty string" in str(exc1.value)

    df_empty_pa = pd.DataFrame({
        "english": ["Valid English", "Another English"],
        "punjabi": ["ਹਾਂ", "   "]
    })
    with pytest.raises(DataValidationError) as exc2:
        validate_dataframe(df_empty_pa)
    assert "Row 1: 'punjabi' must be a non-empty string" in str(exc2.value)


def test_non_gurmukhi_target_fails():
    """Target without Gurmukhi characters must fail with clear message."""
    df_latin_pa = pd.DataFrame({
        "english": ["Where are you going?"],
        "punjabi": ["tussi kithe jaa rahe ho?"]  # Latin script instead of Gurmukhi
    })
    with pytest.raises(DataValidationError) as exc:
        validate_dataframe(df_latin_pa)
    assert "Gurmukhi script characters" in str(exc.value)
    assert "tussi kithe jaa rahe ho?" in str(exc.value)


def test_optional_columns_and_parsing(tmp_path):
    """Optional source and verified columns should be parsed and normalized."""
    df = pd.DataFrame({
        "english": ["Come here"],
        "punjabi": ["ਇੱਥੇ ਆਓ"],
        "source": ["user_feedback"],
        "verified": ["true"]
    })
    validated = validate_dataframe(df)
    assert validated.iloc[0]["source"] == "user_feedback"
    assert validated.iloc[0]["verified"] == True
    assert bool(validated.iloc[0]["verified"]) is True

    # Test invalid boolean in verified
    df_bad_bool = pd.DataFrame({
        "english": ["Come here"],
        "punjabi": ["ਇੱਥੇ ਆਓ"],
        "verified": ["maybe"]
    })
    with pytest.raises(DataValidationError) as exc:
        validate_dataframe(df_bad_bool)
    assert "must be a boolean" in str(exc.value)


def test_validate_jsonl_file(tmp_path):
    """Validation should support JSONL files seamlessly."""
    jsonl_file = tmp_path / "test_contract.jsonl"
    records = [
        {"english": "Good morning", "punjabi": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ", "source": "test", "verified": True},
        {"english": "How are you?", "punjabi": "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?", "source": "test", "verified": False},
    ]
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = validate_file(jsonl_file)
    assert len(df) == 2
    assert df.iloc[0]["punjabi"] == "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ"
    assert df.iloc[1]["verified"] == False
