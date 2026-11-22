"""Unit tests for HRMT data contract schema validation."""

import json
from pathlib import Path
import pandas as pd
import pytest

from hrmt.data.schema import DataValidationError, validate_dataframe, validate_file


@pytest.fixture
def placeholder_path():
    path = Path(__file__).resolve().parents[1] / "data" / "placeholder" / "placeholder_pairs_NOT_FOR_TRAINING.csv"
    assert path.exists(), f"Placeholder file does not exist at {path}"
    return path


def test_placeholder_validation_passes(placeholder_path):
    """Placeholder CSV must pass schema validation and contain ~30 rows."""
    df = validate_file(placeholder_path)
    assert len(df) >= 25, f"Expected ~30 placeholder rows, got {len(df)}"
    assert list(df.columns) == ["en", "hr", "source", "verified"]
    assert df["en"].notna().all()
    assert df["hr"].notna().all()
    assert (df["verified"] == True).all()


def test_missing_required_columns_fails():
    """Missing 'en' or 'hr' must raise DataValidationError with helpful message."""
    bad_df_1 = pd.DataFrame({"source_text": ["Hello"], "hr": ["नमस्ते"]})
    with pytest.raises(DataValidationError) as exc1:
        validate_dataframe(bad_df_1)
    assert "Missing required columns" in str(exc1.value)
    assert "en" in str(exc1.value)

    bad_df_2 = pd.DataFrame({"en": ["Hello"]})
    with pytest.raises(DataValidationError) as exc2:
        validate_dataframe(bad_df_2)
    assert "Missing required columns" in str(exc2.value)
    assert "hr" in str(exc2.value)


def test_empty_dataset_fails():
    """Empty dataframe must raise DataValidationError."""
    empty_df = pd.DataFrame(columns=["en", "hr"])
    with pytest.raises(DataValidationError) as exc:
        validate_dataframe(empty_df)
    assert "empty" in str(exc.value).lower()


def test_empty_or_whitespace_strings_fail():
    """Empty or whitespace-only English or Haryanvi text must fail with row index."""
    df_empty_en = pd.DataFrame({
        "en": ["   ", "Valid English"],
        "hr": ["सै", "सै"]
    })
    with pytest.raises(DataValidationError) as exc1:
        validate_dataframe(df_empty_en)
    assert "Row 0: 'en' must be a non-empty string" in str(exc1.value)

    df_empty_hr = pd.DataFrame({
        "en": ["Valid English", "Another English"],
        "hr": ["सै", "   "]
    })
    with pytest.raises(DataValidationError) as exc2:
        validate_dataframe(df_empty_hr)
    assert "Row 1: 'hr' must be a non-empty string" in str(exc2.value)


def test_non_devanagari_target_fails():
    """Haryanvi target without Devanagari characters must fail with clear message."""
    df_latin_hr = pd.DataFrame({
        "en": ["Where are you going?"],
        "hr": ["kade jaa rahya sai?"]  # Latin script instead of Devanagari
    })
    with pytest.raises(DataValidationError) as exc:
        validate_dataframe(df_latin_hr)
    assert "Devanagari script characters" in str(exc.value)
    assert "kade jaa rahya sai?" in str(exc.value)


def test_optional_columns_and_parsing(tmp_path):
    """Optional source and verified columns should be parsed and normalized."""
    df = pd.DataFrame({
        "en": ["Come here"],
        "hr": ["उरे आ"],
        "source": ["user_feedback"],
        "verified": ["true"]
    })
    validated = validate_dataframe(df)
    assert validated.iloc[0]["source"] == "user_feedback"
    assert validated.iloc[0]["verified"] == True
    assert bool(validated.iloc[0]["verified"]) is True

    # Test invalid boolean in verified
    df_bad_bool = pd.DataFrame({
        "en": ["Come here"],
        "hr": ["उरे आ"],
        "verified": ["maybe"]
    })
    with pytest.raises(DataValidationError) as exc:
        validate_dataframe(df_bad_bool)
    assert "must be a boolean" in str(exc.value)


def test_validate_jsonl_file(tmp_path):
    """Validation should support JSONL files seamlessly."""
    jsonl_file = tmp_path / "test_contract.jsonl"
    records = [
        {"en": "Good morning", "hr": "राम राम", "source": "test", "verified": True},
        {"en": "How are you?", "hr": "कुकर सै?", "source": "test", "verified": False},
    ]
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = validate_file(jsonl_file)
    assert len(df) == 2
    assert df.iloc[0]["hr"] == "राम राम"
    assert df.iloc[1]["verified"] == False
    assert bool(df.iloc[1]["verified"]) is False
