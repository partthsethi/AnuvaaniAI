"""Unit tests for Gradio feedback processing and dataset conversion for Punjabi."""

import json
from pathlib import Path
import pandas as pd
import pytest

from app.app import sanitize_text, submit_correction
from scripts.feedback_to_dataset import convert_feedback_to_dataset


def test_sanitize_text():
    """Verify control character removal, zero-width stripping, and max length."""
    raw = "  Hello\u200b world\x00\x1f!   "
    clean = sanitize_text(raw, max_chars=10)
    assert clean == "Hello worl"
    assert "\u200b" not in clean
    assert "\x00" not in clean


def test_submit_correction_and_convert(tmp_path, monkeypatch):
    """Test full feedback lifecycle: submit -> write JSONL -> convert to data contract."""
    fb_file = tmp_path / "corrections.jsonl"
    monkeypatch.setattr("app.app.FEEDBACK_FILE", fb_file)

    # 1. Test empty rejection
    res_empty = submit_correction("", "", "")
    assert "Error" in res_empty

    # 2. Test Latin-only correction rejection
    res_latin = submit_correction("How are you?", "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?", "tussi kithe jaa rahe ho?")
    assert "Gurmukhi script" in res_latin

    # 3. Test valid correction
    res_valid = submit_correction(
        "Where are you going?",
        "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾਂਦੇ ਹੋ?",
        "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?",
    )
    assert "Thank you" in res_valid
    assert fb_file.exists()

    # 4. Convert feedback to dataset
    out_csv = tmp_path / "feedback_dataset.csv"
    df = convert_feedback_to_dataset(fb_file, out_csv, format="csv")

    assert len(df) == 1
    assert df.iloc[0]["english"] == "Where are you going?"
    assert df.iloc[0]["punjabi"] == "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?"
    assert df.iloc[0]["source"] == "feedback"
    assert df.iloc[0]["verified"] is False or df.iloc[0]["verified"] == False
