"""End-to-end pipeline validation tests covering Section 7 requirements:
- English input validation
- Punjabi Gurmukhi output validation
- Short and long sentences
- Multiple consecutive requests
- Empty input handling
- Dataset loading and preprocessing
- Model inference
"""

from pathlib import Path
import re
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from hrmt.config import load_config
from hrmt.data.build import build_pipeline
from hrmt.data.normalize import normalize_text, strip_corrupted_characters, strip_zero_width
from hrmt.data.schema import GURMUKHI_REGEX, validate_dataframe, validate_file
from hrmt.translate import PunjabiTranslator


def test_input_validation_empty_and_whitespace():
    """Empty and whitespace strings should be handled cleanly without crash."""
    with patch("hrmt.translate.AutoTokenizer.from_pretrained") as mock_tok_cls, \
         patch("hrmt.translate.AutoModelForSeq2SeqLM.from_pretrained") as mock_model_cls:
        mock_tok = MagicMock()
        mock_tok.lang_code_to_id = {"pan_Guru": 256138}
        mock_tok_cls.return_value = mock_tok
        mock_model_cls.return_value = MagicMock()

        translator = PunjabiTranslator(device="cpu")

        # Empty string
        assert translator.translate("") == ""
        assert translator.translate("   \t\n  ") == ""

        # Empty list
        assert translator.translate([]) == []


def test_input_validation_excessively_long():
    """Excessively long sentences should be bounded and truncated gracefully."""
    very_long_text = "Where are you going? " * 100  # 2100 chars
    with patch("hrmt.translate.AutoTokenizer.from_pretrained") as mock_tok_cls, \
         patch("hrmt.translate.AutoModelForSeq2SeqLM.from_pretrained") as mock_model_cls:
        mock_tok = MagicMock()
        mock_tok.lang_code_to_id = {"pan_Guru": 256138}
        mock_tok.return_value = {"input_ids": [[1] * 128]}
        mock_tok.batch_decode.return_value = ["ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?"]
        mock_tok_cls.return_value = mock_tok
        mock_model_cls.return_value = MagicMock()

        translator = PunjabiTranslator(device="cpu")
        result = translator.translate(very_long_text)
        assert isinstance(result, str)
        assert len(result) > 0


def test_gurmukhi_output_validation():
    """Punjabi output must be verified as authentic Gurmukhi script."""
    sample_outputs = [
        "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
        "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?",
        "ਇੱਥੇ ਜਲਦੀ ਆਓ।",
        "ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਵਧੀਆ ਹੈ।",
    ]
    for text in sample_outputs:
        assert GURMUKHI_REGEX.search(text), f"Failed Gurmukhi regex validation for '{text}'"


def test_short_and_long_sentences():
    """Test translator handles short (1 word) and long (>25 words) inputs."""
    short_input = "Hello."
    long_input = "Yesterday morning while walking to the office through the main central market street, I noticed that several new shops had opened selling traditional handicraft items."

    with patch("hrmt.translate.AutoTokenizer.from_pretrained") as mock_tok_cls, \
         patch("hrmt.translate.AutoModelForSeq2SeqLM.from_pretrained") as mock_model_cls:
        mock_tok = MagicMock()
        mock_tok.lang_code_to_id = {"pan_Guru": 256138}
        mock_tok.return_value = {"input_ids": [[1] * 10]}
        mock_tok.batch_decode.return_value = ["ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ।"]
        mock_tok_cls.return_value = mock_tok
        mock_model_cls.return_value = MagicMock()

        translator = PunjabiTranslator(device="cpu")
        res_short = translator.translate(short_input)
        assert len(res_short) > 0

        mock_tok.batch_decode.return_value = ["ਕੱਲ੍ਹ ਸਵੇਰੇ ਜਦੋਂ ਮੈਂ ਦਫ਼ਤਰ ਜਾ ਰਿਹਾ ਸੀ ਤਾਂ ਮੈਂ ਦੇਖਿਆ ਕਿ ਕਈ ਨਵੀਆਂ ਦੁਕਾਨਾਂ ਖੁੱਲ੍ਹੀਆਂ ਸਨ।"]
        res_long = translator.translate(long_input)
        assert len(res_long) > 0


def test_multiple_consecutive_requests():
    """Translator must reliably serve multiple sequential requests without state leakage."""
    inputs = [
        "What is your name?",
        "Where do you live?",
        "How is the weather today?",
        "Can you help me?",
    ]
    expected_outputs = [
        "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?",
        "ਤੁਸੀਂ ਕਿੱਥੇ ਰਹਿੰਦੇ ਹੋ?",
        "ਅੱਜ ਮੌਸਮ ਕਿਵੇਂ ਹੈ?",
        "ਕੀ ਤੁਸੀਂ ਮੇਰੀ ਮਦਦ ਕਰ ਸਕਦੇ ਹੋ?",
    ]

    with patch("hrmt.translate.AutoTokenizer.from_pretrained") as mock_tok_cls, \
         patch("hrmt.translate.AutoModelForSeq2SeqLM.from_pretrained") as mock_model_cls:
        mock_tok = MagicMock()
        mock_tok.lang_code_to_id = {"pan_Guru": 256138}
        mock_tok.return_value = {"input_ids": [[1, 2, 3]]}
        mock_tok.batch_decode.side_effect = [[out] for out in expected_outputs]
        mock_tok_cls.return_value = mock_tok
        mock_model_cls.return_value = MagicMock()

        translator = PunjabiTranslator(device="cpu")
        for inp, exp in zip(inputs, expected_outputs):
            res = translator.translate(inp)
            assert res == exp


def test_dataset_loading_and_preprocessing_pipeline(tmp_path):
    """End-to-end dataset pipeline test: raw input -> clean splits -> verification."""
    raw_csv = tmp_path / "raw_pairs.csv"
    pairs = [
        {"english": "Where are you going?", "punjabi": "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", "source": "test", "verified": True},
        {"english": "What is your name?", "punjabi": "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?", "source": "test", "verified": True},
        {"english": "I am fine.", "punjabi": "ਮੈਂ ਠੀਕ ਹਾਂ।", "source": "test", "verified": True},
        {"english": "Come here quickly.", "punjabi": "ਇੱਥੇ ਜਲਦੀ ਆਓ।", "source": "test", "verified": True},
        {"english": "Where are you going?", "punjabi": "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", "source": "test", "verified": True},  # Duplicate
    ]
    pd.DataFrame(pairs).to_csv(raw_csv, index=False, encoding="utf-8")

    out_dir = tmp_path / "processed"
    config = load_config()

    report = build_pipeline(
        config=config,
        custom_data_path=raw_csv,
        output_dir=out_dir,
    )

    # 1 duplicate dropped
    assert report["counts"]["dropped_duplicates"] == 1
    assert report["counts"]["final_clean_samples"] == 4

    # Output files exist and contain valid Gurmukhi
    train_df = pd.read_csv(out_dir / "train.csv")
    assert "english" in train_df.columns
    assert "punjabi" in train_df.columns
    for text in train_df["punjabi"]:
        assert GURMUKHI_REGEX.search(text)
