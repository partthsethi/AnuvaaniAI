"""Unit tests for inference translator."""

from unittest.mock import MagicMock, patch
import pytest
from hrmt.translate import HaryanviTranslator


@patch("hrmt.translate.AutoTokenizer.from_pretrained")
@patch("hrmt.translate.AutoModelForSeq2SeqLM.from_pretrained")
def test_translator_returns_non_empty_string(mock_model_cls, mock_tok_cls):
    """Test translator handles single string and batch inputs cleanly."""
    mock_tok = MagicMock()
    mock_tok.lang_code_to_id = {"hin_Deva": 250004}
    mock_tok.return_value = {"input_ids": [[1, 2, 3]]}
    mock_tok.batch_decode.return_value = ["कड़े जा रह्या सै?"]
    mock_tok_cls.return_value = mock_tok

    mock_model = MagicMock()
    mock_model.generate.return_value = [[1, 2, 3]]
    mock_model_cls.return_value = mock_model

    translator = HaryanviTranslator(model_name_or_path="dummy-model", device="cpu")

    result = translator.translate("Where are you going?")
    assert isinstance(result, str)
    assert len(result) > 0
    assert result == "कड़े जा रह्या सै?"

    # Batch test
    mock_tok.batch_decode.return_value = ["कड़े जा रह्या सै?", "थारा नाम के सै?"]
    batch_results = translator.translate(["Where are you going?", "What is your name?"])
    assert isinstance(batch_results, list)
    assert len(batch_results) == 2
