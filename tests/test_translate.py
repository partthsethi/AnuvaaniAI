"""Unit tests for inference translator."""

from unittest.mock import MagicMock, patch
import pytest
from hrmt.translate import HaryanviTranslator, PunjabiTranslator


@patch("hrmt.translate.AutoTokenizer.from_pretrained")
@patch("hrmt.translate.AutoModelForSeq2SeqLM.from_pretrained")
def test_translator_returns_non_empty_string(mock_model_cls, mock_tok_cls):
    """Test translator handles single string and batch inputs cleanly for Punjabi."""
    mock_tok = MagicMock()
    mock_tok.lang_code_to_id = {"pan_Guru": 250020}
    mock_tok.return_value = {"input_ids": [[1, 2, 3]]}
    mock_tok.batch_decode.return_value = ["ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?"]
    mock_tok_cls.return_value = mock_tok

    mock_model = MagicMock()
    mock_model.generate.return_value = [[1, 2, 3]]
    mock_model_cls.return_value = mock_model

    translator = PunjabiTranslator(model_name_or_path="dummy-model", device="cpu")

    result = translator.translate("Where are you going?")
    assert isinstance(result, str)
    assert len(result) > 0
    assert result == "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?"

    # Batch test
    mock_tok.batch_decode.return_value = ["ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?"]
    batch_results = translator.translate(["Where are you going?", "What is your name?"])
    assert isinstance(batch_results, list)
    assert len(batch_results) == 2

    # Backward compatibility alias test
    legacy_translator = HaryanviTranslator(model_name_or_path="dummy-model", device="cpu")
    assert isinstance(legacy_translator, PunjabiTranslator)
