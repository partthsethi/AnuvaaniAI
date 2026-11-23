"""Unit tests for inference translator and multilingual translation."""

from unittest.mock import MagicMock, patch
import pytest
from hrmt.config import resolve_lang_code, resolve_lang_name, resolve_lang_iso, SUPPORTED_LANGUAGES
from hrmt.translate import HaryanviTranslator, MultilingualTranslator, PunjabiTranslator


@patch("hrmt.translate.AutoTokenizer.from_pretrained")
@patch("hrmt.translate.AutoModelForSeq2SeqLM.from_pretrained")
def test_translator_returns_non_empty_string(mock_model_cls, mock_tok_cls):
    """Test translator handles single string and batch inputs cleanly for Punjabi."""
    mock_tok = MagicMock()
    mock_tok.lang_code_to_id = {"pan_Guru": 250020, "hin_Deva": 250015, "eng_Latn": 250001}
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
    assert isinstance(translator, MultilingualTranslator)


@patch("hrmt.translate.AutoTokenizer.from_pretrained")
@patch("hrmt.translate.AutoModelForSeq2SeqLM.from_pretrained")
def test_multilingual_directions(mock_model_cls, mock_tok_cls):
    """Test multilingual translation across Hindi, English, and Punjabi."""
    mock_tok = MagicMock()
    mock_tok.lang_code_to_id = {"pan_Guru": 250020, "hin_Deva": 250015, "eng_Latn": 250001}
    mock_tok.return_value = {"input_ids": [[1, 2, 3]]}
    mock_tok_cls.return_value = mock_tok

    mock_model = MagicMock()
    mock_model.generate.return_value = [[1, 2, 3]]
    mock_model_cls.return_value = mock_model

    translator = MultilingualTranslator(model_name_or_path="dummy-model", device="cpu")

    # 1. Hindi -> English
    mock_tok.batch_decode.return_value = ["Where are you going?"]
    hi_en = translator.translate("आप कहाँ जा रहे हैं?", src_lang="Hindi", tgt_lang="English")
    assert hi_en == "Where are you going?"

    # 2. English -> Hindi
    mock_tok.batch_decode.return_value = ["आप कहाँ जा रहे हैं?"]
    en_hi = translator.translate("Where are you going?", src_lang="eng_Latn", tgt_lang="hin_Deva")
    assert "जा रहे हैं" in en_hi

    # 3. Hindi -> Punjabi
    mock_tok.batch_decode.return_value = ["ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?"]
    hi_pa = translator.translate("आप कहाँ जा रहे हैं?", src_lang="hi", tgt_lang="pa")
    assert "ਕਿੱਥੇ" in hi_pa

    # 4. Punjabi -> Hindi
    mock_tok.batch_decode.return_value = ["आप कहाँ जा रहे हैं?"]
    pa_hi = translator.translate("ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", src_lang="pan_Guru", tgt_lang="hin_Deva")
    assert "कहाँ" in pa_hi

    # 5. Identity translation (src == tgt): should return input text directly without model call
    same = translator.translate("नमस्ते दुनिया", src_lang="Hindi", tgt_lang="Hindi")
    assert same == "नमस्ते दुनिया"


def test_language_resolution():
    """Verify robust resolution of language names, ISO codes, and NLLB codes."""
    assert resolve_lang_code("Hindi") == "hin_Deva"
    assert resolve_lang_code("hi") == "hin_Deva"
    assert resolve_lang_code("hin_Deva") == "hin_Deva"

    assert resolve_lang_code("English") == "eng_Latn"
    assert resolve_lang_code("en") == "eng_Latn"
    assert resolve_lang_code("eng_Latn") == "eng_Latn"

    assert resolve_lang_code("Punjabi") == "pan_Guru"
    assert resolve_lang_code("pa") == "pan_Guru"
    assert resolve_lang_code("pan_Guru") == "pan_Guru"

    assert resolve_lang_name("hin_Deva") == "Hindi"
    assert resolve_lang_name("hi") == "Hindi"
    assert resolve_lang_iso("hin_Deva") == "hi"
    assert resolve_lang_iso("English") == "en"
    assert resolve_lang_iso("pan_Guru") == "pa"
