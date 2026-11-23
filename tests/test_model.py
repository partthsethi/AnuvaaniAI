"""Unit tests for model utilities, LoRA configuration, and parameter counting."""

from unittest.mock import MagicMock
import pytest
from hrmt.config import LoRAConfig, ModelConfig
from hrmt.model import get_target_lang_id, print_trainable_parameters


def test_get_target_lang_id():
    """Verify target language ID lookup for NLLB tokenizer for Punjabi (pan_Guru)."""
    mock_tokenizer = MagicMock()
    mock_tokenizer.lang_code_to_id = {"pan_Guru": 250020, "eng_Latn": 250001}
    mock_tokenizer.bos_token_id = None
    mock_tokenizer.convert_tokens_to_ids.return_value = -1

    token_id = get_target_lang_id(mock_tokenizer, "pan_Guru")
    assert token_id == 250020

    with pytest.raises(ValueError, match="not recognized"):
        get_target_lang_id(mock_tokenizer, "non_existent_lang")


def test_print_trainable_parameters():
    """Verify trainable parameter counting logic."""
    import torch
    import torch.nn as nn

    class SimpleSeq2Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(10, 10)
            self.decoder = nn.Linear(10, 10)

    model = SimpleSeq2Seq()
    # Freeze encoder
    for param in model.encoder.parameters():
        param.requires_grad = False

    trainable, total, pct = print_trainable_parameters(model)
    assert total == 220  # (10*10 + 10) * 2 = 220
    assert trainable == 110  # Only decoder
    assert abs(pct - 50.0) < 1e-4
