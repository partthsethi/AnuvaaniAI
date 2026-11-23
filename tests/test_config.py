"""Unit tests for HRMT configuration."""

from pathlib import Path
import pytest

from hrmt.config import load_config, AppConfig


def test_default_config_loading():
    """Test that default.yaml loads into AppConfig with correct types and values."""
    config = load_config()
    assert isinstance(config, AppConfig)

    # Model checks
    assert config.model.name_or_path == "facebook/nllb-200-distilled-600M"
    assert config.model.src_lang == "eng_Latn"
    assert config.model.tgt_lang == "pan_Guru"
    assert config.model.max_source_length == 128
    assert config.model.max_target_length == 128

    # LoRA checks
    assert config.lora.enabled is True
    assert config.lora.r == 16
    assert config.lora.lora_alpha == 32
    assert config.lora.lora_dropout == 0.05
    assert set(config.lora.target_modules) == {"q_proj", "k_proj", "v_proj", "out_proj"}
    assert config.lora.full_finetune is False

    # Training checks
    assert config.training.learning_rate == 3.0e-4
    assert config.training.metric_for_best_model == "chrf_pp"
    assert config.training.greater_is_better is True

    # Smoke test checks
    assert config.smoke_test.max_steps == 20

    # Data checks
    assert config.data.train_split == 0.8
    assert config.data.val_split == 0.1
    assert config.data.test_split == 0.1
    assert config.data.max_test_samples == 500


def test_missing_config_raises_error(tmp_path):
    """Test that specifying a non-existent configuration file raises FileNotFoundError."""
    non_existent = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(non_existent)


def test_extra_unknown_keys_in_config(tmp_path):
    """Extra unexpected keys in YAML should be ignored gracefully without crash."""
    yaml_content = """
model:
  name_or_path: "facebook/nllb-200-distilled-600M"
  extra_unrecognized_key: "ignore_me"
training:
  learning_rate: 0.0001
  unknown_flag: true
"""
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text(yaml_content, encoding="utf-8")

    loaded = load_config(cfg_file)
    assert loaded.model.name_or_path == "facebook/nllb-200-distilled-600M"
    assert loaded.training.learning_rate == 0.0001
