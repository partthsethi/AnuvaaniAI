"""Unit tests for training loop and smoke testing."""

from pathlib import Path
import pytest
from hrmt.config import load_config
from hrmt.train import train


def test_smoke_training_loop(tmp_path):
    """Test that smoke training runs on CPU and saves an adapter."""
    config = load_config()
    # Use tiny nllb architecture for ultra-fast local unit test execution
    config.model.name_or_path = "hf-internal-testing/tiny-random-nllb"
    config.smoke_test.max_steps = 2
    config.smoke_test.save_steps = 2
    config.smoke_test.eval_steps = 2

    out_dir = tmp_path / "smoke_checkpoints"

    best_adapter_path = train(
        config=config,
        smoke=True,
        output_dir=str(out_dir),
    )

    adapter_p = Path(best_adapter_path)
    assert adapter_p.exists()
    assert (adapter_p / "adapter_config.json").exists()
    assert (adapter_p / "adapter_model.safetensors").exists() or (adapter_p / "adapter_model.bin").exists()
