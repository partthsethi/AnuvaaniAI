"""Configuration management for HRMT."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class ModelConfig:
    name_or_path: str = "facebook/nllb-200-distilled-600M"
    src_lang: str = "eng_Latn"
    tgt_lang: str = "pan_Guru"
    max_source_length: int = 128
    max_target_length: int = 128


@dataclass
class LoRAConfig:
    enabled: bool = True
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "out_proj"]
    )
    bias: str = "none"
    task_type: str = "SEQ_2_SEQ_LM"
    full_finetune: bool = False


@dataclass
class TrainingConfig:
    output_dir: str = "runs/checkpoints"
    logging_dir: str = "runs/logs"
    learning_rate: float = 3.0e-4
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    predict_with_generate: bool = True
    fp16: bool = False
    generation_num_beams: int = 4
    evaluation_strategy: str = "epoch"
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "chrf_pp"
    greater_is_better: bool = True
    early_stopping_patience: int = 3
    seed: int = 42


@dataclass
class SmokeTestConfig:
    num_train_epochs: int = 1
    max_steps: int = 20
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    save_steps: int = 10
    eval_steps: int = 10


@dataclass
class DataConfig:
    placeholder_path: str = "data/placeholder/placeholder_pairs_punjabi.csv"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    feedback_path: str = "data/feedback/corrections.jsonl"
    orthography_mapping_path: str = "configs/orthography_mapping.yaml"
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    max_test_samples: int = 500
    min_length: int = 1
    max_length: int = 200
    min_char_length: int = 1
    max_length_ratio: float = 3.5


@dataclass
class EvaluationConfig:
    metric_primary: str = "chrf_pp"
    metric_secondary: str = "bleu"
    error_analysis_top_n: int = 50
    human_eval_sample_size: int = 100
    results_dir: str = "runs/eval_results"


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    smoke_test: SmokeTestConfig = field(default_factory=SmokeTestConfig)
    data: DataConfig = field(default_factory=DataConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def _deep_merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base."""
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def _init_dataclass(cls: Any, d: Optional[Dict[str, Any]] = None) -> Any:
    """Initialize a dataclass instance filtering out unexpected keys."""
    if not isinstance(d, dict):
        return cls()
    import dataclasses
    valid_fields = {f.name for f in dataclasses.fields(cls)}
    filtered = {k: v for k, v in d.items() if k in valid_fields}
    return cls(**filtered)


# Supported Languages & Language Mapping
SUPPORTED_LANGUAGES: Dict[str, Dict[str, Any]] = {
    "English": {
        "name": "English",
        "nllb_code": "eng_Latn",
        "iso": "en",
        "script": "Latin",
        "char_regex": r"[a-zA-Z]",
        "danda_punct": False,
        "sample": "Where are you going?",
        "placeholder": "Enter English text here...",
    },
    "Hindi": {
        "name": "Hindi",
        "nllb_code": "hin_Deva",
        "iso": "hi",
        "script": "Devanagari",
        "char_regex": r"[\u0900-\u097F]",
        "danda_punct": True,
        "sample": "आप कहाँ जा रहे हैं?",
        "placeholder": "यहाँ हिन्दी में लिखें...",
    },
    "Punjabi": {
        "name": "Punjabi",
        "nllb_code": "pan_Guru",
        "iso": "pa",
        "script": "Gurmukhi",
        "char_regex": r"[\u0A00-\u0A7F]",
        "danda_punct": True,
        "sample": "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?",
        "placeholder": "ਇੱਥੇ ਪੰਜਾਬੀ ਵਿੱਚ ਲਿਖੋ...",
    },
}

CODE_TO_LANG: Dict[str, str] = {
    "eng_Latn": "English",
    "hin_Deva": "Hindi",
    "pan_Guru": "Punjabi",
    "en": "English",
    "hi": "Hindi",
    "pa": "Punjabi",
    "hr": "Hindi",
}

NAME_TO_CODE: Dict[str, str] = {
    "english": "eng_Latn",
    "hindi": "hin_Deva",
    "punjabi": "pan_Guru",
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "pa": "pan_Guru",
    "eng_latn": "eng_Latn",
    "hin_deva": "hin_Deva",
    "pan_guru": "pan_Guru",
}


def resolve_lang_code(identifier: str) -> str:
    """Resolve language name, ISO code, or NLLB code to official NLLB code."""
    clean = str(identifier).strip()
    clean_lower = clean.lower()
    if clean_lower in NAME_TO_CODE:
        return NAME_TO_CODE[clean_lower]
    for lang_info in SUPPORTED_LANGUAGES.values():
        if clean == lang_info["nllb_code"]:
            return lang_info["nllb_code"]
    return clean


def resolve_lang_name(identifier: str) -> str:
    """Resolve identifier to standard display name ('English', 'Hindi', 'Punjabi')."""
    code = resolve_lang_code(identifier)
    return CODE_TO_LANG.get(code, identifier.capitalize())


def resolve_lang_iso(identifier: str) -> str:
    """Resolve identifier to two-letter ISO code ('en', 'hi', 'pa')."""
    name = resolve_lang_name(identifier)
    if name in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[name]["iso"]
    code = resolve_lang_code(identifier)
    return code.split("_")[0] if "_" in code else code


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    """Load configuration from a YAML file into an AppConfig instance.

    Args:
        config_path: Path to the YAML file. Defaults to configs/default.yaml if None.

    Returns:
        AppConfig populated with YAML values merged over defaults.
    """
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    model_cfg = _init_dataclass(ModelConfig, data.get("model", {}))
    lora_cfg = _init_dataclass(LoRAConfig, data.get("lora", {}))
    training_cfg = _init_dataclass(TrainingConfig, data.get("training", {}))
    smoke_cfg = _init_dataclass(SmokeTestConfig, data.get("smoke_test", {}))
    data_cfg = _init_dataclass(DataConfig, data.get("data", {}))
    eval_cfg = _init_dataclass(EvaluationConfig, data.get("evaluation", {}))

    return AppConfig(
        model=model_cfg,
        lora=lora_cfg,
        training=training_cfg,
        smoke_test=smoke_cfg,
        data=data_cfg,
        evaluation=eval_cfg,
    )
