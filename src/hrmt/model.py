"""Model loading, tokenizer configuration, and LoRA setup."""

from pathlib import Path
from typing import Any, Optional, Tuple, Union

from hrmt.config import AppConfig, LoRAConfig, ModelConfig
from hrmt.utils import setup_logger

logger = setup_logger(__name__)


def load_tokenizer(
    model_name_or_path: str,
    src_lang: str = "eng_Latn",
    tgt_lang: str = "pan_Guru",
):
    """Load NLLB/HuggingFace tokenizer and configure language tags."""
    from transformers import AutoTokenizer

    logger.info("Loading tokenizer from '%s' (src: %s, tgt: %s)", model_name_or_path, src_lang, tgt_lang)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )
    return tokenizer


def get_target_lang_id(tokenizer: Any, tgt_lang: str = "pan_Guru") -> int:
    """Retrieve target language token ID for forced_bos_token_id."""
    if hasattr(tokenizer, "lang_code_to_id") and isinstance(tokenizer.lang_code_to_id, dict):
        if tgt_lang in tokenizer.lang_code_to_id:
            return tokenizer.lang_code_to_id[tgt_lang]
    if hasattr(tokenizer, "convert_tokens_to_ids") and callable(tokenizer.convert_tokens_to_ids):
        unk_id = getattr(tokenizer, "unk_token_id", -1)
        token_id = tokenizer.convert_tokens_to_ids(tgt_lang)
        if isinstance(token_id, int) and token_id != unk_id and token_id >= 0:
            return token_id
    # Fallback for test/mock tokenizers or architectures without specific tag
    if hasattr(tokenizer, "bos_token_id") and isinstance(tokenizer.bos_token_id, int) and tokenizer.bos_token_id >= 0:
        logger.warning("Target lang tag '%s' not in vocab; falling back to bos_token_id (%d)", tgt_lang, tokenizer.bos_token_id)
        return tokenizer.bos_token_id
    raise ValueError(f"Language tag '{tgt_lang}' not recognized by tokenizer.")


def print_trainable_parameters(model: Any) -> Tuple[int, int, float]:
    """Calculate and log the number of trainable vs total parameters."""
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    pct = 100 * trainable_params / all_param if all_param > 0 else 0.0
    logger.info(
        "Trainable params: %d || All params: %d || Trainable %%: %.4f",
        trainable_params,
        all_param,
        pct,
    )
    return trainable_params, all_param, pct


def load_model(
    model_config: ModelConfig,
    lora_config: Optional[LoRAConfig] = None,
    is_trainable: bool = True,
):
    """Load base Seq2Seq model and optionally apply LoRA adapter.

    Args:
        model_config: ModelConfig containing name_or_path, src_lang, tgt_lang.
        lora_config: Optional LoRAConfig for parameter-efficient fine-tuning.
        is_trainable: Whether the model will be trained.

    Returns:
        The configured model (base or PeftModel).
    """
    from transformers import AutoModelForSeq2SeqLM

    logger.info("Loading base model from '%s'", model_config.name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_config.name_or_path)

    # Apply LoRA if requested and full fine-tuning is False
    if lora_config and lora_config.enabled and not lora_config.full_finetune and is_trainable:
        from peft import LoraConfig, TaskType, get_peft_model

        peft_config = LoraConfig(
            r=lora_config.r,
            lora_alpha=lora_config.lora_alpha,
            lora_dropout=lora_config.lora_dropout,
            target_modules=lora_config.target_modules,
            bias=lora_config.bias,
            task_type=TaskType.SEQ_2_SEQ_LM,
        )
        logger.info("Applying LoRA adapter (r=%d, alpha=%d, modules=%s)", lora_config.r, lora_config.lora_alpha, lora_config.target_modules)
        model = get_peft_model(model, peft_config)
        print_trainable_parameters(model)
    else:
        logger.info("Loaded model in full fine-tuning / evaluation mode.")
        if is_trainable:
            print_trainable_parameters(model)

    return model


def merge_and_save_lora(
    base_model_path: str,
    adapter_path: Union[str, Path],
    output_path: Union[str, Path],
    tokenizer_name_or_path: Optional[str] = None,
) -> None:
    """Merge LoRA adapter weights into base model and save merged model to disk."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from peft import PeftModel

    logger.info("Merging LoRA adapter from '%s' into base '%s'...", adapter_path, base_model_path)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_path)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))

    merged_model = peft_model.merge_and_unload()
    out_p = Path(output_path)
    out_p.mkdir(parents=True, exist_ok=True)

    merged_model.save_pretrained(out_p)

    tok_path = tokenizer_name_or_path or base_model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    tokenizer.save_pretrained(out_p)
    logger.info("Successfully saved merged model and tokenizer to '%s'", out_p)
