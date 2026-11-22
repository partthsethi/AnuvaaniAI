"""Training entrypoint for fine-tuning NLLB on English -> Haryanvi translation."""

import argparse
import inspect
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple
import numpy as np

import sacrebleu
import torch
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from hrmt.config import AppConfig, load_config
from hrmt.data.build import build_pipeline
from hrmt.data.dataset import get_data_collator, prepare_datasets
from hrmt.model import get_target_lang_id, load_model, load_tokenizer
from hrmt.utils import get_device, set_seed, setup_logger

logger = setup_logger(__name__)


def build_compute_metrics(tokenizer: Any, metric_primary: str = "chrf_pp"):
    """Factory creating the compute_metrics function for Seq2SeqTrainer."""

    def compute_metrics(eval_preds: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        # Replace -100 with pad token id for decoding
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Strip whitespace
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]

        # Compute chrF++ (word_order=2)
        chrf_pp = sacrebleu.corpus_chrf(
            decoded_preds,
            decoded_labels,
            word_order=2,
        ).score

        # Compute BLEU
        bleu = sacrebleu.corpus_bleu(
            decoded_preds,
            decoded_labels,
        ).score

        return {
            "chrf_pp": round(chrf_pp, 4),
            "bleu": round(bleu, 4),
        }

    return compute_metrics


def train(
    config: Optional[AppConfig] = None,
    smoke: bool = False,
    data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> str:
    """Execute model training loop.

    Args:
        config: AppConfig object.
        smoke: If True, executes short ~20-step smoke training run on CPU/placeholder.
        data_dir: Optional path to processed data directory.
        output_dir: Optional override for checkpoint saving directory.

    Returns:
        Path to the saved best adapter / model checkpoint.
    """
    if config is None:
        config = load_config()

    set_seed(config.training.seed)
    device = get_device()
    use_cuda = torch.cuda.is_available() and not smoke

    logger.info("Running training (smoke=%s, device=%s, cuda=%s)", smoke, device, use_cuda)

    # 1. Ensure processed dataset exists (auto-build if missing)
    processed_dir = Path(data_dir or config.data.processed_dir)
    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "val.csv"

    if not train_path.exists():
        logger.info("Processed data not found at '%s'. Auto-running data build pipeline...", processed_dir)
        build_pipeline(config=config, use_placeholder=True, output_dir=processed_dir)

    # 2. Tokenizer and Model
    tokenizer = load_tokenizer(
        model_name_or_path=config.model.name_or_path,
        src_lang=config.model.src_lang,
        tgt_lang=config.model.tgt_lang,
    )

    forced_bos_token_id = get_target_lang_id(tokenizer, config.model.tgt_lang)
    logger.info("Target tag '%s' -> forced_bos_token_id: %d", config.model.tgt_lang, forced_bos_token_id)

    model = load_model(
        model_config=config.model,
        lora_config=config.lora,
        is_trainable=True,
    )
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.forced_bos_token_id = forced_bos_token_id
    if (
        hasattr(model, "base_model")
        and hasattr(model.base_model, "generation_config")
        and model.base_model.generation_config is not None
    ):
        model.base_model.generation_config.forced_bos_token_id = forced_bos_token_id

    # 3. Datasets & Collator
    tokenized_datasets = prepare_datasets(
        tokenizer=tokenizer,
        model_config=config.model,
        data_config=config.data,
        train_path=train_path,
        val_path=val_path,
    )

    data_collator = get_data_collator(
        tokenizer=tokenizer,
        model=model,
        pad_to_multiple_of=8 if use_cuda else None,
    )

    # 4. Training Arguments
    run_output_dir = Path(output_dir or config.training.output_dir)
    if smoke:
        run_output_dir = run_output_dir / "smoke_run"
    run_output_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        num_epochs = config.smoke_test.num_train_epochs
        max_steps = config.smoke_test.max_steps
        train_batch_size = config.smoke_test.per_device_train_batch_size
        eval_batch_size = config.smoke_test.per_device_eval_batch_size
        grad_accum = config.smoke_test.gradient_accumulation_steps
        eval_strategy = "steps"
        eval_steps = config.smoke_test.eval_steps
        save_strategy = "steps"
        save_steps = config.smoke_test.save_steps
        fp16 = False
    else:
        num_epochs = config.training.num_train_epochs
        max_steps = -1
        train_batch_size = config.training.per_device_train_batch_size
        eval_batch_size = config.training.per_device_eval_batch_size
        grad_accum = config.training.gradient_accumulation_steps
        eval_strategy = config.training.evaluation_strategy
        eval_steps = 100
        save_strategy = config.training.save_strategy
        save_steps = 100
        fp16 = use_cuda

    has_val = (
        "validation" in tokenized_datasets
        and len(tokenized_datasets["validation"]) > 0
    )
    can_load_best = (
        has_val
        and (eval_strategy == save_strategy)
        and (eval_strategy != "no")
    )

    sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    args_dict = {
        "output_dir": str(run_output_dir),
        "learning_rate": config.training.learning_rate,
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "warmup_ratio": config.training.warmup_ratio,
        "weight_decay": config.training.weight_decay,
        "predict_with_generate": True,
        "generation_max_length": config.model.max_target_length,
        "generation_num_beams": config.training.generation_num_beams,
        "fp16": fp16,
        "eval_strategy": eval_strategy if "eval_strategy" in sig else None,
        "evaluation_strategy": eval_strategy if "evaluation_strategy" in sig else None,
        "eval_steps": eval_steps if eval_strategy == "steps" else None,
        "save_strategy": save_strategy,
        "save_steps": save_steps if save_strategy == "steps" else None,
        "save_total_limit": config.training.save_total_limit,
        "load_best_model_at_end": can_load_best,
        "metric_for_best_model": config.training.metric_for_best_model,
        "greater_is_better": config.training.greater_is_better,
        "logging_steps": 5 if smoke else 10,
        "logging_dir": (
            str(Path(config.training.logging_dir) / ("smoke" if smoke else "train"))
            if "logging_dir" in sig
            else None
        ),
        "report_to": "none",
        "seed": config.training.seed,
    }
    valid_args = {k: v for k, v in args_dict.items() if v is not None and k in sig}
    training_args = Seq2SeqTrainingArguments(**valid_args)

    # 5. Callbacks
    callbacks = []
    if not smoke and "validation" in tokenized_datasets:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=config.training.early_stopping_patience
            )
        )

    compute_metrics_fn = build_compute_metrics(
        tokenizer,
        metric_primary=config.training.metric_for_best_model,
    )

    # 6. Initialize Seq2SeqTrainer with processing_class fallback support
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_datasets["train"],
        "eval_dataset": tokenized_datasets.get("validation"),
        "data_collator": data_collator,
        "compute_metrics": compute_metrics_fn,
        "callbacks": callbacks,
    }

    # Inspect Seq2SeqTrainer.__init__ parameter names
    trainer_init_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "processing_class" in trainer_init_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    # 7. Execute training
    logger.info("Starting training loop...")
    train_result = trainer.train()

    # 8. Save best model / adapter
    best_adapter_path = run_output_dir / "best_adapter"
    best_adapter_path.mkdir(parents=True, exist_ok=True)
    logger.info("Saving best adapter / model to '%s'", best_adapter_path)
    trainer.save_model(str(best_adapter_path))
    tokenizer.save_pretrained(str(best_adapter_path))

    logger.info("Training complete! Train loss: %.4f", train_result.training_loss)
    return str(best_adapter_path)
