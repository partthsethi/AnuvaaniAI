"""Dataset loading, tokenization, and dynamic collators."""

from pathlib import Path
from typing import Any, Dict, Optional, Union
import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import DataCollatorForSeq2Seq

from hrmt.config import DataConfig, ModelConfig
from hrmt.data.schema import validate_dataframe


def load_dataset_from_splits(
    train_path: Union[str, Path],
    val_path: Optional[Union[str, Path]] = None,
    test_path: Optional[Union[str, Path]] = None,
) -> DatasetDict:
    """Load train, val, and test CSV files into HuggingFace DatasetDict."""
    splits = {}

    train_p = Path(train_path)
    if not train_p.exists():
        raise FileNotFoundError(f"Train split not found at: {train_p}")

    train_df = pd.read_csv(train_p, encoding="utf-8")
    splits["train"] = Dataset.from_pandas(validate_dataframe(train_df))

    if val_path:
        val_p = Path(val_path)
        if val_p.exists():
            val_df = pd.read_csv(val_p, encoding="utf-8")
            splits["validation"] = Dataset.from_pandas(validate_dataframe(val_df))

    if test_path:
        test_p = Path(test_path)
        if test_p.exists():
            test_df = pd.read_csv(test_p, encoding="utf-8")
            splits["test"] = Dataset.from_pandas(validate_dataframe(test_df))

    return DatasetDict(splits)


def preprocess_batch(
    batch: Dict[str, list],
    tokenizer: Any,
    max_source_length: int = 128,
    max_target_length: int = 128,
    src_lang: str = "eng_Latn",
    tgt_lang: str = "pan_Guru",
) -> Dict[str, Any]:
    """Tokenize source (English) and target (Punjabi) sequences."""
    # Ensure source lang tag
    if hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = src_lang

    inputs = batch["english"] if "english" in batch else batch["en"]
    targets = (
        batch["punjabi"]
        if "punjabi" in batch
        else (batch["pa"] if "pa" in batch else batch["hr"])
    )

    # Tokenize source
    model_inputs = tokenizer(
        inputs,
        max_length=max_source_length,
        truncation=True,
    )

    # Tokenize target using text_target
    if hasattr(tokenizer, "tgt_lang"):
        tokenizer.tgt_lang = tgt_lang

    labels = tokenizer(
        text_target=targets,
        max_length=max_target_length,
        truncation=True,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def prepare_datasets(
    tokenizer: Any,
    model_config: ModelConfig,
    data_config: DataConfig,
    train_path: Optional[Union[str, Path]] = None,
    val_path: Optional[Union[str, Path]] = None,
) -> DatasetDict:
    """Load splits and return tokenized DatasetDict ready for Seq2SeqTrainer."""
    processed_dir = Path(data_config.processed_dir)
    tr_path = train_path or (processed_dir / "train.csv")
    va_path = val_path or (processed_dir / "val.csv")

    raw_datasets = load_dataset_from_splits(train_path=tr_path, val_path=va_path)

    tokenized_datasets = raw_datasets.map(
        lambda batch: preprocess_batch(
            batch,
            tokenizer=tokenizer,
            max_source_length=model_config.max_source_length,
            max_target_length=model_config.max_target_length,
            src_lang=model_config.src_lang,
            tgt_lang=model_config.tgt_lang,
        ),
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
    )

    return tokenized_datasets


def get_data_collator(
    tokenizer: Any,
    model: Any = None,
    pad_to_multiple_of: Optional[int] = None,
) -> DataCollatorForSeq2Seq:
    """Return DataCollatorForSeq2Seq with dynamic padding and label masking."""
    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=pad_to_multiple_of,
        label_pad_token_id=-100,
    )
