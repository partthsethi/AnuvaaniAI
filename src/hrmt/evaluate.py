"""Evaluation pipeline: baseline comparison, chrF++/BLEU metrics, error analysis, and human eval export."""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import sacrebleu
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel

from hrmt.config import AppConfig, load_config
from hrmt.model import get_target_lang_id, load_tokenizer
from hrmt.utils import get_device, setup_logger

logger = setup_logger(__name__)


def generate_translations(
    model: Any,
    tokenizer: Any,
    texts: List[str],
    tgt_lang: str = "pan_Guru",
    batch_size: int = 8,
    num_beams: int = 4,
    max_length: int = 128,
    device: Optional[torch.device] = None,
) -> List[str]:
    """Generate translations for a list of English sentences."""
    if device is None:
        device = get_device()

    model = model.to(device)
    model.eval()

    forced_bos_token_id = get_target_lang_id(tokenizer, tgt_lang)
    translations: List[str] = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        tokenizer.src_lang = "eng_Latn"
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        if hasattr(inputs, "to"):
            inputs = inputs.to(device)
        elif isinstance(inputs, dict):
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            generated_tokens = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                num_beams=num_beams,
                max_length=max_length,
            )

        decoded = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        translations.extend([t.strip() for t in decoded])

    return translations


def compute_metrics(
    hypotheses: List[str],
    references: List[str],
) -> Dict[str, float]:
    """Compute corpus-level chrF++ (word_order=2) and BLEU."""
    refs = [[r] for r in references]

    chrf_res = sacrebleu.corpus_chrf(hypotheses, refs, word_order=2)
    bleu_res = sacrebleu.corpus_bleu(hypotheses, refs)

    return {
        "chrf_pp": round(chrf_res.score, 4),
        "bleu": round(bleu_res.score, 4),
    }


def compute_sentence_chrf(hyp: str, ref: str) -> float:
    """Compute sentence-level chrF++."""
    res = sacrebleu.sentence_chrf(hyp, [ref], word_order=2)
    return round(res.score, 4)


def perform_error_analysis(
    df: pd.DataFrame,
    top_n: int = 50,
) -> Dict[str, Any]:
    """Analyze worst-performing sentences bucketed by error categories."""
    # Sort by fine-tuned chrF score ascending
    worst_df = df.sort_values(by="finetuned_chrf", ascending=True).head(top_n).copy()

    # Category counters
    buckets = {
        "short_sentences (< 5 words)": 0,
        "medium_sentences (5-15 words)": 0,
        "long_sentences (> 15 words)": 0,
        "questions (contains '?')": 0,
        "contains_numbers (digits)": 0,
        "untranslated_latin_words": 0,
    }

    latin_regex = re.compile(r"[a-zA-Z]{2,}")
    examples_by_bucket: Dict[str, List[Dict[str, Any]]] = {k: [] for k in buckets}

    for _, row in worst_df.iterrows():
        src_text = row["english"] if "english" in row else row["en"]
        tgt_text = row["punjabi"] if "punjabi" in row else (row["pa"] if "pa" in row else row["hr"])
        en_words = len(str(src_text).split())
        sample_meta = {
            "en": src_text,
            "ref": tgt_text,
            "finetuned": row["finetuned_output"],
            "chrf": row["finetuned_chrf"],
        }

        if en_words < 5:
            buckets["short_sentences (< 5 words)"] += 1
            if len(examples_by_bucket["short_sentences (< 5 words)"]) < 3:
                examples_by_bucket["short_sentences (< 5 words)"].append(sample_meta)
        elif en_words <= 15:
            buckets["medium_sentences (5-15 words)"] += 1
            if len(examples_by_bucket["medium_sentences (5-15 words)"]) < 3:
                examples_by_bucket["medium_sentences (5-15 words)"].append(sample_meta)
        else:
            buckets["long_sentences (> 15 words)"] += 1
            if len(examples_by_bucket["long_sentences (> 15 words)"]) < 3:
                examples_by_bucket["long_sentences (> 15 words)"].append(sample_meta)

        if "?" in str(src_text):
            buckets["questions (contains '?')"] += 1
            if len(examples_by_bucket["questions (contains '?')"]) < 3:
                examples_by_bucket["questions (contains '?')"].append(sample_meta)

        if re.search(r"\d+", str(src_text)):
            buckets["contains_numbers (digits)"] += 1
            if len(examples_by_bucket["contains_numbers (digits)"]) < 3:
                examples_by_bucket["contains_numbers (digits)"].append(sample_meta)

        if latin_regex.search(row["finetuned_output"]):
            buckets["untranslated_latin_words"] += 1
            if len(examples_by_bucket["untranslated_latin_words"]) < 3:
                examples_by_bucket["untranslated_latin_words"].append(sample_meta)

    return {
        "analyzed_count": len(worst_df),
        "category_counts": buckets,
        "category_examples": examples_by_bucket,
    }


def export_human_eval_sheet(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    sample_size: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Export a sample of outputs formatted for native speaker human evaluation."""
    n = min(len(df), sample_size)
    sampled = df.sample(n=n, random_state=seed).reset_index(drop=True)

    src_col = "english" if "english" in sampled.columns else "en"
    tgt_col = "punjabi" if "punjabi" in sampled.columns else ("pa" if "pa" in sampled.columns else "hr")

    sheet_df = pd.DataFrame({
        "id": range(1, n + 1),
        "en": sampled[src_col],
        "reference_hr": sampled[tgt_col],
        "reference_punjabi": sampled[tgt_col],
        "model_output": sampled["finetuned_output"],
        "fluency_1_to_5": ["" for _ in range(n)],
        "adequacy_1_to_5": ["" for _ in range(n)],
        "sounds_punjabi_y_n": ["" for _ in range(n)],
        "sounds_haryanvi_y_n": ["" for _ in range(n)],
        "comments": ["" for _ in range(n)],
    })

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet_df.to_csv(out_p, index=False, encoding="utf-8-sig")
    logger.info("Exported human evaluation sheet with %d samples to '%s'", n, out_p)
    return sheet_df


def evaluate(
    config: Optional[AppConfig] = None,
    adapter_path: Optional[Union[str, Path]] = None,
    test_file: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Execute evaluation comparing baseline against fine-tuned model on test set."""
    if config is None:
        config = load_config()

    device = get_device()
    test_path = Path(test_file or (Path(config.data.processed_dir) / "test.csv"))
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found at: {test_path}")

    test_df = pd.read_csv(test_path, encoding="utf-8")
    src_col = "english" if "english" in test_df.columns else "en"
    tgt_col = "punjabi" if "punjabi" in test_df.columns else ("pa" if "pa" in test_df.columns else "hr")
    english_texts = test_df[src_col].tolist()
    reference_texts = test_df[tgt_col].tolist()

    logger.info("Evaluating on %d test samples from '%s'...", len(test_df), test_path)

    # 1. Load Tokenizer
    tokenizer = load_tokenizer(
        model_name_or_path=config.model.name_or_path,
        src_lang=config.model.src_lang,
        tgt_lang=config.model.tgt_lang,
    )

    # 2. Baseline Model (Untouched Base NLLB)
    logger.info("Translating with Baseline Model (untouched base %s)...", config.model.name_or_path)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(config.model.name_or_path).to(device)
    baseline_preds = generate_translations(
        model=base_model,
        tokenizer=tokenizer,
        texts=english_texts,
        tgt_lang=config.model.tgt_lang,
        batch_size=config.training.per_device_eval_batch_size,
        num_beams=config.training.generation_num_beams,
        device=device,
    )

    # 3. Fine-tuned Model (LoRA Adapter or Fine-tuned Checkpoint)
    ad_path = adapter_path or (Path(config.training.output_dir) / "best_adapter")
    if not Path(ad_path).exists():
        ad_path = Path(config.training.output_dir) / "smoke_run" / "best_adapter"

    logger.info("Translating with Fine-Tuned Model from '%s'...", ad_path)
    if Path(ad_path).exists():
        adapter_cfg_file = Path(ad_path) / "adapter_config.json"
        if adapter_cfg_file.exists():
            try:
                with open(adapter_cfg_file, "r", encoding="utf-8") as f:
                    ad_cfg = json.load(f)
                ad_base = ad_cfg.get("base_model_name_or_path")
                if ad_base and ad_base != config.model.name_or_path and adapter_path is None:
                    logger.warning(
                        "Adapter at '%s' was trained on '%s' (current base is '%s'). Skipping adapter fallback.",
                        ad_path,
                        ad_base,
                        config.model.name_or_path,
                    )
                    finetuned_model = base_model
                else:
                    finetuned_model = PeftModel.from_pretrained(base_model, str(ad_path)).to(device)
            except Exception as e:
                logger.warning("Could not load adapter from '%s': %s. Using base model.", ad_path, e)
                finetuned_model = base_model
        else:
            finetuned_model = AutoModelForSeq2SeqLM.from_pretrained(str(ad_path)).to(device)
    else:
        logger.warning("No adapter found at '%s'. Using base model as fine-tuned stand-in.", ad_path)
        finetuned_model = base_model

    finetuned_preds = generate_translations(
        model=finetuned_model,
        tokenizer=tokenizer,
        texts=english_texts,
        tgt_lang=config.model.tgt_lang,
        batch_size=config.training.per_device_eval_batch_size,
        num_beams=config.training.generation_num_beams,
        device=device,
    )

    # 4. Compute Metrics
    baseline_metrics = compute_metrics(baseline_preds, reference_texts)
    finetuned_metrics = compute_metrics(finetuned_preds, reference_texts)

    # Sentence-level scores
    baseline_chrf = [
        compute_sentence_chrf(hyp, ref) for hyp, ref in zip(baseline_preds, reference_texts)
    ]
    finetuned_chrf = [
        compute_sentence_chrf(hyp, ref) for hyp, ref in zip(finetuned_preds, reference_texts)
    ]

    # 5. Build Comparison DataFrame
    results_df = pd.DataFrame({
        "english": english_texts,
        "punjabi": reference_texts,
        "en": english_texts,
        "hr": reference_texts,
        "pa": reference_texts,
        "baseline_output": baseline_preds,
        "finetuned_output": finetuned_preds,
        "baseline_chrf": baseline_chrf,
        "finetuned_chrf": finetuned_chrf,
        "chrf_delta": [round(f - b, 4) for f, b in zip(finetuned_chrf, baseline_chrf)],
    })

    # 6. Save outputs & error analysis
    out_dir = Path(output_dir or config.evaluation.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_csv_path = out_dir / "comparison_results.csv"
    results_df.to_csv(results_csv_path, index=False, encoding="utf-8")

    # Error analysis
    error_report = perform_error_analysis(
        results_df,
        top_n=config.evaluation.error_analysis_top_n,
    )
    error_analysis_path = out_dir / "error_analysis.json"
    with open(error_analysis_path, "w", encoding="utf-8") as f:
        json.dump(error_report, f, indent=2, ensure_ascii=False)

    # Human evaluation sheet
    human_eval_path = out_dir / "human_eval_sheet.csv"
    export_human_eval_sheet(
        results_df,
        human_eval_path,
        sample_size=config.evaluation.human_eval_sample_size,
        seed=config.training.seed,
    )

    summary_metrics = {
        "baseline": baseline_metrics,
        "finetuned": finetuned_metrics,
        "delta": {
            "chrf_pp": round(finetuned_metrics["chrf_pp"] - baseline_metrics["chrf_pp"], 4),
            "bleu": round(finetuned_metrics["bleu"] - baseline_metrics["bleu"], 4),
        },
        "num_test_samples": len(test_df),
        "paths": {
            "comparison_csv": str(results_csv_path),
            "error_analysis_json": str(error_analysis_path),
            "human_eval_sheet_csv": str(human_eval_path),
        },
    }

    summary_json_path = out_dir / "summary_metrics.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2)

    return summary_metrics
