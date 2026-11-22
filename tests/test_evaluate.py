"""Unit tests for evaluation metrics, error analysis, and human evaluation export."""

import pandas as pd
import pytest
from hrmt.evaluate import (
    compute_metrics,
    compute_sentence_chrf,
    export_human_eval_sheet,
    perform_error_analysis,
)


def test_metrics_computation():
    """Test chrF++ and BLEU score calculations."""
    references = ["थारा नाम के सै?", "कड़े जा रह्या सै?"]
    hypotheses = ["थारा नाम के सै?", "कड़े जा रह्या सै?"]

    metrics = compute_metrics(hypotheses, references)
    assert metrics["chrf_pp"] > 90.0
    assert metrics["bleu"] > 90.0

    # Different hypotheses
    bad_hypotheses = ["यो के सै?", "उरे आ जल्दी।"]
    bad_metrics = compute_metrics(bad_hypotheses, references)
    assert bad_metrics["chrf_pp"] < metrics["chrf_pp"]


def test_sentence_level_chrf():
    """Test sentence chrF computation."""
    score = compute_sentence_chrf("कड़े जा रह्या सै?", "कड़े जा रह्या सै?")
    assert score > 90.0


def test_error_analysis_bucketing():
    """Verify that error analysis correctly categorizes error features."""
    df = pd.DataFrame({
        "en": [
            "Hi.",                                       # Short (< 5 words)
            "Where are you going right now today?",      # Medium + question
            "I have 5 apples and 10 oranges in basket.", # Numbers
            "What is your name?",                       # Question + Untranslated Latin in output
        ],
        "hr": [
            "राम राम।",
            "तूं इब कड़े जा रह्या सै?",
            "मेरे धोरे 5 सेब सैं।",
            "थारा नाम के सै?",
        ],
        "baseline_output": ["राम", "कड़े", "सेब", "नाम"],
        "finetuned_output": [
            "राम।",
            "तूं कड़े जा रह्या सै?",
            "मेरे धोरे सेब सैं।",
            "थारा name के सै?",  # Contains untranslated Latin "name"
        ],
        "baseline_chrf": [20.0, 30.0, 25.0, 40.0],
        "finetuned_chrf": [25.0, 35.0, 30.0, 45.0],
    })

    analysis = perform_error_analysis(df, top_n=10)
    assert analysis["analyzed_count"] == 4
    counts = analysis["category_counts"]
    assert counts["short_sentences (< 5 words)"] >= 1
    assert counts["questions (contains '?')"] >= 2
    assert counts["contains_numbers (digits)"] >= 1
    assert counts["untranslated_latin_words"] >= 1


def test_export_human_eval_sheet(tmp_path):
    """Verify human evaluation sheet formatting."""
    df = pd.DataFrame({
        "en": ["Where are you going?", "What is your name?"],
        "hr": ["कड़े जा रह्या सै?", "थारा नाम के सै?"],
        "finetuned_output": ["कड़े जा रह्या सै?", "थारा नाम के सै?"],
    })
    out_file = tmp_path / "human_eval.csv"
    sheet = export_human_eval_sheet(df, out_file, sample_size=10)

    assert out_file.exists()
    assert len(sheet) == 2
    expected_cols = [
        "id", "en", "reference_hr", "model_output",
        "fluency_1_to_5", "adequacy_1_to_5", "sounds_haryanvi_y_n", "comments"
    ]
    assert list(sheet.columns) == expected_cols
