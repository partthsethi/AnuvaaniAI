"""Unit tests for evaluation metrics, error analysis, and human evaluation export for Punjabi."""

import pandas as pd
import pytest
from hrmt.evaluate import (
    compute_metrics,
    compute_sentence_chrf,
    export_human_eval_sheet,
    perform_error_analysis,
)


def test_metrics_computation():
    """Test chrF++ and BLEU score calculations for Punjabi."""
    references = ["ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?", "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?"]
    hypotheses = ["ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?", "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?"]

    metrics = compute_metrics(hypotheses, references)
    assert metrics["chrf_pp"] > 90.0
    assert metrics["bleu"] > 90.0

    # Different hypotheses
    bad_hypotheses = ["ਇਹ ਕੀ ਹੈ?", "ਇੱਥੇ ਆਓ ਜਲਦੀ।"]
    bad_metrics = compute_metrics(bad_hypotheses, references)
    assert bad_metrics["chrf_pp"] < metrics["chrf_pp"]


def test_sentence_level_chrf():
    """Test sentence chrF computation."""
    score = compute_sentence_chrf("ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?")
    assert score > 90.0


def test_error_analysis_bucketing():
    """Verify that error analysis correctly categorizes error features."""
    df = pd.DataFrame({
        "english": [
            "Hi.",                                       # Short (< 5 words)
            "Where are you going right now today?",      # Medium + question
            "I have 5 apples and 10 oranges in basket.", # Numbers
            "What is your name?",                       # Question + Untranslated Latin in output
        ],
        "punjabi": [
            "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ।",
            "ਤੁਸੀਂ ਹੁਣ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?",
            "ਮੇਰੇ ਕੋਲ 5 ਸੇਬ ਹਨ।",
            "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?",
        ],
        "baseline_output": ["ਸਤਿ", "ਕਿੱਥੇ", "ਸੇਬ", "ਨਾਮ"],
        "finetuned_output": [
            "ਸਤਿ।",
            "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?",
            "ਮੇਰੇ ਕੋਲ ਸੇਬ ਹਨ।",
            "ਤੁਹਾਡਾ name ਕੀ ਹੈ?",  # Contains untranslated Latin "name"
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
        "english": ["Where are you going?", "What is your name?"],
        "punjabi": ["ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?"],
        "finetuned_output": ["ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?", "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?"],
    })
    out_file = tmp_path / "human_eval.csv"
    sheet = export_human_eval_sheet(df, out_file, sample_size=10)

    assert out_file.exists()
    assert len(sheet) == 2
    assert "reference_punjabi" in sheet.columns
    assert "sounds_punjabi_y_n" in sheet.columns
