"""Unit tests for text normalization and orthography mapping for Punjabi."""

import pytest
from hrmt.data.normalize import (
    apply_orthography_mapping,
    normalize_text,
    normalize_whitespace,
    strip_corrupted_characters,
    strip_zero_width,
    unify_indic_punctuation,
    unify_nukta,
)


def test_normalization_idempotence():
    """normalize(normalize(text)) must be strictly equal to normalize(text)."""
    sample_texts = [
        "  ਇੱਥੇ   ਆਓ   ਜਲਦੀ  ।  ",
        "ਤੁਹਾਡਾ\u200b ਨਾਮ ਕੀ\uFEFF ਹੈ? |",
        "ਮੈਨੂੰ ਕੁਝ ਨਹੀਂ ਪਤਾ ||",
        "ਗ਼ਰੀਬ ਜ਼ਮੀਨ ਖ਼ਬਰ ਫ਼ਰਜ਼",
        "English sentence with   spaces   and tabs\t\n",
    ]
    mapping = {"ਤੁਸੀ": "ਤੁਸੀਂ", "ਕੀਵੇ": "ਕਿਵੇਂ"}

    for text in sample_texts:
        once = normalize_text(text, lang="pa", orthography_mapping=mapping)
        twice = normalize_text(once, lang="pa", orthography_mapping=mapping)
        assert once == twice, f"Failed idempotence for '{text}': '{once}' vs '{twice}'"


def test_strip_zero_width():
    """Zero-width and invisible characters must be stripped."""
    text_with_zw = "ਤੁ\u200bਸੀਂ\u200c ਕਿੱ\u200dਥੇ\ufeff ਜਾ\u200e ਰਹੇ ਹੋ?"
    cleaned = strip_zero_width(text_with_zw)
    assert cleaned == "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?"


def test_indic_punctuation_unification():
    """Pipes should be converted into canonical dandas."""
    text = "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ | ਆਓ ਘਰ ਚੱਲੀਏ ||"
    unified = unify_indic_punctuation(text)
    assert "।" in unified
    assert "॥" in unified
    assert "|" not in unified


def test_nukta_unification():
    """Canonical NFC composition should be preserved."""
    sample = "ਖ਼ਬਰ ਅਤੇ ਜ਼ਮੀਨ"
    unified = unify_nukta(sample)
    assert unified == sample


def test_orthography_mapping():
    """Orthography mapping should substitute spelling variants accurately."""
    mapping = {"ਤੁਸੀ": "ਤੁਸੀਂ", "ਕੀਵੇ": "ਕਿਵੇਂ"}
    text = "ਤੁਸੀ ਕੀਵੇ ਹੋ?"
    mapped = normalize_text(text, lang="pa", orthography_mapping=mapping)
    assert "ਤੁਸੀਂ" in mapped
    assert "ਕਿਵੇਂ" in mapped


def test_corrupted_character_stripping():
    """Control characters and replacement chars should be stripped."""
    raw = "Hello\x00\x08 world\uFFFD!"
    cleaned = strip_corrupted_characters(raw)
    assert cleaned == "Hello world!"
