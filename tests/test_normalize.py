"""Unit tests for text normalization and orthography mapping."""

import pytest
from hrmt.data.normalize import (
    apply_orthography_mapping,
    normalize_text,
    normalize_whitespace,
    strip_zero_width,
    unify_devanagari_punctuation,
    unify_nukta,
)


def test_normalization_idempotence():
    """normalize(normalize(text)) must be strictly equal to normalize(text)."""
    sample_texts = [
        "  उरे   आ   जल्दी  ।  ",
        "थारा\u200b नाम के\uFEFF सै? |",
        "मन्नै कुछ कोन्या बेरा ||",
        "क़ज़ा ख़ाना ग़म ज़मीन ड़ाल फ़न",
        "English sentence with   spaces   and tabs\t\n",
    ]
    mapping = {"सें": "सै", "कोनि": "कोन्या"}

    for text in sample_texts:
        once = normalize_text(text, lang="hr", orthography_mapping=mapping)
        twice = normalize_text(once, lang="hr", orthography_mapping=mapping)
        assert once == twice, f"Failed idempotence for '{text}': '{once}' vs '{twice}'"


def test_strip_zero_width():
    """Zero-width and invisible characters must be stripped."""
    text_with_zw = "क\u200bड़े\u200c जा\u200d रह्या\ufeff सै\u200e?"
    cleaned = strip_zero_width(text_with_zw)
    assert cleaned == "कड़े जा रह्या सै?"


def test_devanagari_punctuation_unification():
    """Pipes should be converted into canonical dandas."""
    text = "राम राम | चालो घर चालें ||"
    unified = unify_devanagari_punctuation(text)
    assert "।" in unified
    assert "॥" in unified
    assert "|" not in unified


def test_nukta_unification():
    """Decomposed base character + nukta should unite into NFC precomposed char."""
    decomposed = "क\u093c"  # क + nukta
    unified = unify_nukta(decomposed)
    assert unified == "क़"  # \u0958


def test_orthography_mapping():
    """Orthography mapping should substitute spelling variants accurately."""
    mapping = {"सें": "सै", "कोनि": "कोन्या"}
    text = "वो रोटी खा रह्या सें। मन्नै कुछ कोनि बेरा।"
    mapped = normalize_text(text, lang="hr", orthography_mapping=mapping)
    assert "सै।" in mapped
    assert "कोन्या" in mapped
