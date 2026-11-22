"""Text normalization and orthography unification for HRMT."""

from pathlib import Path
import re
from typing import Dict, Optional, Union
import unicodedata
import yaml


# Zero-width and invisible characters
ZERO_WIDTH_PATTERN = re.compile(r"[\u200B\u200C\u200D\uFEFF\u200E\u200F]")

# Whitespace pattern
WHITESPACE_PATTERN = re.compile(r"\s+")

# Devanagari danda and double danda patterns
DOUBLE_DANDA_PATTERN = re.compile(r"(\|\||।।)")
SINGLE_DANDA_PATTERN = re.compile(r"(\|)")

# Canonical Devanagari Dandas
DANDA = "\u0964"  # ।
DOUBLE_DANDA = "\u0965"  # ॥

# Nukta mapping: decomposed base char + nukta (\u093C) to precomposed NFC char
DECOMPOSED_NUKTA_MAP = {
    "\u0915\u093C": "\u0958",  # क़
    "\u0916\u093C": "\u0959",  # ख़
    "\u0917\u093C": "\u095A",  # ग़
    "\u091C\u093C": "\u095B",  # ज़
    "\u0921\u093C": "\u095C",  # ड़
    "\u0922\u093C": "\u095D",  # ढ़
    "\u092B\u093C": "\u095E",  # फ़
    "\u092F\u093C": "\u095F",  # य़
}


def strip_zero_width(text: str) -> str:
    """Remove zero-width spaces, joiners, non-joiners, and directional markers."""
    return ZERO_WIDTH_PATTERN.sub("", text)


def normalize_whitespace(text: str) -> str:
    """Collapse contiguous whitespace into a single space and strip borders."""
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def unify_devanagari_punctuation(text: str) -> str:
    """Unify pipe characters into canonical Devanagari danda and double danda."""
    # First handle double dandas / double pipes
    text = DOUBLE_DANDA_PATTERN.sub(DOUBLE_DANDA, text)
    # Then handle single dandas / pipes
    text = SINGLE_DANDA_PATTERN.sub(DANDA, text)
    # Ensure space before danda isn't excessive, but keep valid spacing
    text = re.sub(r"\s+([\u0964\u0965])", r" \1", text)
    return text


def unify_nukta(text: str) -> str:
    """Standardize Devanagari nukta representations into canonical NFC precomposed characters."""
    for decomposed, precomposed in DECOMPOSED_NUKTA_MAP.items():
        text = text.replace(decomposed, precomposed)
    return unicodedata.normalize("NFC", text)


def load_orthography_mapping(
    mapping_path: Optional[Union[str, Path]] = None,
) -> Dict[str, str]:
    """Load orthography mapping YAML dictionary.

    Args:
        mapping_path: Path to YAML file.

    Returns:
        Dictionary of variant -> canonical words.
    """
    if mapping_path is None:
        return {}
    path = Path(mapping_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if isinstance(data, dict):
        return {str(k).strip(): str(v).strip() for k, v in data.items() if k and v}
    return {}


def apply_orthography_mapping(text: str, mapping: Dict[str, str]) -> str:
    """Apply word-level orthography mapping for Haryanvi spelling variations."""
    if not mapping:
        return text

    # Tokenize by whitespace to match exact words while preserving punctuation
    tokens = text.split(" ")
    replaced = []
    for token in tokens:
        # Check direct match
        if token in mapping:
            replaced.append(mapping[token])
            continue

        # Check match with trailing punctuation stripped
        match = re.match(r"^(.+?)([\u0964\u0965.,!?]*)$", token)
        if match:
            word, punct = match.groups()
            if word in mapping:
                replaced.append(mapping[word] + punct)
                continue

        replaced.append(token)

    return " ".join(replaced)


def normalize_text(
    text: str,
    lang: str = "hr",
    orthography_mapping: Optional[Dict[str, str]] = None,
) -> str:
    """Normalize text with Unicode NFC, whitespace cleanup, and language-specific rules.

    Args:
        text: Input string.
        lang: Language code ('hr' for Haryanvi, 'en' for English).
        orthography_mapping: Optional spelling variant mapping for Haryanvi.

    Returns:
        Normalized string.
    """
    if not text:
        return ""

    # 1. Unicode NFC normalization
    normalized = unicodedata.normalize("NFC", text)

    # 2. Strip zero-width characters
    normalized = strip_zero_width(normalized)

    # 3. Collapse whitespace
    normalized = normalize_whitespace(normalized)

    # 4. Haryanvi specific normalization
    if lang == "hr":
        normalized = unify_devanagari_punctuation(normalized)
        normalized = unify_nukta(normalized)
        if orthography_mapping:
            normalized = apply_orthography_mapping(normalized, orthography_mapping)
        # Final pass NFC and whitespace cleanup to ensure idempotence
        normalized = unicodedata.normalize("NFC", normalized)
        normalized = normalize_whitespace(normalized)

    return normalized
