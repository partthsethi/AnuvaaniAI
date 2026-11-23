"""Data contract schema and validation for English -> Punjabi translation pairs."""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd


GURMUKHI_REGEX = re.compile(r"[\u0A00-\u0A7F]")
DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F]")
LATIN_REGEX = re.compile(r"[a-zA-Z]")


def validate_script(text: str, lang: str) -> bool:
    """Validate that text contains characters matching the expected script for the language.

    Args:
        text: Input string.
        lang: Language identifier ('English', 'Hindi', 'Punjabi', 'hin_Deva', etc.)

    Returns:
        True if valid script characters are found (or not strictly constrained).
    """
    if not text:
        return False
    from hrmt.config import resolve_lang_code
    code = resolve_lang_code(lang)
    if code == "hin_Deva":
        return bool(DEVANAGARI_REGEX.search(text))
    elif code == "pan_Guru":
        return bool(GURMUKHI_REGEX.search(text))
    elif code == "eng_Latn":
        return bool(LATIN_REGEX.search(text))
    return True



class DataValidationError(ValueError):
    """Raised when data violates the dataset contract."""

    def __init__(self, message: str, errors: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.errors = errors or []

    def __str__(self) -> str:
        base = super().__str__()
        if self.errors:
            error_details = "\n  - " + "\n  - ".join(self.errors[:20])
            if len(self.errors) > 20:
                error_details += f"\n  ... and {len(self.errors) - 20} more errors"
            return f"{base}:{error_details}"
        return base


def detect_column_pairs(columns: List[str]) -> Tuple[str, str]:
    """Detect source (English) and target (Punjabi) column names."""
    col_set = set(columns)

    # 1. Standard: 'english' and 'punjabi'
    if "english" in col_set and "punjabi" in col_set:
        return "english", "punjabi"
    # 2. Short ISO codes: 'en' and 'pa'
    if "en" in col_set and "pa" in col_set:
        return "en", "pa"
    # 3. Legacy: 'en' and 'hr'
    if "en" in col_set and "hr" in col_set:
        return "en", "hr"
    # 4. English with any target
    if "en" in col_set and "punjabi" in col_set:
        return "en", "punjabi"
    if "english" in col_set and "pa" in col_set:
        return "english", "pa"
    if "english" in col_set and "hr" in col_set:
        return "english", "hr"
    # 5. Samanantar raw: 'src' and 'tgt'
    if "src" in col_set and "tgt" in col_set:
        return "src", "tgt"

    # Identify missing
    missing = []
    if not any(c in col_set for c in ["english", "en", "src"]):
        missing.append("english/en")
    if not any(c in col_set for c in ["punjabi", "pa", "hr", "tgt"]):
        missing.append("punjabi/pa/hr")

    raise DataValidationError(
        f"Missing required columns: {missing}. Found columns: {columns}. "
        "Expected ('english', 'punjabi') or ('en', 'pa') or ('en', 'hr')."
    )


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that a DataFrame conforms to the English-Punjabi data contract.

    Contract:
      - Required columns: ('english', 'punjabi') or ('en', 'pa') or ('en', 'hr')
      - English source: Non-empty string after whitespace stripping.
      - Punjabi target: Non-empty string after whitespace stripping, must contain Gurmukhi characters.
      - Optional columns: 'source' (str), 'verified' (bool)

    Args:
        df: Input pandas DataFrame.

    Returns:
        Standardized DataFrame with validated columns ('english', 'punjabi', 'en', 'pa', 'hr', 'source', 'verified').

    Raises:
        DataValidationError: If any contract checks fail.
    """
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(f"Expected pandas DataFrame, got {type(df).__name__}")

    if len(df) == 0:
        raise DataValidationError("Dataset is empty (0 rows).")

    src_col, tgt_col = detect_column_pairs(list(df.columns))

    errors: List[str] = []

    # Check for null or non-string values and validate Gurmukhi script
    for idx, row in df.iterrows():
        en_val = row[src_col]
        pa_val = row[tgt_col]

        # Validate English
        if pd.isna(en_val) or not isinstance(en_val, str) or not en_val.strip():
            errors.append(
                f"Row {idx}: '{src_col}' must be a non-empty string. Got: {repr(en_val)}"
            )

        # Validate Punjabi
        if pd.isna(pa_val) or not isinstance(pa_val, str) or not pa_val.strip():
            errors.append(
                f"Row {idx}: '{tgt_col}' must be a non-empty string. Got: {repr(pa_val)}"
            )
        elif not GURMUKHI_REGEX.search(pa_val):
            errors.append(
                f"Row {idx}: '{tgt_col}' target must contain Gurmukhi script characters (U+0A00-U+0A7F). Got: {repr(pa_val)}"
            )

    # Validate optional columns if present
    def parse_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            s = v.strip().lower()
            if s in {"true", "1", "yes", "y", "t"}:
                return True
            if s in {"false", "0", "no", "n", "f"}:
                return False
        raise ValueError(f"Cannot cast to boolean: {repr(v)}")

    if "verified" in df.columns:
        for idx, val in enumerate(df["verified"]):
            if pd.notna(val):
                try:
                    parse_bool(val)
                except ValueError:
                    errors.append(
                        f"Row {idx}: 'verified' must be a boolean. Got: {repr(val)}"
                    )

    if errors:
        raise DataValidationError(
            f"Dataset failed schema validation with {len(errors)} error(s)",
            errors=errors,
        )

    # Standardize output DataFrame
    validated = pd.DataFrame()
    validated["english"] = df[src_col].astype(str).str.strip()
    validated["punjabi"] = df[tgt_col].astype(str).str.strip()

    # Aliases for maximum compatibility across codebase
    validated["en"] = validated["english"]
    validated["pa"] = validated["punjabi"]
    validated["hr"] = validated["punjabi"]

    if "source" in df.columns:
        validated["source"] = df["source"].fillna("unknown").astype(str).str.strip()
    else:
        validated["source"] = "unknown"

    if "verified" in df.columns:
        validated["verified"] = df["verified"].apply(
            lambda v: parse_bool(v) if pd.notna(v) else False
        )
    else:
        validated["verified"] = False

    return validated[["english", "punjabi", "en", "pa", "hr", "source", "verified"]]


def validate_file(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load and validate a CSV, TSV, Parquet, or JSONL file against the data contract.

    Args:
        file_path: Path to dataset file.

    Returns:
        Validated pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        DataValidationError: If file parsing or validation fails.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file does not exist: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix in {".csv", ".tsv"}:
            sep = "\t" if suffix == ".tsv" else ","
            df = pd.read_csv(path, sep=sep, encoding="utf-8")
        elif suffix in {".jsonl", ".json"}:
            df = pd.read_json(path, lines=(suffix == ".jsonl"), encoding="utf-8")
        elif suffix in {".parquet", ".pq"}:
            df = pd.read_parquet(path)
        else:
            raise DataValidationError(
                f"Unsupported file format '{suffix}'. Supported formats are .csv, .tsv, .jsonl, .parquet"
            )
    except Exception as e:
        if isinstance(e, DataValidationError):
            raise
        raise DataValidationError(f"Failed to parse file '{path}': {e}") from e

    return validate_dataframe(df)
