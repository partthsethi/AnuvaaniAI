"""Data contract schema and validation for English -> Haryanvi translation pairs."""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union
import pandas as pd


DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F]")


class DataValidationError(ValueError):
    """Raised when data violates the HRMT dataset contract."""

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


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that a DataFrame conforms to the HRMT data contract.

    Contract:
      - Required columns: 'en', 'hr'
      - 'en': Non-empty string after whitespace stripping.
      - 'hr': Non-empty string after whitespace stripping, must contain Devanagari characters.
      - Optional columns: 'source' (str), 'verified' (bool)

    Args:
        df: Input pandas DataFrame.

    Returns:
        Standardized DataFrame with validated columns.

    Raises:
        DataValidationError: If any contract checks fail.
    """
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(f"Expected pandas DataFrame, got {type(df).__name__}")

    errors: List[str] = []

    # 1. Required column check
    required_cols = ["en", "hr"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Missing required columns: {missing_cols}. Found columns: {list(df.columns)}"
        )

    if len(df) == 0:
        raise DataValidationError("Dataset is empty (0 rows).")

    # Standardize copy
    validated = df.copy()

    # 2. Check for null or non-string values in required columns
    for idx, row in df.iterrows():
        en_val = row["en"]
        hr_val = row["hr"]

        # Validate English
        if pd.isna(en_val) or not isinstance(en_val, str) or not en_val.strip():
            errors.append(
                f"Row {idx}: 'en' must be a non-empty string. Got: {repr(en_val)}"
            )

        # Validate Haryanvi
        if pd.isna(hr_val) or not isinstance(hr_val, str) or not hr_val.strip():
            errors.append(
                f"Row {idx}: 'hr' must be a non-empty string. Got: {repr(hr_val)}"
            )
        elif not DEVANAGARI_REGEX.search(hr_val):
            errors.append(
                f"Row {idx}: 'hr' target must contain Devanagari script characters (U+0900-U+097F). Got: {repr(hr_val)}"
            )

    # 3. Validate optional columns if present
    if "verified" in validated.columns:
        # Cast to boolean if possible or report error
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

        for idx, val in enumerate(validated["verified"]):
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

    # Standardize string stripping
    validated["en"] = validated["en"].astype(str).str.strip()
    validated["hr"] = validated["hr"].astype(str).str.strip()

    if "source" in validated.columns:
        validated["source"] = validated["source"].fillna("unknown").astype(str).str.strip()
    else:
        validated["source"] = "unknown"

    if "verified" in validated.columns:
        validated["verified"] = validated["verified"].apply(
            lambda v: parse_bool(v) if pd.notna(v) else False
        )
    else:
        validated["verified"] = False

    return validated[["en", "hr", "source", "verified"]]


def validate_file(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load and validate a CSV or JSONL file against the HRMT data contract.

    Args:
        file_path: Path to CSV or JSONL file.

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
        else:
            raise DataValidationError(
                f"Unsupported file format '{suffix}'. Supported formats are .csv, .tsv, .jsonl"
            )
    except Exception as e:
        if isinstance(e, DataValidationError):
            raise
        raise DataValidationError(f"Failed to parse file '{path}': {e}") from e

    return validate_dataframe(df)
