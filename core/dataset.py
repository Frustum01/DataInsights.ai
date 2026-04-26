"""
core/dataset.py
===============
Loads a CSV from /uploads/, extracts a rich column-level schema,
and registers the DataFrame with DuckDB for SQL execution.

The loaded dataset is cached in memory (per dataset_id) so repeated
questions on the same file do not re-read disk.

What is extracted per column (sent to RAG / LLM):
  - name, dtype, inferred_type
  - null_count, null_pct, nunique
  - sample_values (N distinct, non-null values)
  - stats: min/max/mean/median for numeric columns
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from config import (
    RAG_MIN_SCORE,
    SAMPLE_VALUES_N,
    STATS_FOR_NUMERIC,
    UPLOADS_DIR,
)
from models.schemas import ColumnMeta, DatasetInfo

logger = logging.getLogger("chatbot.dataset")


# ── In-memory cache: dataset_id → LoadedDataset ──────────────────────────────

_cache: dict[str, "LoadedDataset"] = {}


class LoadedDataset:
    """
    Holds everything about a loaded dataset:
      - df          : the raw pandas DataFrame
      - conn        : a DuckDB connection with the DataFrame registered as a table
      - schema      : list of ColumnMeta (used by RAG + prompts)
      - dataset_id  : filename key
      - table_name  : DuckDB table name (always "dataset")
    """

    def __init__(self, dataset_id: str, df: pd.DataFrame, schema: list[ColumnMeta]):
        self.dataset_id  = dataset_id
        self.df          = df
        self.schema      = schema
        self.table_name  = "dataset"

        # Register with DuckDB — in-memory connection per dataset
        self.conn = duckdb.connect(database=":memory:")
        self.conn.register(self.table_name, df)
        logger.info(
            f"[{dataset_id}] Registered with DuckDB. "
            f"Rows: {len(df)}, Cols: {len(df.columns)}"
        )

    def info(self) -> DatasetInfo:
        path = UPLOADS_DIR / self.dataset_id
        size_mb = round(path.stat().st_size / 1_048_576, 3) if path.exists() else 0.0
        return DatasetInfo(
            dataset_id=self.dataset_id,
            total_rows=len(self.df),
            total_cols=len(self.df.columns),
            columns=self.schema,
            file_size_mb=size_mb,
        )


# ── Public API ────────────────────────────────────────────────────────────────

def load(dataset_id: str) -> LoadedDataset:
    """
    Load a dataset by filename from /uploads/.
    Returns cached instance if already loaded.
    Raises FileNotFoundError if the file does not exist.
    """
    if dataset_id in _cache:
        logger.debug(f"[{dataset_id}] Returning cached dataset")
        return _cache[dataset_id]

    path = UPLOADS_DIR / dataset_id
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset '{dataset_id}' not found in {UPLOADS_DIR.resolve()}"
        )

    logger.info(f"[{dataset_id}] Loading from disk...")
    df = _read_csv(path)
    schema = _build_schema(df)
    loaded = LoadedDataset(dataset_id, df, schema)
    _cache[dataset_id] = loaded
    return loaded


def unload(dataset_id: str) -> None:
    """Remove a dataset from the in-memory cache."""
    if dataset_id in _cache:
        _cache[dataset_id].conn.close()
        del _cache[dataset_id]
        logger.info(f"[{dataset_id}] Unloaded from cache")


def list_available() -> list[str]:
    """Return all CSV filenames available in /uploads/."""
    if not UPLOADS_DIR.exists():
        return []
    return sorted(p.name for p in UPLOADS_DIR.glob("*.csv"))


# ── CSV reading ───────────────────────────────────────────────────────────────

def _read_csv(path: Path) -> pd.DataFrame:
    """
    Read a CSV with header detection and basic sanitisation.
    - Strips whitespace from column names and string values
    - Replaces empty strings with NaN
    - Drops trailing footer rows (>80% null)
    """
    # Detect encoding
    try:
        df = pd.read_csv(path, dtype=str, skip_blank_lines=True)
    except UnicodeDecodeError:
        df = pd.read_csv(path, dtype=str, skip_blank_lines=True, encoding="latin-1")

    # Sanitise column names
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, df.columns.str.strip() != ""]
    df = df.loc[:, ~df.columns.str.fullmatch(r"Unnamed:.*")]

    # Sanitise string cells
    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda col: col.str.strip())
    df.replace("", np.nan, inplace=True)

    # Drop footer rows (>80% null)
    null_frac = df.isnull().mean(axis=1)
    df = df[null_frac <= 0.80].copy()
    df.reset_index(drop=True, inplace=True)

    # Infer numeric/date types
    df = _infer_types(df)

    return df


def _infer_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attempt to coerce object columns to numeric or datetime.
    Leaves ambiguous columns as object.
    """
    for col in df.select_dtypes(include="object").columns:
        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        # Numeric
        numeric_attempt = pd.to_numeric(non_null, errors="coerce")
        if numeric_attempt.notna().sum() / len(non_null) >= 0.85:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            continue

        # Datetime
        try:
            date_attempt = pd.to_datetime(non_null, errors="coerce", infer_datetime_format=True)
            if date_attempt.notna().sum() / len(non_null) >= 0.75:
                df[col] = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)
        except Exception:
            pass

    return df


# ── Schema building ───────────────────────────────────────────────────────────

def _build_schema(df: pd.DataFrame) -> list[ColumnMeta]:
    schema = []
    for col in df.columns:
        series    = df[col]
        non_null  = series.dropna()
        null_count = int(series.isnull().sum())
        nunique   = int(non_null.nunique())
        dtype_str = str(series.dtype)

        # Inferred semantic type
        if pd.api.types.is_numeric_dtype(series):
            inferred = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            inferred = "datetime"
        elif nunique <= max(20, int(len(df) * 0.05)):
            inferred = "categorical"
        else:
            inferred = "text"

        # Sample values — diverse, non-null
        sample: list[Any] = []
        if len(non_null) > 0:
            n = min(SAMPLE_VALUES_N, nunique)
            try:
                sample = non_null.drop_duplicates().sample(
                    min(n, len(non_null.drop_duplicates())),
                    random_state=42,
                ).tolist()
                # Serialise to plain Python types
                sample = [
                    v.isoformat() if hasattr(v, "isoformat") else
                    float(v) if isinstance(v, (np.floating,)) else
                    int(v) if isinstance(v, (np.integer,)) else v
                    for v in sample
                ]
            except Exception:
                sample = non_null.head(SAMPLE_VALUES_N).tolist()

        # Numeric stats
        stats: dict[str, Any] | None = None
        if STATS_FOR_NUMERIC and inferred == "numeric":
            try:
                stats = {
                    "min":    round(float(non_null.min()),  4),
                    "max":    round(float(non_null.max()),  4),
                    "mean":   round(float(non_null.mean()), 4),
                    "median": round(float(non_null.median()), 4),
                    "std":    round(float(non_null.std()),  4),
                }
            except Exception:
                pass

        schema.append(
            ColumnMeta(
                name=col,
                dtype=dtype_str,
                inferred_type=inferred,
                null_count=null_count,
                null_pct=round(null_count / len(df) * 100, 2) if len(df) > 0 else 0.0,
                nunique=nunique,
                sample_values=sample,
                stats=stats,
            )
        )

    return schema