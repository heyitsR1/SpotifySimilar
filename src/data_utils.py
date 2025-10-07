from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"


def read_raw_csv(columns_to_keep: List[str]) -> pd.DataFrame:
    """Read the raw Spotify CSV with a constrained set of columns.

    Expects the dataset at data/raw/spotify_tracks.csv relative to project root.
    """
    csv_path = RAW_DIR / "spotify_tracks.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV not found at {csv_path}")

    # Inspect available columns to avoid ValueError when expected columns are missing
    header = pd.read_csv(csv_path, nrows=0)
    available_cols = set(header.columns.tolist())

    # Known aliases mapping (source -> expected)
    alias_map = {
        # add aliases here if encountered in alternative datasets
        # e.g., 'released': 'release_date'
    }

    # Build list of columns to read that actually exist in the file (or aliases)
    resolved_cols: List[str] = []
    rename_after_read: dict[str, str] = {}
    for col in columns_to_keep:
        if col in available_cols:
            resolved_cols.append(col)
        else:
            # try alias
            alias = None
            for src, dst in alias_map.items():
                if dst == col and src in available_cols:
                    alias = src
                    break
            if alias is not None:
                resolved_cols.append(alias)
                rename_after_read[alias] = col

    df = pd.read_csv(csv_path, usecols=resolved_cols)

    # Rename any alias columns to expected names
    if rename_after_read:
        df = df.rename(columns=rename_after_read)

    # Ensure all expected columns exist; add missing ones as NA
    for expected in columns_to_keep:
        if expected not in df.columns:
            df[expected] = pd.NA

    # Reorder columns to match requested order
    df = df[columns_to_keep]
    return df


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply minimal, opinionated cleaning consistent with project instructions.

    - Strip whitespace in genre
    - Parse release_date to datetime (coerce errors)
    - Drop duplicate track_id rows
    - Filter out unrealistic durations (<= 1000 ms)
    - Resolve multi-genre entries by taking the primary token (before first comma)
    """
    cleaned = df.copy()

    if "genre" in cleaned.columns:
        cleaned["genre"] = cleaned["genre"].astype(str).str.strip()
        # primary genre only when comma-separated
        cleaned["genre"] = cleaned["genre"].str.split(",").str[0]

    if "release_date" in cleaned.columns:
        cleaned["release_date"] = pd.to_datetime(cleaned["release_date"], errors="coerce")

    if "track_id" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["track_id"])  # exact duplicate ids

    if "duration_ms" in cleaned.columns:
        cleaned = cleaned[cleaned["duration_ms"] > 1000]

    return cleaned


def save_processed(df: pd.DataFrame, *, full_name: str = "spotify_clean.parquet", sample_name: str = "sample_10k.parquet", sample_size: int = 10_000) -> None:
    """Save processed dataframe and a 10k sample to parquet under data/processed and data/sample.

    Directories are created if missing.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    full_path = PROCESSED_DIR / full_name
    df.to_parquet(full_path, index=False)

    n = min(len(df), sample_size)
    if n > 0:
        sample = df.sample(n, random_state=42) if len(df) > n else df.copy()
        sample_path = SAMPLE_DIR / sample_name
        sample.to_parquet(sample_path, index=False)


