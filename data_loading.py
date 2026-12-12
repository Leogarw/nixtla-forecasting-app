"""
Safe loading and validation of the user's data (Track 2).

Every function either returns clean data or raises `DataError` with a message
written for the person using the app, so the UI can show it instead of
crashing.
"""

import io
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

MIN_ROWS = 10            # fewest usable rows the app accepts
MAX_BAD_SHARE = 0.20     # more unreadable dates / non-numbers than this = error
MAX_MISSING_SHARE = 0.30 # more missing values than this = error

Note = Tuple[str, str]   # (level, message) with level 'info' or 'warning'


class DataError(Exception):
    """A problem with the user's data. The message is meant to be shown as is."""


# ---------------------------------------------------------------------------
# Reading the file
# ---------------------------------------------------------------------------
def read_csv_safely(uploaded_file) -> pd.DataFrame:
    """
    Read an uploaded CSV, guessing the separator and the encoding.

    Raises
    ------
    DataError
        If the file is empty, cannot be parsed, has no rows or has a single
        column (usually a wrong separator).
    """
    raw = uploaded_file.getvalue() if hasattr(uploaded_file, 'getvalue') else uploaded_file.read()
    if not raw or not raw.strip():
        raise DataError("The file is empty. Upload a CSV with a header row and at least one row of data.")
    if b'\x00' in raw[:4096]:
        raise DataError("This does not look like a plain-text CSV (it may be an Excel or other binary file). "
                        "Save it as CSV and upload it again.")

    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('latin-1')

    # The separator is the most frequent candidate in the header line
    header = next((line for line in text.splitlines() if line.strip()), "")
    counts = {sep: header.count(sep) for sep in (',', ';', '\t', '|')}
    sep = max(counts, key=counts.get)
    if counts[sep] == 0:
        raise DataError("The file has only one column. It needs a date column and a numeric column, "
                        "separated by commas (or semicolons or tabs).")

    try:
        df = pd.read_csv(io.StringIO(text), sep=sep)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:
        raise DataError(f"This file could not be read as a CSV ({str(e)[:120]}). "
                        "Check that it is a plain CSV with one header row.")

    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[0] == 0:
        raise DataError("The file has a header but no data rows.")
    if df.shape[1] < 2:
        raise DataError("The file has only one column. It needs a date column and a numeric column. "
                        "If your columns look merged together, the separator may be unusual "
                        "(try saving the file again as a comma-separated CSV).")
    return df


# ---------------------------------------------------------------------------
# Choosing the columns
# ---------------------------------------------------------------------------
def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates, turning unreadable values into NaT (quietly)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        parsed = pd.to_datetime(series, errors='coerce')
    if getattr(parsed.dt, 'tz', None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def _looks_like_dates(series: pd.Series) -> bool:
    """True if at least 80% of a non-numeric column can be read as dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    non_empty = series.dropna()
    if non_empty.empty:
        return False
    return _parse_dates(non_empty).notna().mean() >= 0.8


def suggest_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """
    Guess which column holds the dates and which one the values.

    The date column is the first one that looks like dates; the value column
    is the first numeric column that is not the date column. If nothing fits,
    the first two columns are returned so the selectors still work.
    """
    cols = list(df.columns)
    date_col = next((c for c in cols if _looks_like_dates(df[c])), cols[0])
    value_col = next(
        (c for c in cols if c != date_col and pd.api.types.is_numeric_dtype(df[c])),
        next((c for c in cols if c != date_col), cols[0]),
    )
    return date_col, value_col


# ---------------------------------------------------------------------------
# Preparing the series
# ---------------------------------------------------------------------------
def _dates_from_column(series: pd.Series, date_col: str) -> Tuple[pd.Series, List[Note]]:
    """Convert the chosen date column to datetimes, with a clear error if it cannot."""
    notes: List[Note] = []
    if pd.api.types.is_numeric_dtype(series):
        values = series.dropna()
        is_year = (len(values) > 0 and (values % 1 == 0).all()
                   and values.between(1000, 3000).all())
        if not is_year:
            raise DataError(
                f"The column '{date_col}' contains plain numbers, which cannot be read as dates. "
                "Choose a column with dates such as 2020-01-31, or convert it first.")
        notes.append(('info', f"The column '{date_col}' looks like years, so each value was read as January 1st of that year."))
        parsed = pd.to_datetime(series.dropna().astype(int).astype(str), format='%Y')
        return parsed.reindex(series.index), notes

    parsed = _parse_dates(series)
    bad = int(parsed.isna().sum() - series.isna().sum())
    total = len(series)
    if parsed.notna().sum() == 0:
        raise DataError(f"None of the values in '{date_col}' look like dates. "
                        "Pick the column that has the dates (for example 2020-01-31).")
    if bad / total > MAX_BAD_SHARE:
        raise DataError(f"{bad} of {total} values in '{date_col}' could not be read as dates. "
                        "Check that you picked the date column and that the dates are written consistently.")
    if bad > 0:
        notes.append(('warning', f"{bad} rows with unreadable dates were removed."))
    return parsed, notes


def prepare_series(df: pd.DataFrame, date_col: str, value_col: str) -> Tuple[pd.DataFrame, List[Note]]:
    """
    Turn the raw table into a clean series with columns ['ds', 'y'].

    Steps: parse the dates, make the values numeric, sort by date, fill small
    gaps of missing values by linear interpolation, and check the result.

    Returns
    -------
    (pd.DataFrame, list of (level, message))
        The clean series and notes explaining what was changed.

    Raises
    ------
    DataError
        For any problem that makes the data unusable.
    """
    notes: List[Note] = []

    for col in (date_col, value_col):
        if col not in df.columns:
            raise DataError(f"The column '{col}' was not found in the file.")
    if date_col == value_col:
        raise DataError("The date column and the value column are the same. "
                        "Choose a different column for the values you want to forecast.")

    # --- dates
    ds, date_notes = _dates_from_column(df[date_col], date_col)
    notes += date_notes

    # --- values
    raw_values = df[value_col]
    y = pd.to_numeric(raw_values, errors='coerce')
    not_numeric = int((y.isna() & raw_values.notna()).sum())
    if y.notna().sum() == 0:
        sample = ", ".join(str(v) for v in raw_values.dropna().head(3)) or "nothing"
        raise DataError(f"The column '{value_col}' has no numbers in it (it starts with: {sample}). "
                        "The value to forecast must be numeric. Choose another column.")
    if not_numeric / len(raw_values) > MAX_BAD_SHARE:
        raise DataError(f"{not_numeric} of {len(raw_values)} values in '{value_col}' are not numbers. "
                        "The value to forecast must be numeric. Choose another column.")
    if not_numeric > 0:
        notes.append(('warning', f"{not_numeric} non-numeric values in '{value_col}' were treated as missing."))

    prepared = pd.DataFrame({'ds': ds, 'y': y}).dropna(subset=['ds'])
    prepared = prepared.sort_values('ds').reset_index(drop=True)

    # --- duplicated dates
    duplicated = int(prepared['ds'].duplicated().sum())
    if duplicated > 0:
        raise DataError(
            f"{duplicated} dates appear more than once. This app needs one row per date (a single series). "
            "If your file has several series (for example one per team or store), "
            "keep one of them or aggregate the rows first.")

    # --- missing values: interpolate small gaps
    missing = int(prepared['y'].isna().sum())
    if missing > 0:
        if missing / len(prepared) > MAX_MISSING_SHARE:
            raise DataError(f"{missing} of {len(prepared)} values are missing, which is too many to fill in. "
                            "Check that you picked the right value column.")
        prepared['y'] = prepared['y'].interpolate(limit_direction='both')
        notes.append(('warning', f"{missing} missing values were filled by linear interpolation."))

    # --- size
    if len(prepared) < MIN_ROWS:
        raise DataError(f"Only {len(prepared)} usable rows were found; at least {MIN_ROWS} are needed to forecast.")

    # --- quality hints (do not block)
    if prepared['y'].nunique() <= 1:
        notes.append(('warning', "The series is constant (every value is the same), so the forecasts will not be informative."))
    if len(prepared) >= 3:
        try:
            inferred = pd.infer_freq(prepared['ds'])
        except ValueError:
            inferred = None
        if inferred is None:
            notes.append(('warning', "The dates are not evenly spaced (some periods may be missing). "
                                     "Models may fail or be less accurate."))
        else:
            notes.append(('info', f"Detected date frequency: {inferred}."))

    return prepared, notes


# ---------------------------------------------------------------------------
# Settings suggested by the data itself
# ---------------------------------------------------------------------------
# frequency code used by the app -> (season length, suggested horizon)
_FREQ_DEFAULTS = {
    'H': (24, 24), 'D': (7, 14), 'W': (52, 12), 'MS': (12, 12), 'M': (12, 12),
    'QS': (4, 4), 'Q': (4, 4), 'YS': (1, 3), 'Y': (1, 3),
}
_FREQ_ALIASES = {'H': 'H', 'D': 'D', 'W': 'W', 'MS': 'MS', 'M': 'M', 'ME': 'M', 'QS': 'QS', 'Q': 'Q', 'QE': 'Q',
                 'YS': 'YS', 'AS': 'YS', 'Y': 'Y', 'YE': 'Y', 'A': 'Y'}


def infer_metadata(prepared: pd.DataFrame) -> dict:
    """
    Starting settings for an uploaded series, from the frequency of its dates.

    Returns the same keys as the sample datasets (`freq`, `season_length`, `recommended_horizon`),
    or an empty dict when the frequency cannot be detected (the app then keeps its monthly defaults).
    """
    try:
        raw = pd.infer_freq(prepared['ds'])
    except (ValueError, TypeError):
        raw = None
    if not raw:
        return {}
    base = raw.split('-')[0]
    code = _FREQ_ALIASES.get(base.upper() if base.lower() == 'h' else base)
    if code is None:
        return {}
    season, horizon = _FREQ_DEFAULTS[code]
    horizon = max(1, min(horizon, len(prepared) // 5))        # never more than a fifth of the series
    if season > len(prepared) // 2:
        season = 1 if code in ('YS', 'Y') else min(season, max(2, len(prepared) // 2))
    return {'freq': code, 'season_length': int(season), 'recommended_horizon': int(horizon)}


# ---------------------------------------------------------------------------
# Size checks that depend on the settings
# ---------------------------------------------------------------------------
def check_split(n_train: int, n_test: int, min_train: int = 8) -> None:
    """Check a simple train/test split is usable (single-model mode)."""
    if n_test < 1:
        raise DataError("The test set is empty. Increase 'Test set size (%)' or upload more rows.")
    if n_train < min_train:
        raise DataError(f"Only {n_train} rows are left for training (at least {min_train} are needed). "
                        "Lower 'Test set size (%)' or upload more rows.")


def check_backtest_rows(n_rows: int, h: int, n_windows: int, step_size: int, min_train: int) -> None:
    """Check there is enough data for the rolling back-test (compare mode)."""
    extra = (n_windows - 1) * step_size
    needed = min_train + h + extra
    if n_rows < needed:
        raise DataError(
            f"Not enough data: the data has {n_rows} rows but this setup needs about {needed} "
            f"({min_train} to train + {h} to forecast + {extra} for the extra windows). "
            "Reduce the horizon, the number of windows or the season length.")
