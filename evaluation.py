"""
Evaluation of rolling back-tests (Track 2).

Takes the output of the three `cross_validate_*` functions (merged into one
table) and turns it into a leaderboard: every metric is computed per window
and then averaged over the windows.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

KEY_COLS = ['unique_id', 'ds', 'cutoff']
NON_MODEL_COLS = set(KEY_COLS + ['y'])
METRICS = ['MAE', 'RMSE', 'MAPE', 'sMAPE']


def merge_cv_results(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """
    Merge the back-test tables of several libraries into one wide table.

    Every table has ['unique_id', 'ds', 'cutoff', 'y'] + its model columns;
    they are joined on (unique_id, ds, cutoff).
    """
    if not frames:
        raise ValueError("No back-test results to merge.")
    merged = frames[0].copy()
    for frame in frames[1:]:
        merged = merged.merge(
            frame.drop(columns=['y'], errors='ignore'),
            on=KEY_COLS, how='inner'
        )
    return merged


def model_columns(cv: pd.DataFrame) -> List[str]:
    """Names of the model columns of a back-test table."""
    return [c for c in cv.columns if c not in NON_MODEL_COLS]


def window_metrics(cv: pd.DataFrame) -> pd.DataFrame:
    """
    Metrics of every model in every (series, window).

    MAPE ignores the points where the actual value is 0 (it would divide by
    zero). sMAPE counts 0 vs 0 as a perfect forecast.
    """
    rows = []
    for (uid, cutoff), g in cv.groupby(['unique_id', 'cutoff']):
        y = g['y'].to_numpy(dtype=float)
        for model in model_columns(cv):
            f = g[model].to_numpy(dtype=float)
            err = y - f
            nonzero = y != 0
            denom = np.abs(y) + np.abs(f)
            rows.append({
                'unique_id': uid,
                'cutoff': cutoff,
                'model': model,
                'MAE': float(np.mean(np.abs(err))),
                'RMSE': float(np.sqrt(np.mean(err ** 2))),
                'MAPE': float(np.mean(np.abs(err[nonzero] / y[nonzero])) * 100)
                if nonzero.any() else np.nan,
                'sMAPE': float(np.mean(
                    np.where(denom == 0, 0.0, 2 * np.abs(err) / np.where(denom == 0, 1, denom))
                ) * 100),
            })
    return pd.DataFrame(rows)


def leaderboard(
    cv: pd.DataFrame,
    benchmark: Optional[str] = None,
    library_of: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Rank the models by their MAE averaged over all windows.

    Parameters
    ----------
    cv : pd.DataFrame
        Merged back-test table (see merge_cv_results).
    benchmark : str, optional
        Name of the model to beat (e.g. 'SeasonalNaive'). Adds a column with
        the % MAE improvement over it (positive = better than the benchmark).
    library_of : dict, optional
        {model name: library name}, adds a 'library' column.

    Returns
    -------
    pd.DataFrame
        One row per model: rank, model, library, MAE, RMSE, MAPE, sMAPE,
        MAE_std (spread of the MAE across windows), windows, windows_won
        (number of windows in which the model had the lowest MAE).
    """
    wm = window_metrics(cv)
    board = wm.groupby('model').agg(
        MAE=('MAE', 'mean'),
        RMSE=('RMSE', 'mean'),
        MAPE=('MAPE', 'mean'),
        sMAPE=('sMAPE', 'mean'),
        MAE_std=('MAE', 'std'),
        windows=('cutoff', 'nunique'),
    ).reset_index()

    # in how many windows was each model the best one (lowest MAE)?
    winners = wm.loc[wm.groupby(['unique_id', 'cutoff'])['MAE'].idxmin(), 'model']
    board['windows_won'] = board['model'].map(winners.value_counts()).fillna(0).astype(int)

    if benchmark is not None and benchmark in set(board['model']):
        bench_mae = float(board.loc[board['model'] == benchmark, 'MAE'].iloc[0])
        board['vs_benchmark_%'] = (bench_mae - board['MAE']) / bench_mae * 100

    if library_of:
        board.insert(1, 'library', board['model'].map(library_of))

    board = board.sort_values('MAE').reset_index(drop=True)
    board.insert(0, 'rank', np.arange(1, len(board) + 1))
    return board.round(4)
