"""
Forecast Insights: a rule-based explanation of the back-test results.

No AI service is involved. Plain Python rules read the leaderboard and the
per-window errors and write a short summary. The rules are deliberately
cautious: they say "tied" or "not consistent" when the evidence is weak
instead of declaring a winner.

Pure functions with no Streamlit code.
"""

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from evaluation import window_metrics

# Simpler (and faster) libraries are preferred when models are practically tied
COMPLEXITY = {'StatsForecast': 0, 'MLForecast': 1, 'NeuralForecast': 2}
LIBRARY_NAMES = {'StatsForecast': 'statistical', 'MLForecast': 'machine learning',
                 'NeuralForecast': 'neural network'}

TIE_GAP_PCT = 2.0         # best vs runner-up closer than this = tied
CLOSE_TO_BEST_PCT = 5.0   # models this close to the best count as candidates
WORSE_FACTOR = 1.5        # "considerably higher errors" threshold
UNSTABLE_CV = 0.35        # MAE std / MAE above this = unstable across windows
MIN_WINDOWS = 3           # fewer windows = weak evidence


def _num(x: float) -> str:
    """Format an error value with sensible precision."""
    if not np.isfinite(x):
        return "n/a"
    if abs(x) >= 100:
        return f"{x:,.1f}"
    if abs(x) >= 1:
        return f"{x:.2f}"
    return f"{x:.3f}"


def _join(names: List[str]) -> str:
    """'A', 'A and B', 'A, B and C'."""
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _ordinal(i: int) -> str:
    return {1: 'first', 2: 'second', 3: 'third'}.get(i, f"{i}th")


def _window_table(cv: pd.DataFrame) -> pd.DataFrame:
    """MAE of every model in every window (rows = windows, columns = models)."""
    wm = window_metrics(cv)
    table = wm.groupby(['cutoff', 'model'])['MAE'].mean().unstack('model')
    return table.sort_index()


def _library_of(board: pd.DataFrame, library_of: Optional[Dict[str, str]]) -> Dict[str, str]:
    if library_of:
        return library_of
    if 'library' in board.columns:
        return dict(zip(board['model'], board['library']))
    return {}


def build_insights(
    cv: pd.DataFrame,
    board: pd.DataFrame,
    benchmark: Optional[str] = None,
    library_of: Optional[Dict[str, str]] = None,
    neural_refit: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Turn the back-test results into a written summary.

    Parameters
    ----------
    cv : pd.DataFrame
        Merged back-test table (unique_id, ds, cutoff, y + one column per model).
    board : pd.DataFrame
        Leaderboard from `evaluation.leaderboard` (sorted by MAE).
    benchmark : str, optional
        Name of the model used as the benchmark to beat.
    library_of : dict, optional
        {model name: library name}.
    neural_refit : bool, optional
        Whether neural networks were retrained in every window.

    Returns
    -------
    dict
        {'headline': str, 'best': str, 'observations': [str], 'recommendation': str,
         'caveats': [str], 'status': 'clear' | 'ahead' | 'tied' | 'single'}
    """
    if board.empty:
        return {'headline': "No results to explain.", 'best': "", 'observations': [],
                'recommendation': "", 'caveats': [], 'status': 'single'}

    lib = _library_of(board, library_of)
    wtab = _window_table(cv)
    n_windows = len(wtab)
    models = board['model'].tolist()
    mae = dict(zip(board['model'], board['MAE']))
    best = models[0]
    observations: List[str] = []
    caveats: List[str] = []

    # ---------------- headline and best model ----------------
    best_text = (f"**{best}** had the lowest average MAE ({_num(mae[best])}) "
                 f"across {n_windows} back-test window{'s' if n_windows != 1 else ''}.")
    status = 'single'
    wins_all = False
    runner_up = None
    wins_vs_runner = 0
    gap_pct = 0.0

    if len(models) >= 2:
        runner_up = models[1]
        gap_pct = (mae[runner_up] - mae[best]) / mae[runner_up] * 100 if mae[runner_up] > 0 else 0.0
        wins_vs_runner = int((wtab[best] < wtab[runner_up]).sum()) if best in wtab and runner_up in wtab else 0

        if gap_pct < TIE_GAP_PCT:
            status = 'tied'
            headline = f"{best} and {runner_up} are practically tied."
            best_text += (f" Its lead over {runner_up} is only {gap_pct:.1f}%, too small to call a winner.")
        elif wins_vs_runner == n_windows and n_windows >= MIN_WINDOWS:
            status = 'clear'
            headline = f"{best} was the strongest model."
            best_text += (f" It beat the runner-up ({runner_up}) by {gap_pct:.1f}% and was better than it "
                          f"in every window.")
        elif wins_vs_runner == n_windows:
            status = 'ahead'
            wins_all = True
            headline = f"{best} was ahead, but there is little evidence."
            best_text += (f" It beat the runner-up ({runner_up}) by {gap_pct:.1f}% and was better than it in "
                          f"{'both' if n_windows == 2 else 'the'} window{'s' if n_windows != 1 else ''}, "
                          f"but {n_windows} window{'s are' if n_windows != 1 else ' is'} too few to be sure.")
        else:
            status = 'ahead'
            headline = f"{best} was ahead on average, but not consistently."
            best_text += (f" It beat the runner-up ({runner_up}) by {gap_pct:.1f}% on average, but was "
                          f"better in only {wins_vs_runner} of {n_windows} windows.")
    else:
        headline = f"Only one model was run ({best})."

    # ---------------- observations ----------------
    if len(models) >= 2 and n_windows >= 1:
        winners = wtab.idxmin(axis=1)                      # best model of each window
        # Windows won by other models than the overall best
        for model in dict.fromkeys(winners[winners != best]):
            idx = [i + 1 for i, w in enumerate(winners) if w == model]
            where = _join([_ordinal(i) for i in idx])
            observations.append(f"**{model}** was the best model in the {where} window"
                                f"{'s' if len(idx) > 1 else ''}.")
        won = int((winners == best).sum())
        if status != 'single' and won > 0:
            observations.insert(0, f"**{best}** was the best model in {won} of {n_windows} windows.")

    # Benchmark
    bench_mae = mae.get(benchmark) if benchmark else None
    if benchmark and bench_mae is not None:
        beaters = [m for m in models if m != benchmark and mae[m] < bench_mae]
        if best == benchmark:
            observations.append(f"No model beat the benchmark (**{benchmark}**). The extra complexity of the "
                                "other models did not pay off on this data.")
        elif not beaters:
            observations.append(f"No model beat the benchmark (**{benchmark}**).")
        else:
            improve = (bench_mae - mae[best]) / bench_mae * 100 if bench_mae > 0 else 0.0
            observations.append(f"{len(beaters)} of {len(models) - 1} models beat the benchmark "
                                f"(**{benchmark}**). The best one improved its MAE by {improve:.0f}%.")

    # Worst model
    if len(models) >= 3:
        worst = models[-1]
        if mae[best] > 0 and mae[worst] > WORSE_FACTOR * mae[best]:
            observations.append(f"**{worst}** had considerably higher errors: its MAE ({_num(mae[worst])}) "
                                f"is {mae[worst] / mae[best]:.1f} times that of {best}.")

    # Stability across windows
    if len(models) >= 2 and n_windows >= MIN_WINDOWS and 'MAE_std' in board.columns:
        cv_ratio = (board['MAE_std'] / board['MAE'].replace(0, np.nan)).fillna(0)
        top = board.assign(cv=cv_ratio).sort_values('cv', ascending=False).iloc[0]
        if top['cv'] > UNSTABLE_CV:
            observations.append(f"**{top['model']}** was the least stable: its MAE changed a lot from window "
                                f"to window (standard deviation {top['cv'] * 100:.0f}% of its average).")

    # Best of each library
    by_library: Dict[str, str] = {}
    for m in models:
        by_library.setdefault(lib.get(m, ''), m)
    by_library.pop('', None)
    if len(by_library) >= 2:
        parts = [f"{LIBRARY_NAMES.get(k, k)}: {v}" for k, v in sorted(by_library.items(),
                                                                       key=lambda kv: mae[kv[1]])]
        observations.append("Best of each family: " + "; ".join(parts) + ".")

    # Ranking by RMSE
    if 'RMSE' in board.columns and len(models) >= 2:
        best_rmse = board.sort_values('RMSE').iloc[0]['model']
        if best_rmse != best:
            observations.append(f"By RMSE the best model is **{best_rmse}**, not {best}. RMSE punishes large "
                                f"misses more, so {best_rmse} makes fewer big errors even if it is less accurate on "
                                "average.")

    # ---------------- recommendation ----------------
    recommendation = _recommend(status, best, runner_up, models, mae, lib, benchmark, bench_mae, wins_all)

    # ---------------- caveats ----------------
    if n_windows < MIN_WINDOWS:
        caveats.append(f"Only {n_windows} back-test window{'s' if n_windows != 1 else ''} "
                       f"{'were' if n_windows != 1 else 'was'} used, which is weak evidence. "
                       "Use 3 or more windows before drawing conclusions.")
    if any(lib.get(m) == 'NeuralForecast' for m in models) and neural_refit is False:
        caveats.append("The neural networks were trained once, before the first window, so they may be at a "
                       "disadvantage in the later windows. Tick \"Retrain the network in every window\" for a fairer "
                       "(but slower) comparison.")
    caveats.append("A back-test shows how the models would have performed in the past. Performance can change "
                   "in other periods.")

    return {'headline': headline, 'best': best_text, 'observations': observations,
            'recommendation': recommendation, 'caveats': caveats, 'status': status}


def _recommend(status: str, best: str, runner_up: Optional[str], models: List[str],
               mae: Dict[str, float], lib: Dict[str, str], benchmark: Optional[str],
               bench_mae: Optional[float], wins_all: bool = False) -> str:
    """The recommendation sentence(s)."""
    if len(models) < 2:
        return "Run more than one model to compare them."

    if benchmark and best == benchmark:
        return (f"Use the simple benchmark (**{benchmark}**). None of the other models improved on it, so "
                "they are not worth the extra complexity here.")

    # Candidates: models within CLOSE_TO_BEST_PCT of the best MAE
    limit = mae[best] * (1 + CLOSE_TO_BEST_PCT / 100) if mae[best] > 0 else mae[best]
    candidates = [m for m in models if mae[m] <= limit]
    simplest = min(candidates, key=lambda m: (COMPLEXITY.get(lib.get(m, ''), 1), mae[m]))

    if status == 'clear':
        text = (f"**{best}** is the strongest candidate: the lowest average error and better than the "
                "runner-up in every window.")
        if simplest != best and len(candidates) > 1:
            text += (f" If speed or simplicity matter, **{simplest}** is within {CLOSE_TO_BEST_PCT:.0f}% of it "
                     "and is easier to run.")
        return text + " Performance may still vary in other time periods."

    if len(candidates) > 1:
        names = _join(candidates[:4])
        if simplest == best:
            return (f"{names} are close. **{best}** is both the most accurate and the simplest of them, "
                    "so it is a reasonable choice.")
        return (f"{names} are close in accuracy. Since the differences are small, prefer the simpler and "
                f"faster **{simplest}** unless you have a reason to pick {best}.")
    if wins_all:
        return (f"**{best}** has the lowest average error, but with so few windows this is only a first "
                "indication. Run more windows to confirm it.")
    return (f"**{best}** has the lowest average error, but the lead is not consistent across windows. "
            "Treat it as a candidate and check it on more windows.")
