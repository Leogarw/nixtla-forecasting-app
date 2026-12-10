"""
Shows WHICH settings AutoARIMA and AutoETS picked.

Both models search by themselves (they keep the candidate with the lowest AICc),
so the back-test only returns forecasts. Here we refit them on the same training
data as each back-test window and read the chosen configuration back, e.g.
ARIMA(1,1,1)(0,1,1)[12] or ETS(M,A,M). The refit is only for display: it does
not change the leaderboard.
"""

from typing import List

import pandas as pd

try:
    from statsforecast import StatsForecast
    from df_statsforecast import StatsforecastForecaster, STATS_LABELS
except Exception:                      # the library is missing: the table is just skipped
    StatsForecast = None
    StatsforecastForecaster, STATS_LABELS = None, {}

AUTO_MODELS = ('auto_arima', 'auto_ets')

ETS_LETTERS = {'A': 'additive', 'Ad': 'additive damped', 'M': 'multiplicative', 'N': 'none', 'Z': 'auto'}


def _arima_text(m: dict) -> str:
    # statsforecast stores arma as (p, q, P, Q, season, d, D)
    p, q, P, Q, s, d, D = [int(v) for v in m['arma']]
    text = f"ARIMA({p},{d},{q})"
    if s > 1 and (P or Q or D):
        text += f"({P},{D},{Q})[{s}]"
    return text


def _ets_text(m: dict) -> str:
    return str(m.get('method', 'ETS'))


def _aicc(m: dict):
    for key in ('aicc', 'aic'):
        v = m.get(key)
        if v is not None:
            try:
                return round(float(v), 1)
            except (TypeError, ValueError):
                pass
    return None


def selected_configs(df: pd.DataFrame, cutoffs: List, model_types: List[str],
                     freq: str, season_length: int) -> pd.DataFrame:
    """One row per (model, window): the configuration chosen on that window's training data.

    df has columns ['unique_id', 'ds', 'y']; cutoffs are the 'cutoff' values of the
    back-test (last training date of each window).
    """
    wanted = [m for m in model_types if m in AUTO_MODELS]
    if not wanted or StatsForecast is None:
        return pd.DataFrame()
    rows = []
    for i, cutoff in enumerate(sorted(pd.to_datetime(list(cutoffs))), start=1):
        train = df[pd.to_datetime(df['ds']) <= cutoff]
        for mt in wanted:
            label = STATS_LABELS[mt]
            try:
                model = StatsforecastForecaster(model_type=mt, freq=freq,
                                                season_length=season_length)._create_model(alias=label)
                sf = StatsForecast(models=[model], freq=freq, n_jobs=1)
                sf.fit(train)
                fitted = sf.fitted_[0, 0].model_
                text = _arima_text(fitted) if mt == 'auto_arima' else _ets_text(fitted)
                rows.append({'model': label, 'window': i, 'trained_until': str(cutoff.date()),
                             'configuration': text, 'AICc': _aicc(fitted)})
            except Exception as e:      # one failure must not break the others
                rows.append({'model': label, 'window': i, 'trained_until': str(cutoff.date()),
                             'configuration': f"could not read ({type(e).__name__})", 'AICc': None})
    return pd.DataFrame(rows)
