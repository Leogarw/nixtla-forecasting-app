"""
Forecast of the FUTURE: the part of the series nobody has seen yet.

The back-test measures how good each model is on the past. Here every selected
model is fitted on ALL the data and asked for the next `h` periods, and a
prediction interval is added where the library can give one:

- StatsForecast: model-based intervals (they assume normally distributed errors).
- MLForecast: conformal intervals, built from the errors the model made on the
  last windows of the data (no assumption about the error distribution).
- NeuralForecast: no interval here (it needs a different loss function), and
  the app says so.

Pure computation, no Streamlit code.
"""

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'full_pipeline'))

CONFORMAL_WINDOWS = 2


def _band(fc: pd.DataFrame, model: str, level: int) -> Optional[pd.DataFrame]:
    """The lower / upper columns of a model, if the library returned them."""
    lo, hi = f"{model}-lo-{level}", f"{model}-hi-{level}"
    if lo in fc.columns and hi in fc.columns:
        return pd.DataFrame({'ds': fc['ds'].to_numpy(), 'lo': fc[lo].to_numpy(), 'hi': fc[hi].to_numpy()})
    return None


def _tidy(fc: pd.DataFrame) -> pd.DataFrame:
    if 'unique_id' not in fc.columns:
        fc = fc.reset_index()
    return fc


def forecast_future(
    df: pd.DataFrame,
    h: int,
    freq: str,
    season_length: int,
    stats_sel: List[str],
    ml_sel: List[str],
    neural_sel: List[str],
    lags: List[int],
    rolling_windows: List[int],
    target_diffs: List[int],
    input_size: int,
    max_steps: int,
    level: int = 95,
    ml_direct: bool = False,
    stats_params: Optional[Dict[str, dict]] = None,
    date_features: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Fit every selected model on all the data and forecast the next `h` periods.

    Parameters
    ----------
    df : pd.DataFrame
        Columns ['unique_id', 'ds', 'y'] (one series).
    stats_sel, ml_sel, neural_sel : list of str
        Model keys of each library (as in STATS_LABELS, ML_LABELS, NEURAL_LABELS).
    level : int
        Confidence level of the prediction intervals, e.g. 95.

    Returns
    -------
    dict with
        'forecast'   : DataFrame ['ds'] + one column per model
        'bands'      : {model: DataFrame ['ds', 'lo', 'hi']} for the models that have one
        'library_of' : {model: library}
        'errors'     : {library: message} for libraries that failed
        'notes'      : list of short messages (for example, intervals not available)
    """
    out: Dict[str, Any] = {'forecast': None, 'bands': {}, 'library_of': {}, 'errors': {}, 'notes': []}
    frames: List[pd.DataFrame] = []

    # ---------------- StatsForecast ----------------
    if stats_sel:
        try:
            from statsforecast import StatsForecast
            from df_statsforecast import StatsforecastForecaster, STATS_LABELS
            models = [StatsforecastForecaster(model_type=m, freq=freq, season_length=season_length,
                                            **(stats_params or {}).get(m, {}))
                      ._create_model(alias=STATS_LABELS[m]) for m in stats_sel]
            sf = StatsForecast(models=models, freq=freq, n_jobs=1)
            fc = _tidy(sf.forecast(df=df, h=h, level=[level]))
            for m in stats_sel:
                name = STATS_LABELS[m]
                out['library_of'][name] = 'StatsForecast'
                band = _band(fc, name, level)
                if band is not None:
                    out['bands'][name] = band
                else:
                    out['notes'].append(f"{name}: this model gives no prediction interval.")
            frames.append(fc[['ds'] + [STATS_LABELS[m] for m in stats_sel]])
        except Exception as e:  # noqa: BLE001
            out['errors']['StatsForecast'] = str(e)

    # ---------------- MLForecast ----------------
    if ml_sel:
        try:
            from mlforecast import MLForecast
            from df_mlforecast import MLForecastForecaster, ML_LABELS
            models = {ML_LABELS[m]: MLForecastForecaster(model_type=m, freq=freq, lags=lags)._create_model()
                      for m in ml_sel}
            lag_transforms = None
            if rolling_windows:
                from mlforecast.lag_transforms import RollingMean
                lag_transforms = {1: [RollingMean(window_size=w) for w in rolling_windows]}
            target_transforms = None
            if target_diffs:
                from mlforecast.target_transforms import Differences
                target_transforms = [Differences(list(target_diffs))]
            mlf = MLForecast(models=models, freq=freq, lags=lags, lag_transforms=lag_transforms,
                             target_transforms=target_transforms, date_features=list(date_features or []))
            direct_kw = {'max_horizon': h} if ml_direct else {}
            fc, with_bands, last_error = None, False, ''
            try:
                from mlforecast.utils import PredictionIntervals
                # conformal intervals need `n_windows` extra windows of `h` rows; try 2 and then 1
                for n_windows in (CONFORMAL_WINDOWS, 1):
                    try:
                        mlf.fit(df, prediction_intervals=PredictionIntervals(n_windows=n_windows, h=h), **direct_kw)
                        fc = _tidy(mlf.predict(h, level=[level]))
                        with_bands = True
                        break
                    except Exception as e:  # noqa: BLE001
                        last_error = str(e)
            except Exception as e:  # noqa: BLE001
                last_error = str(e)
            if not with_bands:
                out['notes'].append(
                    "MLForecast: the interval could not be built, so only the forecast is shown. The usual causes "
                    "are (1) too few rows for this horizon (conformal intervals need roughly "
                    f"{CONFORMAL_WINDOWS} x {h} extra rows after the lags and differences), so try fewer periods "
                    "to forecast, or (2) a Frequency in the sidebar that does not match the dates of the data. "
                    f"Library message: {last_error[:140]}")
                mlf.fit(df, **direct_kw)
                fc = _tidy(mlf.predict(h))
            for m in ml_sel:
                name = ML_LABELS[m]
                out['library_of'][name] = 'MLForecast'
                band = _band(fc, name, level) if with_bands else None
                if band is not None:
                    out['bands'][name] = band
            frames.append(fc[['ds'] + [ML_LABELS[m] for m in ml_sel]])
        except Exception as e:  # noqa: BLE001
            out['errors']['MLForecast'] = str(e)

    # ---------------- NeuralForecast ----------------
    if neural_sel:
        try:
            from neuralforecast import NeuralForecast
            from df_neuralforecast import NeuralForecastForecaster, NEURAL_LABELS
            models = [NeuralForecastForecaster(model_type=m, freq=freq, input_size=input_size, horizon=h,
                                               max_steps=max_steps)._create_model(h=h) for m in neural_sel]
            nf = NeuralForecast(models=models, freq=freq)
            nf.fit(df=df)
            fc = _tidy(nf.predict())
            names = [NEURAL_LABELS[m] for m in neural_sel]
            for name in names:
                out['library_of'][name] = 'NeuralForecast'
            out['notes'].append("NeuralForecast: no prediction interval (it needs a different loss function).")
            frames.append(fc[['ds'] + names])
        except Exception as e:  # noqa: BLE001
            out['errors']['NeuralForecast'] = str(e)

    if frames:
        merged = frames[0]
        for frame in frames[1:]:
            merged = merged.merge(frame, on='ds', how='outer')
        out['forecast'] = merged.sort_values('ds').reset_index(drop=True)
    return out
