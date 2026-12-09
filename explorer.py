"""
Exploratory analysis of a time series (Data Explorer tab).

Pure functions with no Streamlit code: they compute the decomposition, the
ACF / PACF and the ADF / KPSS stationarity tests, build the Plotly figures,
and write a short plain-language interpretation of each result.

The interpretations are rules of thumb. They say what the numbers suggest,
not what is certain.
"""

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
from statsmodels.tsa.seasonal import STL

SERIES_CHOICES = {
    'original': 'Original series',
    'diff1': 'First difference',
    'seasonal_diff': 'Seasonal difference',
}
ALPHA = 0.05


def _check_not_constant(values) -> None:
    """Raise ValueError if the series has no variation (nothing to explore)."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0 or np.ptp(x) == 0:
        raise ValueError("The series is constant (every value is the same), so there is nothing to explore.")


# ---------------------------------------------------------------------------
# Series transformations
# ---------------------------------------------------------------------------
def transform_series(y: pd.Series, kind: str, season_length: int) -> pd.Series:
    """
    Return the series to analyse.

    kind: 'original', 'diff1' (y_t - y_{t-1}) or 'seasonal_diff'
    (y_t - y_{t-m}, with m = season_length).
    """
    y = pd.Series(np.asarray(y, dtype=float))
    if kind == 'diff1':
        return y.diff().dropna().reset_index(drop=True)
    if kind == 'seasonal_diff':
        if season_length < 2 or len(y) <= season_length:
            raise ValueError("The seasonal difference needs a season length of 2 or more "
                             "and more observations than the season length.")
        return y.diff(season_length).dropna().reset_index(drop=True)
    return y


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------
def decompose(df: pd.DataFrame, period: int, multiplicative: bool = False
              ) -> Tuple[pd.DataFrame, bool]:
    """
    STL decomposition into trend, seasonal and residual components.

    Parameters
    ----------
    df : pd.DataFrame
        Columns ['ds', 'y'].
    period : int
        Season length.
    multiplicative : bool
        If True the log of the series is decomposed (the components then add up
        to the log, which turns a multiplicative pattern into an additive one).
        Ignored, with `used_log` False, if the series has values <= 0.

    Returns
    -------
    (components, used_log)
        `components` has columns ds, observed, trend, seasonal, resid.

    Raises
    ------
    ValueError
        If the series is too short for the season length.
    """
    if period < 2:
        raise ValueError("The decomposition needs a season length of 2 or more.")
    if len(df) < 2 * period:
        raise ValueError(f"The decomposition needs at least two full seasons ({2 * period} observations); "
                         f"the series has {len(df)}.")
    y = df['y'].to_numpy(dtype=float)
    _check_not_constant(y)
    used_log = bool(multiplicative and (y > 0).all())
    values = np.log(y) if used_log else y
    fit = STL(values, period=period, robust=True).fit()
    components = pd.DataFrame({
        'ds': df['ds'].to_numpy(),
        'observed': values,
        'trend': np.asarray(fit.trend),
        'seasonal': np.asarray(fit.seasonal),
        'resid': np.asarray(fit.resid),
    })
    return components, used_log


def component_strengths(components: pd.DataFrame) -> Tuple[float, float]:
    """
    Strength of the trend and of the seasonality, from 0 (none) to 1 (very strong).

    1 - Var(residual) / Var(component + residual), as proposed by Wang, Smith
    and Hyndman (2006).
    """
    resid_var = np.var(components['resid'])

    def strength(col: str) -> float:
        total = np.var(components[col] + components['resid'])
        return float(max(0.0, 1 - resid_var / total)) if total > 0 else 0.0

    return strength('trend'), strength('seasonal')


def _strength_label(value: float) -> str:
    if value >= 0.6:
        return 'strong'
    if value >= 0.3:
        return 'moderate'
    return 'weak'


def interpret_decomposition(components: pd.DataFrame, period: int, used_log: bool,
                            asked_multiplicative: bool) -> str:
    """Plain-language reading of the decomposition."""
    trend_s, seasonal_s = component_strengths(components)
    lines = [f"**Trend strength: {trend_s:.2f} ({_strength_label(trend_s)}).** "
             f"**Seasonal strength: {seasonal_s:.2f} ({_strength_label(seasonal_s)}) "
             f"with a season of {period} periods.**"]

    if trend_s >= 0.6:
        direction = 'upward' if components['trend'].iloc[-1] > components['trend'].iloc[0] else 'downward'
        lines.append(f"The series has a clear {direction} trend, so models that can follow a trend "
                     "(ARIMA with differencing, ETS with trend, or tree models given lag features) matter more "
                     "than a plain average.")
    elif trend_s < 0.3:
        lines.append("There is little trend: the series moves around a fairly stable level.")

    if seasonal_s >= 0.6:
        lines.append("The repeating seasonal pattern is strong. Seasonal models (SeasonalNaive, "
                     "seasonal ARIMA/ETS) are good benchmarks, and a wrong season length would hurt.")
    elif seasonal_s < 0.3:
        lines.append("The seasonal pattern is weak. Check the season length in the sidebar: "
                     "a wrong value hides a real pattern.")

    # Does the residual still depend on the level? (sign that the pattern is multiplicative)
    if not used_log:
        level = components['trend'].to_numpy()
        spread = np.abs(components['resid'].to_numpy())
        if len(level) > 3 and np.std(level) > 0 and np.std(spread) > 0:
            corr = float(np.corrcoef(level, spread)[0, 1])
            if corr > 0.5:
                lines.append("The residuals grow with the level of the series, which suggests a "
                             "**multiplicative** pattern. Try the multiplicative option above.")
    elif used_log:
        lines.append("Shown on a log scale: the components add up to the log of the series, "
                     "so seasonal and residual values are approximately percentage changes.")
    if asked_multiplicative and not used_log:
        lines.append("The multiplicative option needs strictly positive values, so the additive "
                     "decomposition was used instead.")
    return "\n\n".join(lines)


def plot_decomposition(components: pd.DataFrame, used_log: bool) -> go.Figure:
    """Four stacked panels: observed, trend, seasonal and residual."""
    suffix = " (log scale)" if used_log else ""
    titles = [f"Observed{suffix}", "Trend", "Seasonal", "Residual"]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=titles)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#7f7f7f']
    for i, col in enumerate(['observed', 'trend', 'seasonal', 'resid'], start=1):
        if col == 'resid':
            fig.add_trace(go.Scatter(x=components['ds'], y=components[col], mode='markers',
                                     marker=dict(size=4, color=colors[i - 1]), showlegend=False), row=i, col=1)
            fig.add_hline(y=0, line_dash='dot', line_color='gray', row=i, col=1)
        else:
            fig.add_trace(go.Scatter(x=components['ds'], y=components[col], mode='lines',
                                     line=dict(color=colors[i - 1]), showlegend=False), row=i, col=1)
    fig.update_layout(template='plotly_white', height=640, margin=dict(t=40, b=20))
    return fig


# ---------------------------------------------------------------------------
# ACF / PACF
# ---------------------------------------------------------------------------
def acf_pacf(y: pd.Series, season_length: int) -> Dict[str, np.ndarray]:
    """
    ACF and PACF of a series, with the approximate 95% band for white noise.

    Raises
    ------
    ValueError
        If the series is too short.
    """
    x = np.asarray(y, dtype=float)
    n = len(x)
    if n < 12:
        raise ValueError("At least 12 observations are needed for the ACF and PACF.")
    _check_not_constant(x)
    nlags = int(min(n // 2 - 1, max(24, 2 * season_length + 2), 80))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        acf_values = acf(x, nlags=nlags, fft=True)
        pacf_values = pacf(x, nlags=nlags, method='ywm')
    return {
        'acf': acf_values,
        'pacf': pacf_values,
        'band': 1.96 / np.sqrt(n),
        'n': n,
    }


def plot_acf_pacf(values: Dict[str, np.ndarray]) -> go.Figure:
    """ACF and PACF as bars, with the significance band."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"), horizontal_spacing=0.08)
    band = values['band']
    for col, name in ((1, 'acf'), (2, 'pacf')):
        series = values[name][1:]   # lag 0 is always 1
        lags = np.arange(1, len(series) + 1)
        outside = np.abs(series) > band
        fig.add_trace(go.Bar(x=lags, y=series, showlegend=False,
                             marker_color=np.where(outside, '#d62728', '#1f77b4')), row=1, col=col)
        for sign in (1, -1):
            fig.add_hline(y=sign * band, line_dash='dash', line_color='gray', row=1, col=col)
        fig.update_xaxes(title_text="Lag", row=1, col=col)
    fig.update_layout(template='plotly_white', height=360, margin=dict(t=40, b=20))
    return fig


def interpret_correlation(values: Dict[str, np.ndarray], season_length: int) -> str:
    """Plain-language reading of the ACF and PACF."""
    a, p, band = values['acf'], values['pacf'], values['band']
    lines: List[str] = []

    sig_acf = [k for k in range(1, len(a)) if abs(a[k]) > band]
    if not sig_acf:
        return ("No lag is outside the band, so the series looks like **white noise**: there is "
                "almost no pattern from its own past to exploit.")

    run = 0                                  # consecutive positive significant lags from lag 1
    while run + 1 < len(a) and a[run + 1] > band:
        run += 1
    if run >= 10:
        lines.append(f"The ACF stays above the band for the first {run} lags and decays slowly. "
                     "That is typical of a **trend or non-stationary series**. Differencing "
                     "usually helps (see the stationarity tests below).")
    elif run >= 1:
        lines.append(f"The ACF is significant for the first {run} lag(s) and then falls: "
                     "short-term memory, with no sign of a persistent trend.")

    m = season_length
    if 2 <= m < len(a) - 1:
        neighbours = [a[m - 1], a[m + 1]]
        if abs(a[m]) > band and a[m] > max(neighbours):
            lines.append(f"There is a peak at lag {m} (ACF = {a[m]:.2f}), which supports a "
                         f"**seasonal pattern of {m} periods**.")

    sig_pacf = [k for k in range(1, min(len(p), 13)) if abs(p[k]) > band]
    if sig_pacf:
        shown = ", ".join(str(k) for k in sig_pacf[:6]) + ("..." if len(sig_pacf) > 6 else "")
        text = f"The PACF is significant at lag(s) {shown}."
        if max(sig_pacf) <= 3 and sig_pacf == list(range(1, max(sig_pacf) + 1)):
            text += (f" A sharp cut-off after lag {max(sig_pacf)} can suggest an "
                     f"autoregressive term of order {max(sig_pacf)}.")
        lines.append(text)

    lines.append("With many lags plotted, one or two isolated bars just outside the band can "
                 "appear by chance. Look for patterns, not single bars.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Stationarity tests
# ---------------------------------------------------------------------------
def _format_p(p: float, lower_bound: bool = False, upper_bound: bool = False) -> str:
    if lower_bound and p <= 0.0101:
        return "≤ 0.01"
    if upper_bound and p >= 0.0999:
        return "≥ 0.10"
    return f"{p:.4f}"


def stationarity_tests(y: pd.Series) -> Tuple[pd.DataFrame, str]:
    """
    ADF and KPSS tests with a combined verdict.

    ADF: null = the series has a unit root (non-stationary).
    KPSS: null = the series is stationary around a level.

    Returns
    -------
    (table, verdict)
        A table with both tests, and a sentence combining their conclusions.
        If a test cannot be computed (for example a constant series) it is
        left out and the verdict says so.
    """
    x = np.asarray(y, dtype=float)
    if len(x) == 0 or np.ptp(x) == 0:
        return pd.DataFrame(), "The series is constant, so the stationarity tests do not apply."
    rows, adf_rejects, kpss_rejects = [], None, None

    try:
        stat, p, *_ = adfuller(x, autolag='AIC')
        adf_rejects = p < ALPHA
        rows.append({'Test': 'ADF', 'Null hypothesis': 'Non-stationary (unit root)',
                     'Statistic': round(float(stat), 3), 'p-value': _format_p(p),
                     'Result (5%)': 'Stationary' if adf_rejects else 'Cannot reject non-stationary'})
    except (ValueError, np.linalg.LinAlgError):
        pass

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            stat, p, *_ = kpss(x, regression='c', nlags='auto')
        kpss_rejects = p < ALPHA
        rows.append({'Test': 'KPSS', 'Null hypothesis': 'Stationary around a level',
                     'Statistic': round(float(stat), 3), 'p-value': _format_p(p, True, True),
                     'Result (5%)': 'Non-stationary' if kpss_rejects else 'Cannot reject stationary'})
    except (ValueError, np.linalg.LinAlgError):
        pass

    table = pd.DataFrame(rows)
    if adf_rejects is None or kpss_rejects is None:
        return table, ("One of the tests could not be computed (the series may be constant or too short), "
                       "so there is no combined verdict.")
    if adf_rejects and not kpss_rejects:
        verdict = ("**Both tests agree: the series looks stationary.** It can be modelled without "
                   "differencing.")
    elif not adf_rejects and kpss_rejects:
        verdict = ("**Both tests agree: the series looks non-stationary.** Differencing (or a model that "
                   "differences internally, like AutoARIMA) is recommended. Try the *First difference* option "
                   "above to check.")
    elif adf_rejects and kpss_rejects:
        verdict = ("**The tests disagree** (ADF says stationary, KPSS says non-stationary). This often "
                   "happens with a trend that is stable around a line or with structural changes. "
                   "Differencing once and testing again is a sensible next step.")
    else:
        verdict = ("**The tests are inconclusive** (neither rejects its null hypothesis). This is common "
                   "with short series, where the tests have little power, and with strong seasonality, which "
                   "confuses them. Do not read it as proof of either answer.")
    if len(x) < 30:
        verdict += (f" Note: the series has only {len(x)} observations, so these tests are unreliable.")
    return table, verdict
