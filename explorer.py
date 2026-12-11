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


def difference_series(y: pd.Series, d: int = 0, D: int = 0, season_length: int = 1) -> pd.Series:
    """
    Apply `D` seasonal differences (y_t - y_{t-m}) and then `d` regular differences
    (y_t - y_{t-1}). Both can be 2 or more, e.g. d=2 differences twice.

    Raises ValueError if there are not enough observations left (at least 10).
    """
    y = pd.Series(np.asarray(y, dtype=float))
    d, D = int(d), int(D)
    if D > 0 and season_length < 2:
        raise ValueError("The seasonal difference needs a season length of 2 or more.")
    lost = D * (season_length if D > 0 else 0) + d
    if len(y) - lost < 10:
        raise ValueError(f"These differences use {lost} observations and the series has {len(y)}, "
                         "so fewer than 10 would be left. Use fewer differences.")
    for _ in range(D):
        y = y.diff(season_length).dropna()
    for _ in range(d):
        y = y.diff().dropna()
    return y.reset_index(drop=True)


def difference_label(d: int = 0, D: int = 0) -> str:
    """Name of the transformed series, e.g. 'Seasonal difference x1 + first difference x2'."""
    parts = []
    if D:
        parts.append(f"seasonal difference x{D}")
    if d:
        parts.append(f"{'first' if d == 1 and not D else 'regular'} difference x{d}")
    return " + ".join(parts).capitalize() if parts else SERIES_CHOICES['original']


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
        trend = components['trend'].dropna().to_numpy()
        steps = np.diff(trend)
        share_up = float((steps > 0).mean()) if len(steps) else 0.5
        if share_up >= 0.8:
            shape = "rises steadily"
        elif share_up <= 0.2:
            shape = "falls steadily"
        else:
            shape = (f"goes up and down over the years (it starts around {trend[0]:.2f} and ends around "
                     f"{trend[-1]:.2f}, but it is not a straight line)")
        lines.append(f"The trend component is strong and {shape}. A high trend strength means the series moves "
                     "slowly and persistently instead of jumping around, not necessarily that it keeps rising. "
                     "Models that can follow a changing level (ARIMA with differencing, ETS with trend, or tree "
                     "models given lag features) matter more than a plain average.")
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
        lines.append("Multiplicative decomposition: the series is trend x seasonal x residual. The seasonal and "
                     "residual panels show **factors** around 1.0: for example a seasonal value of 1.20 means "
                     "that period is about 20% above the trend, and 0.85 means about 15% below.")
    if asked_multiplicative and not used_log:
        lines.append("The multiplicative option needs strictly positive values, so the additive "
                     "decomposition was used instead.")
    return "\n\n".join(lines)


def plot_decomposition(components: pd.DataFrame, used_log: bool) -> go.Figure:
    """
    Four stacked panels: observed, trend, seasonal and residual.

    With a multiplicative decomposition (`used_log`) the components are computed on
    the log scale; here they are converted back, so the trend is in the original
    units and the seasonal and residual panels are factors around 1.
    """
    comp = components.copy()
    if used_log:
        for col in ['observed', 'trend', 'seasonal', 'resid']:
            comp[col] = np.exp(comp[col])
        titles = ["Observed", "Trend", "Seasonal (factor, 1.0 = no effect)", "Residual (factor, 1.0 = no error)"]
        center = 1.0
    else:
        titles = ["Observed", "Trend", "Seasonal", "Residual"]
        center = 0.0
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=titles)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#7f7f7f']
    for i, col in enumerate(['observed', 'trend', 'seasonal', 'resid'], start=1):
        if col == 'resid':
            fig.add_trace(go.Scatter(x=comp['ds'], y=comp[col], mode='markers',
                                     marker=dict(size=4, color=colors[i - 1]), showlegend=False), row=i, col=1)
            fig.add_hline(y=center, line_dash='dot', line_color='gray', row=i, col=1)
        else:
            fig.add_trace(go.Scatter(x=comp['ds'], y=comp[col], mode='lines',
                                     line=dict(color=colors[i - 1]), showlegend=False), row=i, col=1)
            if col == 'seasonal':
                fig.add_hline(y=center, line_dash='dot', line_color='gray', row=i, col=1)
    fig.update_layout(template='plotly_white', height=640, margin=dict(t=40, b=20))
    return fig


# ---------------------------------------------------------------------------
# Seasonal plot: one line per cycle (e.g. one line per year)
# ---------------------------------------------------------------------------
MAX_CYCLES = 12
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def cycle_table(df: pd.DataFrame, season_length: int) -> Tuple[pd.DataFrame, str, str, Optional[List[str]]]:
    """
    Split the series into cycles of `season_length` observations.

    Returns (table, cycle_name, x_title, tick_labels). `table` has columns
    cycle, pos (position inside the cycle, from 1) and y. When the calendar makes
    the cycle obvious (months in a year, quarters in a year, days in a week...) the
    cycles follow the calendar; otherwise the series is cut every `season_length`
    observations, counting back from the end so the latest cycle is complete.

    Raises ValueError if the series has fewer than two cycles.
    """
    m = int(season_length)
    if m < 2:
        raise ValueError("The seasonal plot needs a season length of 2 or more.")
    if len(df) < 2 * m:
        raise ValueError(f"The seasonal plot needs at least two full cycles ({2 * m} observations); "
                         f"the series has {len(df)}.")
    ds = pd.to_datetime(df['ds']).reset_index(drop=True)
    y = df['y'].reset_index(drop=True).astype(float)
    step = ds.diff().dt.days.median() if len(ds) > 1 else np.nan
    cycle_name, x_title, ticks = 'cycle', 'Position in the cycle', None
    if m == 12 and 27 <= step <= 32:
        cycle, pos, cycle_name, x_title, ticks = ds.dt.year, ds.dt.month, 'year', 'Month', MONTHS
    elif m == 4 and 88 <= step <= 93:
        cycle, pos, cycle_name, x_title, ticks = ds.dt.year, ds.dt.quarter, 'year', 'Quarter', ['Q1', 'Q2', 'Q3', 'Q4']
    elif m == 7 and step == 1:
        iso = ds.dt.isocalendar()
        cycle = iso['year'].astype(int) * 100 + iso['week'].astype(int)
        pos, cycle_name, x_title, ticks = ds.dt.weekday + 1, 'week', 'Day of the week', WEEKDAYS
    elif m in (365, 366) and step == 1:
        cycle, pos, cycle_name, x_title = ds.dt.year, ds.dt.dayofyear, 'year', 'Day of the year'
    elif m == 24 and step < 1:
        cycle, pos, cycle_name, x_title = ds.dt.strftime('%Y-%m-%d'), ds.dt.hour + 1, 'day', 'Hour'
    else:
        idx = np.arange(len(y))[::-1]               # count back from the end
        cycle = pd.Series(-(idx // m))
        pos = pd.Series(m - (idx % m))
        cycle_name = 'cycle'
    table = pd.DataFrame({'cycle': cycle.to_numpy(), 'pos': pos.to_numpy(), 'y': y.to_numpy()})
    return table, cycle_name, x_title, ticks


def _complete_cycles(table: pd.DataFrame, season_length: int) -> List:
    """Cycles that have a value in every position (the first or last one may be partial)."""
    sizes = table.groupby('cycle')['pos'].nunique()
    full = sizes.max() if len(sizes) else 0
    return [c for c, n in sizes.items() if n == full] if full >= 2 else []


def plot_cycles(table: pd.DataFrame, cycle_name: str, x_title: str, ticks: Optional[List[str]]) -> go.Figure:
    """One line per cycle, light for old cycles and dark for recent ones, plus the average."""
    cycles = sorted(table['cycle'].unique())[-MAX_CYCLES:]
    old, new = (187, 212, 240), (8, 48, 107)
    fig = go.Figure()
    for i, c in enumerate(cycles):
        frac = i / max(1, len(cycles) - 1)
        color = "rgb(%d,%d,%d)" % tuple(int(o + (n - o) * frac) for o, n in zip(old, new))
        g = table[table['cycle'] == c].sort_values('pos')
        fig.add_trace(go.Scatter(x=g['pos'], y=g['y'], mode='lines+markers', name=str(c),
                                 line=dict(color=color, width=3.5 if i == len(cycles) - 1 else 1.8),
                                 marker=dict(size=4)))
    mean = table[table['cycle'].isin(cycles)].groupby('pos')['y'].mean().reset_index()
    fig.add_trace(go.Scatter(x=mean['pos'], y=mean['y'], mode='lines', name='Average',
                             line=dict(color='#ff7f0e', width=3, dash='dash')))
    fig.update_layout(template='plotly_white', height=380, margin=dict(t=20, b=20),
                      xaxis_title=x_title, yaxis_title='Value',
                      legend=dict(title=cycle_name.capitalize(), orientation='v'))
    if ticks:
        fig.update_xaxes(tickmode='array', tickvals=list(range(1, len(ticks) + 1)), ticktext=ticks)
    return fig


def interpret_cycles(table: pd.DataFrame, season_length: int, cycle_name: str) -> str:
    """Plain-language reading of the seasonal plot."""
    cycles = [c for c in _complete_cycles(table, season_length)][-MAX_CYCLES:]
    if len(cycles) < 2:
        return "There are fewer than two complete cycles, so the pattern cannot be compared yet."
    profiles = []
    for c in cycles:
        g = table[table['cycle'] == c].sort_values('pos')['y'].to_numpy()
        profiles.append(g - g.mean())
    profiles = np.array(profiles)
    n = len(profiles)
    pairs = [np.corrcoef(profiles[i], profiles[j])[0, 1] for i in range(n) for j in range(i + 1, n)
             if np.std(profiles[i]) > 0 and np.std(profiles[j]) > 0]
    agreement = float(np.mean(pairs)) if pairs else 0.0
    lines = []
    if agreement >= 0.8:
        lines.append(f"**The {cycle_name}s follow almost the same shape (average similarity {agreement:.2f}).** "
                     "That is a strong, stable seasonal pattern: the same periods are high and low every "
                     f"{cycle_name}.")
    elif agreement >= 0.5:
        lines.append(f"**The {cycle_name}s share part of the same shape (average similarity {agreement:.2f}).** "
                     "There is a seasonal pattern, but it is not perfectly stable.")
    else:
        lines.append(f"**The {cycle_name}s do not follow a common shape (average similarity {agreement:.2f}).** "
                     "There is little evidence of seasonality for this season length. Check the season length "
                     "in the sidebar.")
    means = np.array([table[table['cycle'] == c]['y'].mean() for c in cycles])
    if n >= 3 and np.std(means) > 0:
        slope = float(np.corrcoef(np.arange(n), means)[0, 1])
        if slope >= 0.8:
            lines.append(f"The lines are stacked from bottom to top: each {cycle_name} is higher than the "
                         "previous one, which points to an **upward trend**.")
        elif slope <= -0.8:
            lines.append(f"The lines are stacked from top to bottom: each {cycle_name} is lower than the "
                         "previous one, which points to a **downward trend**.")
    amp = [float(np.ptp(table[table['cycle'] == c]['y'])) for c in cycles]
    if amp[0] > 0 and amp[-1] / amp[0] > 1.3:
        lines.append(f"The seasonal swings are larger in recent {cycle_name}s than in the first ones. When the swings "
                     "grow with the level, the pattern is **multiplicative**: try that option in the decomposition.")
    return "\n\n".join(lines)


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
