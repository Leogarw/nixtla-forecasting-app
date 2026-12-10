"""
Data Explorer tab (Streamlit interface of explorer.py).

Shows the series, its decomposition, the ACF / PACF and the stationarity tests,
each with a short plain-language reading underneath. All the computation lives
in explorer.py; this file only draws the page.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from i18n import t
except Exception:      # translations are optional: without them the app is simply in English
    def t(text):
        return text
from plotly.subplots import make_subplots

import explorer as ex


@st.cache_data(show_spinner=False)
def _decompose(df: pd.DataFrame, period: int, multiplicative: bool):
    return ex.decompose(df, period, multiplicative)


@st.cache_data(show_spinner=False)
def _correlations(y: pd.Series, season_length: int):
    return ex.acf_pacf(y, season_length)


@st.cache_data(show_spinner=False)
def _stationarity(y: pd.Series):
    return ex.stationarity_tests(y)


def _plot_series(data: pd.DataFrame, analysed: pd.DataFrame, label: str) -> go.Figure:
    """The original series, and below it the transformed one if a transformation is chosen."""
    transformed = label != ex.SERIES_CHOICES['original']
    rows = 2 if transformed else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("Original series", label) if transformed else None)
    fig.add_trace(go.Scatter(x=data['ds'], y=data['y'], mode='lines', name='Original',
                             line=dict(color='#1f77b4')), row=1, col=1)
    if transformed:
        fig.add_trace(go.Scatter(x=analysed['ds'], y=analysed['y'], mode='lines', name=label,
                                 line=dict(color='#ff7f0e')), row=2, col=1)
        fig.add_hline(y=0, line_dash='dot', line_color='gray', row=2, col=1)
    fig.update_layout(template='plotly_white', height=300 if not transformed else 460,
                      showlegend=False, margin=dict(t=30, b=10))
    return fig


def _reading(text: str) -> None:
    """The plain-language interpretation box."""
    st.info(t("📝 **What this means**") + "\n\n" + text)


def render_explorer(data: pd.DataFrame, season_length: int) -> None:
    """
    Draw the Data Explorer.

    Parameters
    ----------
    data : pd.DataFrame
        One series with columns ['ds', 'y'].
    season_length : int
        Season length chosen in the sidebar (used for the decomposition, the
        seasonal difference and the ACF).
    """
    st.subheader(t("🔎 Data Explorer"))
    st.caption(t('Look at the data before modelling it. Season length used: **{0}** (change it in the sidebar).').format(season_length))

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        d = int(st.number_input(
            t("Regular differences"), 0, 3, 0, key='exp_d',
            help=t("How many times to subtract the previous value (y[t] - y[t-1]). One difference removes a "
                 "trend; two remove a trend that is itself changing speed (a curve). More is rarely useful and "
                 "adds noise.")))
    with col_b:
        D = int(st.number_input(
            t("Seasonal differences"), 0, 2, 0, key='exp_D',
            help=t("How many times to subtract the value of one season ago (y[t] - y[t-m], m = season length). "
                 "It removes a repeating seasonal pattern.")))
    with col_c:
        multiplicative = st.radio(
            t("Decomposition type"), ["Additive", "Multiplicative"], horizontal=True,
            key='exp_mult',
            help=t("Additive: the seasonal swings have a constant size. Multiplicative: they grow with the "
                 "level of the series (the seasonal and residual panels then show factors around 1.0). "
                 "It needs strictly positive values.")) != "Additive"

    # ---- the series to analyse
    try:
        values = ex.difference_series(data['y'], d, D, season_length)
        label = ex.difference_label(d, D)
    except ValueError as e:
        st.warning(t('{0} Showing the original series instead.').format(e))
        values, label = ex.transform_series(data['y'], 'original', season_length), ex.SERIES_CHOICES['original']
    analysed = pd.DataFrame({'ds': data['ds'].iloc[len(data) - len(values):].to_numpy(), 'y': values.to_numpy()})
    st.plotly_chart(_plot_series(data, analysed, label), use_container_width=True)

    # ---- decomposition (always of the original series)
    st.markdown(t("#### Trend, seasonality and residual"))
    if d > 0 or D > 0:
        st.caption(t("This decomposition is always of the ORIGINAL series, not of the differenced one above: "
                     "it shows the trend and seasonality that the differencing is meant to remove."))
    try:
        components, used_log = _decompose(data[['ds', 'y']], season_length, multiplicative)
    except ValueError as e:
        st.info(str(e))
    else:
        st.plotly_chart(ex.plot_decomposition(components, used_log), use_container_width=True)
        _reading(ex.interpret_decomposition(components, season_length, used_log, multiplicative))

    # ---- seasonal plot: one line per cycle
    st.markdown(t("#### Seasonal plot"))
    st.caption(t("Every cycle (for example every year) is drawn as its own line, oldest in light blue and newest "
               "in dark blue. If the lines follow the same shape, there is seasonality."))
    try:
        table, cycle_name, x_title, ticks = ex.cycle_table(data[['ds', 'y']], season_length)
    except ValueError as e:
        st.info(str(e))
    else:
        st.plotly_chart(ex.plot_cycles(table, cycle_name, x_title, ticks), use_container_width=True)
        _reading(ex.interpret_cycles(table, season_length, cycle_name))

    # ---- ACF / PACF (of the selected series)
    st.markdown(t("#### Autocorrelation (ACF and PACF)"))
    st.caption(t('Computed on: {0}. Bars outside the dashed band (red) are statistically different from zero.').format(label.lower()))
    try:
        correlations = _correlations(values, season_length)
    except ValueError as e:
        st.info(str(e))
    else:
        st.plotly_chart(ex.plot_acf_pacf(correlations), use_container_width=True)
        _reading(ex.interpret_correlation(correlations, season_length))

    # ---- stationarity tests (of the selected series)
    st.markdown(t("#### Stationarity tests (ADF and KPSS)"))
    st.caption(t('Computed on: {0}. The two tests start from opposite assumptions, so reading them together is more reliable than reading either one alone.').format(label.lower()))
    table, verdict = _stationarity(values)
    if not table.empty:
        st.dataframe(table, hide_index=True, use_container_width=True)
    _reading(verdict)
    if d > 0 or D > 0:
        st.warning(t("These tests were run on the DIFFERENCED series, so 'stationary' here means the differencing "
                     "worked, not that the original series needs no differencing. Set both differences to 0 to "
                     "test the original series."))
