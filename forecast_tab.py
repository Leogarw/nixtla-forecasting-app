"""
Forecast tab (Streamlit interface of future_forecast.py).

Fits the models chosen in the sidebar on ALL the data and shows what they predict
for the periods that have not happened yet, with a prediction interval for the
models that can give one.
"""

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from i18n import t
except Exception:      # translations are optional: without them the app is simply in English
    def t(text):
        return text

from future_forecast import forecast_future

COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22']
LEVELS = [80, 90, 95]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _plot(history: pd.DataFrame, result: Dict[str, Any], shown: List[str], band_model: Optional[str],
          level: int) -> go.Figure:
    fc = result['forecast']
    models = list(fc.columns[1:])
    n_hist = min(len(history), max(3 * len(fc), 36))
    hist = history.tail(n_hist)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist['ds'], y=hist['y'], mode='lines', name='Actual',
                             line=dict(color='#444444', width=2)))
    if band_model and band_model in result['bands'] and band_model in shown:
        b = result['bands'][band_model]
        color = COLORS[models.index(band_model) % len(COLORS)]
        fig.add_trace(go.Scatter(x=pd.concat([b['ds'], b['ds'][::-1]]), y=pd.concat([b['hi'], b['lo'][::-1]]),
                                 fill='toself', fillcolor=_rgba(color, 0.18), line=dict(width=0),
                                 name=f"{band_model} {level}% interval", hoverinfo='skip'))
    for i, m in enumerate(models):
        if m in shown:
            fig.add_trace(go.Scatter(x=fc['ds'], y=fc[m], mode='lines+markers', name=m,
                                     line=dict(color=COLORS[i % len(COLORS)], width=2.5), marker=dict(size=5)))
    last = history['ds'].iloc[-1]
    fig.add_shape(type='line', x0=last, x1=last, y0=0, y1=1, yref='paper',
                  line=dict(color='gray', dash='dot'))
    fig.add_annotation(x=last, y=1, yref='paper', text="forecast starts", showarrow=False,
                       xanchor='right', yanchor='bottom', font=dict(color='gray'))
    fig.update_layout(template='plotly_white', height=450, margin=dict(t=30, b=20),
                      legend=dict(orientation='h', y=-0.15), yaxis_title='Value')
    return fig


def render_forecast(
    history: pd.DataFrame,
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
    default_h: int,
    best_model: Optional[str] = None,
    ml_direct: bool = False,
    key_prefix: str = 'fc',
    stats_params: Optional[Dict[str, dict]] = None,
    signature: Optional[Any] = None,
    date_features: Optional[List[str]] = None,
) -> None:
    """
    Draw the Forecast tab.

    Parameters
    ----------
    history : pd.DataFrame
        The series, columns ['ds', 'y'].
    stats_sel, ml_sel, neural_sel : list of str
        Models chosen in the sidebar (keys of each library).
    best_model : str, optional
        Name of the winner of the last back-test (its interval is shown by default).
    """
    st.subheader(t("🔮 Forecast the future"))
    st.caption(t("The back-test tells you which models were good on the past. Here the models chosen in the sidebar "
               "are trained on **all** the data and predict periods that have **not happened yet**. "
               "Nobody knows the real values, so a forecast is a best guess, not a promise."))
    if not (stats_sel or ml_sel or neural_sel):
        st.info(t("👈 Select at least one model in the sidebar."))
        return

    col_h, col_l = st.columns(2)
    with col_h:
        h = int(st.number_input(t("Periods to forecast"), 1, 500, int(default_h), key=f'{key_prefix}_h'))
    with col_l:
        level = int(st.selectbox(t("Prediction interval"), LEVELS, index=LEVELS.index(95), key=f'{key_prefix}_level',
                                 format_func=lambda v: f"{v}%",
                                 help=t("The range where the real value should fall with this probability. "
                                      "A higher level gives a wider band.")))
    if neural_sel:
        st.caption(t("The neural network is trained once on all the data, so this can take a few minutes."))

    if st.button(t("Generate forecast"), type="primary", use_container_width=True, key=f'{key_prefix}_run'):
        df = history[['ds', 'y']].copy()
        df.insert(0, 'unique_id', '1')
        with st.spinner(t("Training the models on all the data...")):
            result = forecast_future(df, h, freq, season_length, stats_sel, ml_sel, neural_sel, lags,
                                     rolling_windows, target_diffs, input_size, max_steps, level,
                                     ml_direct=ml_direct, stats_params=stats_params,
                                     date_features=date_features)
        st.session_state[f'{key_prefix}_result'] = {'result': result, 'level': level, 'h': h, 'sig': signature}

    saved = st.session_state.get(f'{key_prefix}_result')
    if saved and saved.get('sig') != signature:       # the model or the data changed since this forecast
        st.session_state.pop(f'{key_prefix}_result', None)
        saved = None
    if not saved:
        return
    result, level = saved['result'], saved['level']
    for lib, err in result['errors'].items():
        st.warning(t('{0} failed and is not in the forecast: {1}').format(lib, err))
    fc = result['forecast']
    if fc is None:
        st.error(t("No model could produce a forecast. Check the warnings above."))
        return

    models = list(fc.columns[1:])
    shown = st.multiselect(t("Models to show"), models, default=models, key=f'{key_prefix}_shown')
    with_band = [m for m in models if m in result['bands']]
    band_model = None
    if with_band:
        default_band = best_model if best_model in with_band else with_band[0]
        band_model = st.selectbox(t('Show the {0}% interval of').format(level), with_band,
                                  index=with_band.index(default_band), key=f'{key_prefix}_band')
    st.plotly_chart(_plot(history, result, shown, band_model, level), use_container_width=True)

    with st.expander(t("How to read the interval"), expanded=False):
        st.markdown(
            t("- The shaded band is the **{0}% prediction interval**: if the model's assumptions hold, the real value should fall inside it about {1} times out of 100.\n- **StatsForecast** intervals come from the model itself and assume normally distributed errors.\n- **MLForecast** intervals are *conformal*: they are built from the errors the model made in the last windows of your data, with no assumption about the error distribution.\n- The band gets **wider the further ahead** you look, because uncertainty accumulates.\n- If the models disagree a lot with each other, treat the forecast with more caution.\n- All intervals assume the future behaves like the past. A sudden change (a crisis, a new product) is not in them.").format(level, level)
        )
    for note in result['notes']:
        st.caption(t('ℹ️ {0}').format(note))

    table = fc.copy()
    for m, b in result['bands'].items():
        merged = b.rename(columns={'lo': f"{m}_lo_{level}", 'hi': f"{m}_hi_{level}"})
        table = table.merge(merged, on='ds', how='left')
    st.dataframe(table.round(3), use_container_width=True, hide_index=True)
    st.download_button(t("Download forecast CSV"), table.to_csv(index=False), "forecast.csv", "text/csv",
                       key=f'{key_prefix}_dl')
