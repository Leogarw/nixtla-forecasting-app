"""
"Compare models" mode of the app (Track 2).

Runs several models from the three Nixtla libraries in ONE run, back-tests
them with `cross_validation` over several windows and shows a leaderboard and
a combined plot of the best models.

streamlit_app.py only calls `render_compare_tab`; the heavy lifting lives in
the `cross_validate_*` functions of the three df_*.py modules and in
evaluation.py.
"""

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from evaluation import leaderboard, merge_cv_results, window_metrics

sys.path.insert(0, str(Path(__file__).parent / 'full_pipeline'))

# Each library is imported on its own, so one broken install does not hide
# the other two.
IMPORT_ERRORS: Dict[str, str] = {}
try:
    from df_statsforecast import cross_validate_stats, STATS_LABELS
except Exception as e:  # noqa: BLE001
    cross_validate_stats, STATS_LABELS = None, {}
    IMPORT_ERRORS['StatsForecast'] = str(e)
try:
    from df_mlforecast import cross_validate_ml, ML_LABELS
except Exception as e:  # noqa: BLE001
    cross_validate_ml, ML_LABELS = None, {}
    IMPORT_ERRORS['MLForecast'] = str(e)
try:
    from df_neuralforecast import cross_validate_neural, NEURAL_LABELS
except Exception as e:  # noqa: BLE001
    cross_validate_neural, NEURAL_LABELS = None, {}
    IMPORT_ERRORS['NeuralForecast'] = str(e)

# Models offered in the sidebar (the others of each module also work)
STATS_OFFERED = [m for m in ['auto_arima', 'auto_ets', 'seasonal_naive', 'naive', 'rw_drift']
                 if m in STATS_LABELS]
ML_OFFERED = [m for m in ['lightgbm', 'xgboost', 'random_forest', 'linear'] if m in ML_LABELS]
NEURAL_OFFERED = [m for m in ['nhits', 'lstm', 'gru', 'rnn', 'mlp'] if m in NEURAL_LABELS]


def _run_library(
    library: str,
    fn: Callable[..., pd.DataFrame],
    labels: Dict[str, str],
    selected: List[str],
    frames: List[pd.DataFrame],
    errors: Dict[str, str],
    library_of: Dict[str, str],
    **kwargs: Any,
) -> None:
    """Run one library; a failure is recorded instead of stopping everything."""
    if not selected:
        return
    try:
        frames.append(fn(model_types=selected, **kwargs))
        for m in selected:
            library_of[labels[m]] = library
    except Exception as e:  # noqa: BLE001
        errors[library] = str(e)


def plot_top_models(
    history: pd.DataFrame,
    cv: pd.DataFrame,
    board: pd.DataFrame,
    k: int,
    cutoff: pd.Timestamp,
    unique_id: str,
) -> go.Figure:
    """Actual series + the forecasts of the top-k models in one back-test window."""
    top = board['model'].head(k).tolist()
    win = cv[(cv['unique_id'] == unique_id) & (cv['cutoff'] == cutoff)].sort_values('ds')
    hist = history[(history['unique_id'] == unique_id)
                   & (history['ds'] <= win['ds'].max())].sort_values('ds')
    hist = hist.tail(max(3 * len(win), 24))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist['ds'], y=hist['y'], mode='lines',
                             name='Actual', line=dict(color='#1f77b4', width=2)))
    for model in top:
        fig.add_trace(go.Scatter(x=win['ds'], y=win[model], mode='lines+markers',
                                 name=model, line=dict(dash='dash', width=2),
                                 marker=dict(size=5)))
    fig.add_shape(type='line', x0=cutoff, x1=cutoff, y0=0, y1=1, yref='paper',
                  line=dict(color='gray', dash='dot'))
    fig.update_layout(
        title=f"Top {len(top)} models, window with cutoff {pd.Timestamp(cutoff).date()}",
        xaxis_title="Date", yaxis_title="Value", hovermode='x unified',
        template='plotly_white', height=480,
    )
    return fig


def render_compare_tab(
    data: pd.DataFrame,
    frequency_options: Dict[str, str],
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Draw the sidebar controls and the main area of the comparison mode.

    Parameters
    ----------
    data : pd.DataFrame
        One series with columns ['ds', 'y'] (already cleaned).
    frequency_options : dict
        {label: pandas frequency alias} shown in the Frequency selector.
    metadata : dict, optional
        Sample-dataset hints: 'freq', 'season_length', 'recommended_horizon'.
    """
    metadata = metadata or {}
    st.header("🏁 Compare models (rolling back-test)")
    st.markdown(
        "Several models are trained in **one run** and tested on **several "
        "time windows** (`cross_validation`). The metrics are averaged over "
        "the windows and the models are ranked in a leaderboard."
    )

    for lib, err in IMPORT_ERRORS.items():
        st.warning(f"{lib} is not available and will be skipped: {err}")

    # ---------------- sidebar ----------------
    sb = st.sidebar
    sb.subheader("2. Models to compare")
    stats_sel = sb.multiselect(
        "StatsForecast (statistical)", STATS_OFFERED,
        default=[m for m in ['auto_arima', 'auto_ets', 'seasonal_naive'] if m in STATS_OFFERED],
        format_func=lambda m: STATS_LABELS[m], key='cmp_stats',
    ) if STATS_OFFERED else []
    ml_sel = sb.multiselect(
        "MLForecast (machine learning)", ML_OFFERED,
        default=[m for m in ['lightgbm'] if m in ML_OFFERED],
        format_func=lambda m: ML_LABELS[m], key='cmp_ml',
    ) if ML_OFFERED else []
    neural_sel = sb.multiselect(
        "NeuralForecast (neural networks)", NEURAL_OFFERED,
        default=[m for m in ['nhits'] if m in NEURAL_OFFERED],
        format_func=lambda m: NEURAL_LABELS[m], key='cmp_neural',
    ) if NEURAL_OFFERED else []

    chosen = ([STATS_LABELS[m] for m in stats_sel] + [ML_LABELS[m] for m in ml_sel]
              + [NEURAL_LABELS[m] for m in neural_sel])
    default_bench = next((b for b in ['SeasonalNaive', 'Naive'] if b in chosen), 'None')
    bench_options = ['None'] + chosen
    benchmark = sb.selectbox(
        "Benchmark to beat", bench_options,
        index=bench_options.index(default_bench), key='cmp_bench',
        help="The leaderboard shows how much better (or worse) each model is than this one.",
    )

    sb.subheader("3. Back-test settings")
    h = int(sb.number_input("Horizon (h)", 1, 365, int(metadata.get('recommended_horizon', 12)),
                            key='cmp_h', help="Steps forecast in every window."))
    n_windows = int(sb.number_input("Number of windows", 1, 12, 3, key='cmp_windows',
                                    help="How many times the series is cut and re-tested."))
    step_size = int(sb.number_input("Step between windows", 1, 365, h, key='cmp_step',
                                    help="Distance between two cutoffs. Equal to h = windows do not overlap."))

    freq_values = list(frequency_options.values())
    default_freq = metadata.get('freq', 'MS')
    freq_label = sb.selectbox(
        "Frequency", list(frequency_options.keys()),
        index=freq_values.index(default_freq) if default_freq in freq_values else 3,
        key='cmp_freq',
    )
    freq = frequency_options[freq_label]
    season_length = int(sb.number_input("Season length", 1, 365,
                                        int(metadata.get('season_length', 12)), key='cmp_season'))

    lags = [1, 12]
    input_size, max_steps, refit = 12, 100, False
    if ml_sel:
        with sb.expander("ML parameters"):
            lags_text = st.text_input("Lags (comma-separated)", "1,12", key='cmp_lags')
        try:
            lags = [int(x) for x in lags_text.split(',') if x.strip()]
            if not lags or min(lags) < 1:
                raise ValueError
        except ValueError:
            st.sidebar.error("Lags must be positive integers, e.g. 1,12. Using 1,12.")
            lags = [1, 12]
    if neural_sel:
        with sb.expander("Neural parameters"):
            input_size = int(st.number_input("Input size (look-back)", 2, 200,
                                             min(12, max(2, len(data) // 4)), key='cmp_input'))
            max_steps = int(st.number_input("Max training steps", 10, 2000, 100, key='cmp_steps',
                                            help="Lower = faster. Use ~50 while developing."))
            refit = st.checkbox("Retrain the network in every window (slower)", False, key='cmp_refit')

    # ---------------- checks ----------------
    st.subheader("Data")
    series_fig = go.Figure(go.Scatter(x=data['ds'], y=data['y'], mode='lines'))
    series_fig.update_layout(template='plotly_white', height=250, margin=dict(t=10, b=10))
    st.plotly_chart(series_fig, use_container_width=True)

    if not chosen:
        st.info("👈 Select at least one model in the sidebar.")
        return
    if len(chosen) < 4:
        st.info(f"Track 2 asks for at least 4 models (2 StatsForecast + 1 MLForecast + "
                f"1 NeuralForecast). You selected {len(chosen)}.")

    min_train = max(10,
                    2 * season_length if any(m in stats_sel for m in ['auto_arima', 'auto_ets', 'seasonal_naive']) else 0,
                    max(lags) + 3 if ml_sel else 0,
                    input_size if neural_sel else 0)
    needed = min_train + h + (n_windows - 1) * step_size
    if len(data) < needed:
        st.error(
            f"Not enough data: the data has {len(data)} rows but this setup needs about {needed} "
            f"({min_train} to train + {h} to forecast + {(n_windows - 1) * step_size} for the extra windows). "
            f"Reduce the horizon, the number of windows or the season length."
        )
        return

    # ---------------- run ----------------
    if st.button("Run back-test", type="primary", use_container_width=True, key='cmp_run'):
        df = data[['ds', 'y']].copy()
        df.insert(0, 'unique_id', '1')
        frames: List[pd.DataFrame] = []
        errors: Dict[str, str] = {}
        library_of: Dict[str, str] = {}
        with st.status("Running the back-test...", expanded=True) as status:
            if stats_sel and cross_validate_stats:
                st.write(f"StatsForecast: {', '.join(STATS_LABELS[m] for m in stats_sel)}")
                _run_library('StatsForecast', cross_validate_stats, STATS_LABELS, stats_sel,
                             frames, errors, library_of, df=df, h=h, n_windows=n_windows,
                             step_size=step_size, freq=freq, season_length=season_length)
            if ml_sel and cross_validate_ml:
                st.write(f"MLForecast: {', '.join(ML_LABELS[m] for m in ml_sel)}")
                _run_library('MLForecast', cross_validate_ml, ML_LABELS, ml_sel,
                             frames, errors, library_of, df=df, h=h, n_windows=n_windows,
                             step_size=step_size, freq=freq, lags=lags)
            if neural_sel and cross_validate_neural:
                st.write(f"NeuralForecast: {', '.join(NEURAL_LABELS[m] for m in neural_sel)} "
                         f"(this one can take a few minutes)")
                _run_library('NeuralForecast', cross_validate_neural, NEURAL_LABELS, neural_sel,
                             frames, errors, library_of, df=df, h=h, n_windows=n_windows,
                             step_size=step_size, freq=freq, input_size=input_size,
                             model_params={'max_steps': max_steps}, refit=refit)
            if frames:
                status.update(label="Back-test finished", state='complete')
            else:
                status.update(label="Nothing could be run", state='error')

        if frames:
            st.session_state['cmp_result'] = {
                'cv': merge_cv_results(frames), 'history': df,
                'errors': errors, 'library_of': library_of,
            }
        else:
            st.session_state.pop('cmp_result', None)
            for lib, err in errors.items():
                st.error(f"{lib} failed: {err}")

    # ---------------- results ----------------
    result = st.session_state.get('cmp_result')
    if not result:
        return
    cv, history = result['cv'], result['history']
    for lib, err in result['errors'].items():
        st.warning(f"{lib} failed and is not in the results: {err}")

    bench = None if benchmark == 'None' else benchmark
    board = leaderboard(cv, benchmark=bench, library_of=result['library_of'])

    st.header("🏆 Leaderboard")
    best = board.iloc[0]
    st.success(f"Best model: **{best['model']}** (MAE {best['MAE']:.3f}, "
               f"averaged over {int(best['windows'])} windows).")
    st.dataframe(board, use_container_width=True, hide_index=True)
    with st.expander("How to read this table"):
        st.markdown(
            "- **MAE / RMSE / MAPE / sMAPE** are computed in each window and then averaged. Lower is better.\n"
            "- **MAE_std** is how much the MAE changes from window to window: a small value means a stable model.\n"
            "- **vs_benchmark_%** is the MAE improvement over the benchmark. Negative = worse than the benchmark.\n"
            "- A model that cannot beat a simple benchmark is not worth its complexity."
        )
    st.download_button("Download leaderboard CSV", board.to_csv(index=False),
                       "leaderboard.csv", "text/csv", key='cmp_dl')

    st.header("📈 Best models vs actual")
    max_k = min(3, len(board))
    k = st.slider("How many top models to plot", 1, max_k, max_k, key='cmp_k') if max_k > 1 else 1
    cutoffs = sorted(cv['cutoff'].unique())
    cutoff = st.selectbox("Back-test window (cutoff date)", cutoffs, index=len(cutoffs) - 1,
                          format_func=lambda c: str(pd.Timestamp(c).date()), key='cmp_cutoff')
    st.plotly_chart(plot_top_models(history, cv, board, k, pd.Timestamp(cutoff), '1'),
                    use_container_width=True)

    with st.expander("MAE per window"):
        wm = window_metrics(cv)
        wm['cutoff'] = pd.to_datetime(wm['cutoff']).dt.date
        st.dataframe(wm.pivot_table(index='model', columns='cutoff', values='MAE').round(4),
                     use_container_width=True)
