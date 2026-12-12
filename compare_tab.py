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

try:
    from i18n import t
except Exception:      # translations are optional: without them the app is simply in English
    def t(text):
        return text

from config_io import ConfigError, build_config, parse_config
from data_loading import DataError, check_backtest_rows
from evaluation import leaderboard, merge_cv_results, window_metrics
try:
    from model_info import selected_configs
except Exception:      # optional feature: the app works without it
    selected_configs = None
from explorer_tab import render_explorer
from forecast_tab import render_forecast
from insights import build_insights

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


def _render_insights(ins: Dict[str, Any]) -> None:
    """Draw the written summary built by insights.build_insights."""
    st.header(t("🧠 Forecast Insights"))
    st.caption(t("Written automatically from the leaderboard with simple rules. No AI service is involved, "
               "and the text says so when the evidence is weak."))
    st.subheader(ins['headline'])
    st.markdown(ins['best'])
    if ins['observations']:
        st.markdown(t("**Key observations**"))
        st.markdown("\n".join(f"- {o}" for o in ins['observations']))
    st.markdown(t("**Recommendation**"))
    (st.success if ins['status'] == 'clear' else st.info)(ins['recommendation'])
    if ins['caveats']:
        with st.expander(t("Things to keep in mind")):
            st.markdown("\n".join(f"- {c}" for c in ins['caveats']))


# Limits shared by the widgets and by the configuration checker
H_RANGE, WINDOWS_RANGE, STEP_RANGE = (1, 365), (1, 12), (1, 365)
SEASON_RANGE, INPUT_RANGE, STEPS_RANGE = (1, 365), (2, 200), (10, 2000)
# Settings whose default depends on the dataset (reset when the dataset changes)
DATA_DEPENDENT_KEYS = ['cmp_h', 'cmp_step', 'cmp_freq', 'cmp_season', 'cmp_input', 'cmp_calendar']


DIFF_NONE = "None"
DIFF_FIRST = "First difference"
DIFF_SEASONAL = "Seasonal difference"
DIFF_CHOICES = [DIFF_NONE, DIFF_FIRST, DIFF_SEASONAL]
STRATEGY_RECURSIVE = "Recursive"
STRATEGY_DIRECT = "Direct"
STRATEGY_CHOICES = [STRATEGY_RECURSIVE, STRATEGY_DIRECT]
CALENDAR_CHOICES = ['dayofweek', 'month', 'quarter', 'dayofyear', 'hour']


def _highlight_winner(row: pd.Series) -> List[str]:
    """Style for the leaderboard: the first row (the winner) is green and bold."""
    style = 'background-color: rgba(30, 158, 90, 0.28); font-weight: 700' if row.name == 0 else ''
    return [style] * len(row)


def _leaderboard_view(board: pd.DataFrame):
    """The leaderboard as shown on screen: winner highlighted and marked with a trophy."""
    shown = board.copy()
    shown['model'] = shown['model'].astype(object)
    shown.loc[0, 'model'] = '🏆 ' + str(shown.loc[0, 'model'])
    return shown.style.apply(_highlight_winner, axis=1).format(precision=3)


def _cv_neural_seeds(seeds: int, model_types: List[str], model_params: Dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """
    Back-test of the neural networks, optionally repeated with several random seeds.

    A network trained once can win or lose just because of its random starting point. With more than one
    seed the network is trained that many times and the forecasts are averaged (a small ensemble), which
    makes the result steadier.
    """
    runs = []
    for i in range(max(1, int(seeds))):
        runs.append(cross_validate_neural(model_types=model_types,
                                          model_params={**model_params, 'random_seed': 42 + i}, **kwargs))
    if len(runs) == 1:
        return runs[0]
    keys = ['unique_id', 'ds', 'cutoff']
    names = [c for c in runs[0].columns if c not in keys + ['y']]
    stacked = pd.concat([r.set_index(keys)[names] for r in runs])
    out = stacked.groupby(level=keys).mean()
    out.insert(0, 'y', runs[0].set_index(keys)['y'])
    return out.reset_index()


def _default_calendar(freq: str) -> List[str]:
    """Calendar features that help by default: the hour for hourly data, the weekday for daily data."""
    return {'H': ['hour'], 'D': ['dayofweek']}.get(freq, [])


def _default_settings(data: pd.DataFrame, frequency_options: Dict[str, str],
                      metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Starting value of every sidebar widget, keyed by its session-state key."""
    labels = list(frequency_options.keys())
    values = list(frequency_options.values())
    wanted = metadata.get('freq', 'MS')
    freq_label = labels[values.index(wanted)] if wanted in values else labels[min(3, len(labels) - 1)]
    h = int(metadata.get('recommended_horizon', 12))
    return {
        'cmp_stats': [m for m in ['auto_arima', 'auto_ets', 'seasonal_naive'] if m in STATS_OFFERED],
        'cmp_ml': [m for m in ['lightgbm'] if m in ML_OFFERED],
        'cmp_neural': [m for m in ['nhits'] if m in NEURAL_OFFERED],
        'cmp_h': h,
        'cmp_windows': 3,
        'cmp_step': h,
        'cmp_freq': freq_label,
        'cmp_season': int(metadata.get('season_length', 12)),
        'cmp_lags': '1,12',
        'cmp_roll': '',
        'cmp_diff': DIFF_NONE,
        'cmp_strategy': STRATEGY_RECURSIVE,
        'cmp_calendar': _default_calendar(wanted),
        'cmp_input': min(12, max(INPUT_RANGE[0], len(data) // 4)),
        'cmp_steps': 100,
        'cmp_refit': False,
        'cmp_seeds': 1,
    }


def _config_rules(frequency_options: Dict[str, str]) -> Dict[str, tuple]:
    """Which settings go into the JSON file and which values are allowed."""
    every_model = ([STATS_LABELS[m] for m in STATS_OFFERED] + [ML_LABELS[m] for m in ML_OFFERED]
                   + [NEURAL_LABELS[m] for m in NEURAL_OFFERED])
    return {
        'stats_models': ('cmp_stats', ('multi', STATS_OFFERED)),
        'ml_models': ('cmp_ml', ('multi', ML_OFFERED)),
        'neural_models': ('cmp_neural', ('multi', NEURAL_OFFERED)),
        'benchmark': ('cmp_bench', ('choice', ['None'] + every_model)),
        'horizon': ('cmp_h', ('int', *H_RANGE)),
        'n_windows': ('cmp_windows', ('int', *WINDOWS_RANGE)),
        'step_size': ('cmp_step', ('int', *STEP_RANGE)),
        'frequency': ('cmp_freq', ('choice', list(frequency_options.keys()))),
        'season_length': ('cmp_season', ('int', *SEASON_RANGE)),
        'lags': ('cmp_lags', ('int_list', 1, False)),
        'moving_averages': ('cmp_roll', ('int_list', 2, True)),
        'ml_difference': ('cmp_diff', ('choice', DIFF_CHOICES)),
        'ml_strategy': ('cmp_strategy', ('choice', STRATEGY_CHOICES)),
        'ml_calendar': ('cmp_calendar', ('multi', CALENDAR_CHOICES)),
        'neural_input_size': ('cmp_input', ('int', *INPUT_RANGE)),
        'neural_max_steps': ('cmp_steps', ('int', *STEPS_RANGE)),
        'neural_refit': ('cmp_refit', ('bool',)),
        'neural_seeds': ('cmp_seeds', ('int', 1, 3)),
    }


def _init_state(defaults: Dict[str, Any], data: pd.DataFrame, metadata: Dict[str, Any]) -> None:
    """
    Fill the widget state with defaults before any widget is drawn.

    Widgets are created without a `value=` argument and read their value from
    session state, which is what lets a loaded configuration set them.
    """
    signature = (metadata.get('freq'), metadata.get('season_length'),
                 metadata.get('recommended_horizon'), len(data))
    if st.session_state.get('cmp_signature') != signature:
        for key in DATA_DEPENDENT_KEYS:       # new dataset: reset what depends on it
            st.session_state[key] = defaults[key]
        st.session_state.pop('cmp_result', None)   # and forget results computed on the old data
        st.session_state.pop('fc_result', None)
        st.session_state['cmp_signature'] = signature
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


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
    st.header(t("🏁 Compare models (rolling back-test)"))
    st.markdown(
        t("Several models are trained in **one run** and tested on **several "
        "time windows** (`cross_validation`). The metrics are averaged over "
        "the windows and the models are ranked in a leaderboard.")
    )

    for lib, err in IMPORT_ERRORS.items():
        st.warning(t('{0} is not available and will be skipped: {1}').format(lib, err))

    # ---------------- state: defaults, then a pending loaded configuration ----------------
    defaults = _default_settings(data, frequency_options, metadata)
    rules = _config_rules(frequency_options)
    _init_state(defaults, data, metadata)
    pending = st.session_state.pop('cmp_pending_config', None)
    if pending:
        st.session_state.update(pending)

    # ---------------- sidebar ----------------
    sb = st.sidebar
    sb.subheader(t("2. Models to compare"))
    stats_sel = sb.multiselect(
        t("StatsForecast (statistical)"), STATS_OFFERED,
        format_func=lambda m: STATS_LABELS[m], key='cmp_stats',
    ) if STATS_OFFERED else []
    ml_sel = sb.multiselect(
        t("MLForecast (machine learning)"), ML_OFFERED,
        format_func=lambda m: ML_LABELS[m], key='cmp_ml',
    ) if ML_OFFERED else []
    neural_sel = sb.multiselect(
        t("NeuralForecast (neural networks)"), NEURAL_OFFERED,
        format_func=lambda m: NEURAL_LABELS[m], key='cmp_neural',
    ) if NEURAL_OFFERED else []

    chosen = ([STATS_LABELS[m] for m in stats_sel] + [ML_LABELS[m] for m in ml_sel]
              + [NEURAL_LABELS[m] for m in neural_sel])
    bench_options = ['None'] + chosen
    if st.session_state.get('cmp_bench') not in bench_options:   # e.g. its model was deselected
        st.session_state['cmp_bench'] = next((b for b in ['SeasonalNaive', 'Naive'] if b in chosen), 'None')
    benchmark = sb.selectbox(
        t("Benchmark to beat"), bench_options, key='cmp_bench',
        help=t("The leaderboard shows how much better (or worse) each model is than this one."),
    )

    sb.subheader(t("3. Back-test settings"))
    h = int(sb.number_input(t("Horizon (h)"), *H_RANGE, key='cmp_h',
                            help=t("Steps forecast in every window.")))
    n_windows = int(sb.number_input(t("Number of windows"), *WINDOWS_RANGE, key='cmp_windows',
                                    help=t("How many times the series is cut and re-tested.")))
    step_size = int(sb.number_input(t("Step between windows"), *STEP_RANGE, key='cmp_step',
                                    help=t("Distance between two cutoffs. Equal to h = windows do not overlap.")))
    freq = frequency_options[sb.selectbox(t("Frequency"), list(frequency_options.keys()), key='cmp_freq')]
    season_length = int(sb.number_input(t("Season length"), *SEASON_RANGE, key='cmp_season'))

    lags, rolling_windows, target_diffs = [1, 12], [], []
    ml_direct = False
    date_features: List[str] = []
    input_size = int(st.session_state.get('cmp_input', defaults['cmp_input']))
    max_steps = int(st.session_state.get('cmp_steps', defaults['cmp_steps']))
    refit = bool(st.session_state.get('cmp_refit', False))
    seeds = int(st.session_state.get('cmp_seeds', 1))
    if ml_sel:
        with sb.expander(t("ML parameters")):
            lags_text = st.text_input(
                t("Lags (comma-separated)"), key='cmp_lags',
                help=t("A lag is a past value of the series used as an input of the model. Lag 1 is the previous "
                     "period and lag 12 is 12 periods ago (the same month last year, for monthly data). "
                     "'1,12' means exactly those two lags, not every lag from 1 to 12: to use all of them write "
                     "1,2,3,...,12. Each lag removes one row from the start of the training data."))
            roll_text = st.text_input(
                t("Moving averages (window sizes, optional)"), key='cmp_roll',
                help=t("E.g. 3,12 adds the average of the previous 3 and the previous 12 values "
                     "as extra features. Leave empty for none."))
            diff_choice = st.selectbox(
                t("Remove trend before training"), DIFF_CHOICES, key='cmp_diff',
                help=t("Tree models (LightGBM, Random Forest, XGBoost) cannot predict values outside the range "
                     "they saw while training, so with a trending series their forecast flattens out. Training "
                     "on differences fixes this, and the forecasts are converted back automatically. "
                     "'First difference' removes a trend; 'Seasonal difference' removes the trend and the "
                     "seasonal pattern (it uses the season length)."))
            strategy_choice = st.selectbox(
                t("Forecast strategy"), STRATEGY_CHOICES, key='cmp_strategy',
                help=t("Recursive: one model predicts one step ahead and its own predictions are fed back as lags "
                     "to reach the whole horizon (errors can accumulate). Direct: one separate model is trained "
                     "for each step of the horizon (no accumulation, but it trains h models per window, so it is "
                     "slower). StatsForecast and NeuralForecast do not have this choice: StatsForecast models are "
                     "recursive by nature and the neural networks predict the whole horizon at once."))
            date_features = st.multiselect(
                t("Calendar features"), CALENDAR_CHOICES, key='cmp_calendar',
                help=t("Features built from the date itself, such as the day of the week or the month. With daily "
                     "or weekly data the lags alone do not tell a tree model which weekday it is predicting, so "
                     "'dayofweek' usually helps. For monthly data the lags already carry the seasonal pattern, so "
                     "none is chosen by default."))
        ml_direct = (strategy_choice == STRATEGY_DIRECT)
        if diff_choice == DIFF_FIRST:
            target_diffs = [1]
        elif diff_choice == DIFF_SEASONAL:
            target_diffs = [season_length] if season_length >= 2 else []
            if season_length < 2:
                st.sidebar.error(t("The seasonal difference needs a season length of 2 or more. Ignoring it."))
        try:
            lags = [int(x) for x in lags_text.split(',') if x.strip()]
            if not lags or min(lags) < 1:
                raise ValueError
        except ValueError:
            st.sidebar.error(t("Lags must be positive integers, e.g. 1,12. Using 1,12."))
            lags = [1, 12]
        try:
            rolling_windows = [int(x) for x in roll_text.split(',') if x.strip()]
            if any(w < 2 for w in rolling_windows):
                raise ValueError
        except ValueError:
            st.sidebar.error(t("Moving-average windows must be integers of 2 or more, e.g. 3,12. Ignoring them."))
            rolling_windows = []
    if neural_sel:
        with sb.expander(t("Neural parameters")):
            input_size = int(st.number_input(t("Input size (look-back)"), *INPUT_RANGE, key='cmp_input'))
            max_steps = int(st.number_input(t("Max training steps"), *STEPS_RANGE, key='cmp_steps',
                                            help=t("Lower = faster. Use ~50 while developing.")))
            refit = st.checkbox(t("Retrain the network in every window (slower)"), key='cmp_refit',
                                help=t("By default each network is trained once, before the first cutoff, so it is "
                                     "compared with models that are refitted in every window. Tick this for a "
                                     "fairer comparison."))
            seeds = int(st.number_input(t("Seeds (number of runs)"), 1, 3, key='cmp_seeds',
                                        help=t("A network can win or lose just because of its random starting point. "
                                             "With 2 or 3 seeds it is trained that many times and the forecasts are "
                                             "averaged. It takes that many times longer.")))

    # ---------------- save / load configuration ----------------
    sb.subheader(t("4. Configuration"))
    with sb.expander(t("💾 Save / load configuration")):
        settings = {field: st.session_state.get(key, defaults.get(key, 'None'))
                    for field, (key, _rule) in rules.items()}
        st.download_button(t("Save configuration (JSON)"), build_config(settings),
                           file_name="forecast_config.json", mime="application/json",
                           key='cmp_cfg_save', use_container_width=True,
                           help=t("Saves the models and back-test settings above (not the data)."))
        upload_n = st.session_state.get('cmp_cfg_n', 0)
        config_file = st.file_uploader(t("Load a saved configuration"), type=['json'],
                                       key=f'cmp_cfg_file_{upload_n}')
        message = st.session_state.pop('cmp_cfg_message', None)
        if message:
            getattr(st, message[0])(message[1])
        if config_file is not None:
            try:
                updates, notes = parse_config(config_file.getvalue().decode('utf-8-sig'), rules)
            except (ConfigError, UnicodeDecodeError) as e:
                st.error(str(e) if isinstance(e, ConfigError)
                         else "This file could not be read. Load a JSON file saved with 'Save configuration'.")
            else:
                text = "Configuration loaded."
                if notes:
                    text += " Some settings were skipped:\n" + "\n".join(f"- {n}" for n in notes)
                st.session_state['cmp_pending_config'] = updates
                st.session_state['cmp_cfg_message'] = ('warning' if notes else 'success', text)
                st.session_state['cmp_cfg_n'] = upload_n + 1   # empties the uploader
                st.rerun()

    # ---------------- tabs ----------------
    tab_explore, tab_backtest, tab_forecast = st.tabs(
        [t("🔎 Data Explorer"), t("🏁 Back-test & results"), t("🔮 Forecast")])
    with tab_explore:
        render_explorer(data, season_length)

    with tab_forecast:
        saved = st.session_state.get('cmp_result')
        best = None
        if saved:
            try:
                best = str(leaderboard(saved['cv']).iloc[0]['model'])
            except Exception:      # the winner is only a default for the interval selector
                best = None
        render_forecast(data[['ds', 'y']], freq, season_length, stats_sel, ml_sel, neural_sel, lags,
                        rolling_windows, target_diffs, input_size, max_steps, h, best_model=best,
                        ml_direct=ml_direct, date_features=date_features)

    with tab_backtest:
        # ---------------- checks ----------------
        st.subheader(t("Data"))
        series_fig = go.Figure(go.Scatter(x=data['ds'], y=data['y'], mode='lines'))
        series_fig.update_layout(template='plotly_white', height=250, margin=dict(t=10, b=10))
        st.plotly_chart(series_fig, use_container_width=True)

        if not chosen:
            st.info(t("👈 Select at least one model in the sidebar."))
            return
        if len(chosen) < 4:
            st.info(t('Track 2 asks for at least 4 models (2 StatsForecast + 1 MLForecast + 1 NeuralForecast). You selected {0}.').format(len(chosen)))

        min_train = max(10,
                        2 * season_length if any(m in stats_sel for m in ['auto_arima', 'auto_ets', 'seasonal_naive']) else 0,
                        max(lags + rolling_windows) + sum(target_diffs) + 3 if ml_sel else 0,
                        input_size if neural_sel else 0)
        try:
            check_backtest_rows(len(data), h, n_windows, step_size, min_train)
        except DataError as e:
            st.error(str(e))
            return

        # ---------------- run ----------------
        if st.button(t("Run back-test"), type="primary", use_container_width=True, key='cmp_run'):
            df = data[['ds', 'y']].copy()
            df.insert(0, 'unique_id', '1')
            frames: List[pd.DataFrame] = []
            errors: Dict[str, str] = {}
            library_of: Dict[str, str] = {}
            with st.status(t("Running the back-test..."), expanded=True) as status:
                if stats_sel and cross_validate_stats:
                    st.write(t('StatsForecast: {0}').format(', '.join(STATS_LABELS[m] for m in stats_sel)))
                    _run_library('StatsForecast', cross_validate_stats, STATS_LABELS, stats_sel,
                                 frames, errors, library_of, df=df, h=h, n_windows=n_windows,
                                 step_size=step_size, freq=freq, season_length=season_length)
                if ml_sel and cross_validate_ml:
                    st.write(t('MLForecast: {0}').format(', '.join(ML_LABELS[m] for m in ml_sel)))
                    _run_library('MLForecast', cross_validate_ml, ML_LABELS, ml_sel,
                                 frames, errors, library_of, df=df, h=h, n_windows=n_windows,
                                 step_size=step_size, freq=freq, lags=lags,
                                 rolling_windows=rolling_windows, target_diffs=target_diffs,
                                 direct=ml_direct, date_features=date_features)
                if neural_sel and cross_validate_neural:
                    st.write(t('NeuralForecast: {0} (this one can take a few minutes)').format(', '.join(NEURAL_LABELS[m] for m in neural_sel)))
                    _run_library('NeuralForecast', _cv_neural_seeds, NEURAL_LABELS, neural_sel,
                                 frames, errors, library_of, seeds=seeds, df=df, h=h, n_windows=n_windows,
                                 step_size=step_size, freq=freq, input_size=input_size,
                                 model_params={'max_steps': max_steps}, refit=refit)
                if frames:
                    status.update(label="Back-test finished", state='complete')
                else:
                    status.update(label="Nothing could be run", state='error')

            if frames:
                cv_all = merge_cv_results(frames)
                configs = None
                if selected_configs and any(m in stats_sel for m in ('auto_arima', 'auto_ets')):
                    try:
                        configs = selected_configs(df, cv_all['cutoff'].unique(), stats_sel,
                                                   freq, season_length)
                    except Exception:
                        configs = None     # display only: never block the results
                st.session_state['cmp_result'] = {
                    'cv': cv_all, 'history': df,
                    'errors': errors, 'library_of': library_of,
                    'refit': refit if neural_sel else None,
                    'seeds': seeds if neural_sel else None,
                    'configs': configs,
                }
            else:
                st.session_state.pop('cmp_result', None)
                for lib, err in errors.items():
                    st.error(t('{0} failed: {1}').format(lib, err))

        # ---------------- results ----------------
        result = st.session_state.get('cmp_result')
        if not result:
            return
        cv, history = result['cv'], result['history']
        for lib, err in result['errors'].items():
            st.warning(t('{0} failed and is not in the results: {1}').format(lib, err))

        bench = None if benchmark == 'None' else benchmark
        board = leaderboard(cv, benchmark=bench, library_of=result['library_of'])

        if 'library' in board.columns:      # how each model was trained in the back-test
            def _training(row: pd.Series) -> str:
                if row['library'] != 'NeuralForecast' or result.get('refit'):
                    return 'refit each window'
                n_seeds = int(result.get('seeds') or 1)
                return 'trained once' + (f', {n_seeds} seeds averaged' if n_seeds > 1 else '')
            board.insert(board.columns.get_loc('library') + 1, 'training', board.apply(_training, axis=1))
        trained_once = 'training' in board.columns and board['training'].str.startswith('trained once').any()

        st.header(t("🏆 Leaderboard"))
        best = board.iloc[0]
        st.success(t('Best model: **{0}** (MAE {1:.3f}, averaged over {2} windows).').format(best['model'], best['MAE'], int(best['windows'])))
        st.dataframe(_leaderboard_view(board), use_container_width=True, hide_index=True)
        if trained_once:
            st.warning(t("The neural network was trained once and not retrained in every window, while the other "
                       "models are refitted in every window, so the comparison is not fully fair. Tick 'Retrain the "
                       "network in every window' in the sidebar for an equal comparison, and use 2 or 3 seeds to "
                       "check that its result does not depend on luck."))
        with st.expander(t("How to read this table")):
            st.markdown(
                t("- **MAE / RMSE / MAPE / sMAPE** are computed in each window and then averaged. Lower is better.\n"
                "- **windows_won** is in how many windows the model had the lowest MAE. A model can have the "
                "best average and still win few windows, which means it is not consistent.\n"
                "- **MAE_std** is how much the MAE changes from window to window: a small value means a stable model.\n"
                "- **vs_benchmark_%** is the MAE improvement over the benchmark. Negative = worse than the benchmark.\n"
                "- A model that cannot beat a simple benchmark is not worth its complexity.")
            )
        st.download_button(t("Download leaderboard CSV"), board.to_csv(index=False),
                           "leaderboard.csv", "text/csv", key='cmp_dl')

        configs = result.get('configs')
        if configs is not None and len(configs):
            with st.expander(t("🔧 Settings chosen by AutoARIMA and AutoETS"), expanded=True):
                st.caption(t("These two models pick their own settings by trying candidates and keeping the one "
                           "with the lowest AICc. They are refitted in every window, so the choice can change."))
                st.dataframe(configs, use_container_width=True, hide_index=True)
                st.markdown(
                    t("- **ARIMA(p,d,q)(P,D,Q)[m]**: p = past values used, d = differences taken to remove the trend, "
                    "q = past errors used. The second group is the same for the seasonal part, and m is the season length.\n"
                    "- **ETS(Error, Trend, Seasonal)**: **A** additive, **M** multiplicative, **N** none, "
                    "**Ad** additive damped trend (the trend flattens out). For example, ETS(M,A,M) has a multiplicative "
                    "error, an additive trend and multiplicative seasonality.\n"
                    "- **AICc** measures fit with a penalty for complexity. Lower is better, but it is only comparable "
                    "between models of the same family and the same data.")
                )

        _render_insights(build_insights(cv, board, benchmark=bench, library_of=result['library_of'],
                                        neural_refit=result.get('refit')))

        st.header(t("📈 Best models vs actual"))
        max_k = min(3, len(board))
        k = st.slider(t("How many top models to plot"), 1, max_k, max_k, key='cmp_k') if max_k > 1 else 1
        cutoffs = sorted(cv['cutoff'].unique())
        cutoff = st.selectbox(t("Back-test window (cutoff date)"), cutoffs, index=len(cutoffs) - 1,
                              format_func=lambda c: str(pd.Timestamp(c).date()), key='cmp_cutoff')
        st.plotly_chart(plot_top_models(history, cv, board, k, pd.Timestamp(cutoff), '1'),
                        use_container_width=True)

        with st.expander(t("MAE per window")):
            wm = window_metrics(cv)
            wm['cutoff'] = pd.to_datetime(wm['cutoff']).dt.date
            st.dataframe(wm.pivot_table(index='model', columns='cutoff', values='MAE').round(4),
                         use_container_width=True)
