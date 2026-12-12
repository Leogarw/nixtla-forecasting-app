"""
Time Series Forecasting App with Streamlit
Supports StatsForecast, MLForecast, and NeuralForecast modules
"""

import streamlit as st

try:
    from i18n import t, language_selector
except Exception:      # translations are optional: without them the app is simply in English
    def t(text):
        return text

    def language_selector():
        return None
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

# Add the full_pipeline directory to path to import forecasting modules
pipeline_path = Path(__file__).parent / 'full_pipeline'
sys.path.insert(0, str(pipeline_path))

# Import forecasting modules
try:
    from df_statsforecast import StatsforecastForecaster, train_test_split_ts
    STATSFORECAST_AVAILABLE = True
except ImportError as e:
    STATSFORECAST_AVAILABLE = False
    st.error(t('StatsForecast module not available: {0}').format(e))

try:
    from df_mlforecast import MLForecastForecaster
    MLFORECAST_AVAILABLE = True
except ImportError as e:
    MLFORECAST_AVAILABLE = False
    st.error(t('MLForecast module not available: {0}').format(e))

try:
    from df_neuralforecast import NeuralForecastForecaster
    NEURALFORECAST_AVAILABLE = True
except ImportError as e:
    NEURALFORECAST_AVAILABLE = False
    st.error(t('NeuralForecast module not available: {0}').format(e))

# Data loading and validation (friendly errors instead of crashes)
from data_loading import (
    DataError, check_split, prepare_series, read_csv_safely, suggest_columns, infer_metadata
)

# Import the "compare models" mode (Track 2)
try:
    from compare_tab import render_compare_tab
    COMPARE_AVAILABLE = True
except ImportError as e:
    COMPARE_AVAILABLE = False
    st.warning(t('Compare mode not available: {0}').format(e))

# Data Explorer (also shown in Single model mode)
try:
    from explorer_tab import render_explorer
except ImportError:
    render_explorer = None

# Future forecast with prediction intervals (also available in Single model mode)
try:
    from forecast_tab import render_forecast as render_future
except ImportError:
    render_future = None

# Decorative sidebar illustration (optional: the app works without it)
try:
    from branding import render_sidebar_art
except ImportError:
    def render_sidebar_art():
        return None

# Import sample data
try:
    from sample_data import DATASETS, get_sample_data
    SAMPLE_DATA_AVAILABLE = True
except ImportError:
    SAMPLE_DATA_AVAILABLE = False
    st.warning(t("Sample data module not available. Only file upload will work."))


# Page configuration
st.set_page_config(
    page_title="Time Series Forecasting App",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Model configurations
STATSFORECAST_MODELS = [
    'arima', 'auto_arima', 'auto_ets', 'naive',
    'seasonal_naive', 'rw_drift'
]

MLFORECAST_MODELS = [
    'xgboost', 'lightgbm', 'random_forest', 'catboost', 'linear'
]

NEURALFORECAST_MODELS = [
    'mlp', 'rnn', 'lstm', 'gru'
]

RECURRENT_MODELS = ['rnn', 'lstm', 'gru']

# Frequency options
FREQUENCY_OPTIONS = {
    'Hourly': 'H',
    'Daily': 'D',
    'Weekly': 'W',
    'Monthly (Start)': 'MS',
    'Monthly (End)': 'M',
    'Quarterly (Start)': 'QS',
    'Quarterly (End)': 'Q',
    'Yearly (Start)': 'YS',
    'Yearly (End)': 'Y'
}


# Name shown in the sidebar signature (change it here)
AUTHOR_NAME = "Leo"


def render_signature():
    """Small flag of Santa Cruz, Bolivia (green, white, green) with the author's name."""
    stripe_gradient = ("linear-gradient(to bottom, #00843D 0%, #00843D 33.33%, #FFFFFF 33.33%, "
                       "#FFFFFF 66.66%, #00843D 66.66%, #00843D 100%)")
    st.sidebar.markdown(
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:0.75rem;">'
        '<div role="img" aria-label="Flag of Santa Cruz, Bolivia" title="Santa Cruz, Bolivia" '
        'style="width:42px;height:28px;flex-shrink:0;border-radius:3px;'
        'border:1px solid rgba(128,128,128,0.6);'
        f'background:{stripe_gradient};"></div>'
        '<div style="font-size:0.8rem;line-height:1.3;opacity:0.85;">'
        f'Made by {AUTHOR_NAME}<br>Santa Cruz, Bolivia</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def initialize_session_state():
    """Initialize session state variables"""
    if 'forecast_results' not in st.session_state:
        st.session_state.forecast_results = None
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'current_data' not in st.session_state:
        st.session_state.current_data = None


def load_uploaded_file(uploaded_file) -> Optional[pd.DataFrame]:
    """Read the uploaded CSV; show a clear message and return None if it cannot be used."""
    try:
        return read_csv_safely(uploaded_file)
    except DataError as e:
        st.sidebar.error(str(e))
        return None


def validate_and_prepare_data(df: pd.DataFrame, date_col: str, value_col: str) -> Optional[pd.DataFrame]:
    """Clean the chosen columns into Nixtla format (ds, y); show a clear message if that is not possible."""
    try:
        prepared_df, notes = prepare_series(df, date_col, value_col)
    except DataError as e:
        st.sidebar.error(str(e))
        return None
    for level, message in notes:
        (st.sidebar.warning if level == 'warning' else st.sidebar.info)(message)
    return prepared_df


def clear_loaded_data():
    """Forget the current data so the app never shows an old dataset after a failed upload."""
    st.session_state.current_data = None
    st.session_state.data_loaded = False
    st.session_state.forecast_results = None


def plot_time_series(df: pd.DataFrame, title: str = "Time Series Data"):
    """Plot time series using Plotly"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df['ds'],
        y=df['y'],
        mode='lines',
        name='Actual',
        line=dict(color='#1f77b4', width=2)
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=400
    )

    return fig


def plot_forecast_results(results: Dict[str, Any], title: str = "Forecast Results"):
    """Plot forecast vs actual values"""
    forecasts_df = results['forecasts'].copy()

    fig = go.Figure()

    # Only plot if we have actual values (not NaN)
    if 'y_true' in forecasts_df.columns and not forecasts_df['y_true'].isna().all():
        # Plot actual values
        fig.add_trace(go.Scatter(
            x=forecasts_df['ds'],
            y=forecasts_df['y_true'],
            mode='lines+markers',
            name='Actual',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=6)
        ))

    # Plot predictions
    fig.add_trace(go.Scatter(
        x=forecasts_df['ds'],
        y=forecasts_df['y_pred'],
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        marker=dict(size=6, symbol='diamond')
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=500,
        showlegend=True
    )

    return fig


def display_metrics(metrics: Dict[str, float]):
    """Display metrics in columns"""
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label=t("MAE (Mean Absolute Error)"),
            value=f"{metrics['mae']:.4f}",
            help=t("Average absolute difference between predicted and actual values")
        )

    with col2:
        st.metric(
            label=t("RMSE (Root Mean Squared Error)"),
            value=f"{metrics['rmse']:.4f}",
            help=t("Square root of average squared differences (penalizes larger errors)")
        )

    with col3:
        st.metric(
            label=t("MAPE (Mean Absolute % Error)"),
            value=f"{metrics['mape']:.2f}%",
            help=t("Average percentage error (scale-independent metric)")
        )


def fix_forecast_actuals(results: Dict[str, Any], test_df: pd.DataFrame, horizon: int) -> Dict[str, Any]:
    """
    Fix actual values in forecast results by properly aligning with test data.
    This completely rebuilds the forecasts DataFrame to ensure correct alignment.
    """
    if results is None or test_df is None:
        return results

    forecasts_df = results['forecasts'].copy()

    # Get the first 'horizon' rows from test data
    test_subset = test_df.head(horizon).reset_index(drop=True)

    # Determine how many values we can match
    n_match = min(len(forecasts_df), len(test_subset))

    # Create a new dataframe with correct alignment
    new_forecasts = pd.DataFrame({
        'ds': test_subset['ds'].iloc[:n_match].values,
        'y_true': test_subset['y'].iloc[:n_match].values,
        'y_pred': forecasts_df['y_pred'].iloc[:n_match].values
    })

    # Add unique_id if it exists
    if 'unique_id' in forecasts_df.columns:
        new_forecasts['unique_id'] = forecasts_df['unique_id'].iloc[:n_match].values

    # Recalculate metrics with correct alignment
    actuals = new_forecasts['y_true'].values
    predictions = new_forecasts['y_pred'].values

    errors = actuals - predictions
    metrics = {
        'mae': float(np.mean(np.abs(errors))),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'mape': float(np.mean(np.abs(errors / actuals)) * 100) if np.all(actuals != 0) else np.nan
    }

    return {
        'forecasts': new_forecasts,
        'metrics': metrics
    }


def run_forecast(
    module_type: str,
    model_type: str,
    strategy: str,
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    params: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Run forecasting based on selected module and strategy"""

    try:
        # Create forecaster based on module type
        if module_type == "StatsForecast":
            if not STATSFORECAST_AVAILABLE:
                st.error(t("StatsForecast module is not available"))
                return None

            forecaster = StatsforecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                season_length=params['season_length'],
                **params.get('model_params', {})
            )

        elif module_type == "MLForecast":
            if not MLFORECAST_AVAILABLE:
                st.error(t("MLForecast module is not available"))
                return None

            forecaster = MLForecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                lags=params.get('lags'),
                **params.get('model_params', {})
            )

        elif module_type == "NeuralForecast":
            if not NEURALFORECAST_AVAILABLE:
                st.error(t("NeuralForecast module is not available"))
                return None

            forecaster = NeuralForecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                input_size=params.get('input_size', 12),
                horizon=params['horizon'],
                **params.get('model_params', {})
            )

        else:
            st.error(t('Unknown module type: {0}').format(module_type))
            return None

        # Run forecast based on strategy
        # Note: Data is already in standard format with columns 'ds' and 'y'
        if strategy == "One-step forecast":
            if test_df is None:
                st.error(t("Test data is required for one-step forecasting"))
                return None
            results = forecaster.one_step_forecast(
                train_df,
                test_df,
                target_col='y',
                date_col='ds',
                unique_id='1'
            )

        elif strategy == "Multi-step recursive":
            if module_type == "NeuralForecast" and model_type in RECURRENT_MODELS:
                results = forecaster.multi_step_forecast(
                    train_df,
                    params['horizon'],
                    target_col='y',
                    date_col='ds',
                    unique_id='1',
                    test_df=test_df,
                    use_recurrent=True
                )
            else:
                results = forecaster.multi_step_forecast(
                    train_df,
                    params['horizon'],
                    target_col='y',
                    date_col='ds',
                    unique_id='1',
                    test_df=test_df
                )

        elif strategy == "Multi-output direct":
            # Check if multi-output is supported
            if module_type == "StatsForecast":
                st.error(t("❌ Multi-output forecasting is not supported for StatsForecast models. "
                        "Statistical models (ARIMA/ETS) can only do recursive forecasting. "
                        "Please select 'Multi-step recursive' or use ML/Neural models."))
                return None

            results = forecaster.multi_output_forecast(
                train_df,
                params['horizon'],
                target_col='y',
                date_col='ds',
                unique_id='1',
                test_df=test_df
            )

        else:
            st.error(t('Unknown strategy: {0}').format(strategy))
            return None

        # Fix actual values alignment for multi-step and multi-output strategies
        if strategy in ["Multi-step recursive", "Multi-output direct"] and test_df is not None:
            results = fix_forecast_actuals(results, test_df, params['horizon'])

        return results

    except NotImplementedError as e:
        st.error(t('❌ {0}').format(str(e)))
        return None
    except Exception as e:
        st.error(t('Error during forecasting: {0}').format(e))
        st.exception(e)
        return None


def main():
    """Main Streamlit app"""
    initialize_session_state()

    # Header
    st.title(t("📈 Time Series Forecasting App"))
    st.markdown(t("*Numbers are silent. Analysis gives them a voice.*"))
    st.divider()
    st.markdown(t("""
    This app supports three forecasting paradigms using Nixtla's ecosystem:
    - **StatsForecast**: Statistical models (ARIMA, ETS, etc.)
    - **MLForecast**: Machine learning models (XGBoost, LightGBM, etc.)
    - **NeuralForecast**: Deep learning models (LSTM, NBEATS, etc.)
    """))

    # Sidebar
    render_signature()
    language_selector()
    st.sidebar.header(t("⚙️ Configuration"))

    # Data Source Selection
    st.sidebar.subheader(t("1. Data Source"))
    data_source = st.sidebar.radio(
        t("Choose data source:"),
        ["Upload CSV", "Sample Dataset"],
        key='src_choice',
        help=t("Upload your own CSV file or use a pre-loaded example dataset")
    )

    data = None
    metadata = {}

    if data_source == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader(
            t("Upload CSV file"),
            type=['csv'], key='csv_upload',
            help=t("CSV file with datetime and numeric columns")
        )

        if uploaded_file is None:
            clear_loaded_data()
            st.sidebar.info(t("Upload a CSV with one date column and one numeric column."))
        else:
            data = load_uploaded_file(uploaded_file)

            if data is None:
                clear_loaded_data()
            else:
                st.sidebar.success(t('✅ Loaded {0} rows').format(len(data)))

                # Column selection (the app suggests the most likely columns)
                columns = data.columns.tolist()
                suggested_date, suggested_value = suggest_columns(data)
                date_col = st.sidebar.selectbox(
                    t("Select date column:"),
                    options=columns,
                    index=columns.index(suggested_date)
                )
                value_col = st.sidebar.selectbox(
                    t("Select value column:"),
                    options=columns,
                    index=columns.index(suggested_value)
                )

                # Prepare data
                data = validate_and_prepare_data(data, date_col, value_col)

                if data is None:
                    clear_loaded_data()
                else:
                    st.session_state.current_data = data
                    st.session_state.data_loaded = True
                    metadata = infer_metadata(data)      # frequency, season and horizon from the dates

    else:  # Sample Dataset
        if SAMPLE_DATA_AVAILABLE:
            dataset_name = st.sidebar.selectbox(
                t("Select dataset:"),
                options=list(DATASETS.keys()),
                help=t("Pre-loaded example datasets")
            )

            if dataset_name:
                data, metadata = get_sample_data(dataset_name)
                st.sidebar.success(t('✅ Loaded {0} rows').format(len(data)))
                st.sidebar.info(t('📝 {0}').format(metadata['description']))
                st.session_state.current_data = data
                st.session_state.data_loaded = True
        else:
            st.sidebar.error(t("Sample data module not available"))

    # Only show configuration if data is loaded
    if st.session_state.data_loaded and st.session_state.current_data is not None:
        data = st.session_state.current_data

        # Mode: one model (template) or several models with a rolling back-test
        mode_options = ["Single model"]
        if COMPARE_AVAILABLE:
            mode_options.append("Compare models (back-test)")
        app_mode = st.sidebar.radio(
            t("Mode:"),
            mode_options, key='app_mode_choice',
            help=t("Single model = one model, one train/test split. "
                 "Compare models = several models, rolling back-test and leaderboard.")
        )
        if app_mode == "Compare models (back-test)":
            render_compare_tab(data, FREQUENCY_OPTIONS, metadata)
            return

        # Module Selection
        st.sidebar.subheader(t("2. Forecasting Module"))
        available_modules = []
        if STATSFORECAST_AVAILABLE:
            available_modules.append("StatsForecast")
        if MLFORECAST_AVAILABLE:
            available_modules.append("MLForecast")
        if NEURALFORECAST_AVAILABLE:
            available_modules.append("NeuralForecast")

        if not available_modules:
            st.error(t("No forecasting modules available. Please install required packages."))
            return

        module_type = st.sidebar.radio(
            t("Select module:"),
            options=available_modules,
            help=t("StatsForecast=Statistical, MLForecast=ML, NeuralForecast=DL")
        )

        # Model Selection
        st.sidebar.subheader(t("3. Model Selection"))
        if module_type == "StatsForecast":
            model_type = st.sidebar.selectbox(t("Select model:"), STATSFORECAST_MODELS)
        elif module_type == "MLForecast":
            model_type = st.sidebar.selectbox(t("Select model:"), MLFORECAST_MODELS)
        else:  # NeuralForecast
            model_type = st.sidebar.selectbox(t("Select model:"), NEURALFORECAST_MODELS)

        # Strategy Selection
        st.sidebar.subheader(t("4. Forecasting Strategy"))
        strategy = st.sidebar.radio(
            t("Select strategy:"),
            [
                "One-step forecast",
                "Multi-step recursive",
                "Multi-output direct"
            ],
            help=t("One-step=iterative (slowest, most accurate), Recursive=default, Direct=all at once")
        )

        # Show warning for StatsForecast + Multi-output
        if module_type == "StatsForecast" and strategy == "Multi-output direct":
            st.sidebar.warning(t("⚠️ Multi-output is NOT supported for StatsForecast models"))

        # Parameters
        st.sidebar.subheader(t("5. Parameters"))

        # Train/Test Split
        test_size = st.sidebar.slider(
            t("Test set size (%)"),
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            help=t("Percentage of data to use for testing")
        )

        test_size_n = max(1, int(len(data) * test_size / 100))  # at least one test row
        train_df, test_df = train_test_split_ts(data, test_size=test_size_n)

        try:
            check_split(len(train_df), len(test_df))
        except DataError as e:
            st.sidebar.error(str(e))
            st.error(str(e))
            return

        st.sidebar.info(t('Train: {0} | Test: {1}').format(len(train_df), len(test_df)))

        # Frequency
        if metadata and 'freq' in metadata:
            default_freq = metadata['freq']
        else:
            default_freq = 'MS'

        # Find the index of default frequency
        freq_values = list(FREQUENCY_OPTIONS.values())
        try:
            freq_index = freq_values.index(default_freq)
        except ValueError:
            freq_index = 3  # Default to Monthly Start

        freq_label = st.sidebar.selectbox(
            t("Frequency:"),
            options=list(FREQUENCY_OPTIONS.keys()),
            index=freq_index,
            help=t("Time series frequency")
        )
        freq = FREQUENCY_OPTIONS[freq_label]

        # Season length
        if metadata and 'season_length' in metadata:
            default_season = metadata['season_length']
        else:
            default_season = 12

        season_length = st.sidebar.number_input(
            t("Season length:"),
            min_value=1,
            max_value=365,
            value=default_season,
            help=t("Number of periods in a season (e.g., 12 for monthly data with yearly seasonality)")
        )

        # Forecast horizon
        if metadata and 'recommended_horizon' in metadata:
            default_horizon = metadata['recommended_horizon']
        else:
            default_horizon = min(12, len(test_df))
        default_horizon = max(1, min(int(default_horizon), len(test_df)))  # never above the test size

        horizon = st.sidebar.number_input(
            t("Forecast horizon (h):"),
            min_value=1,
            max_value=len(test_df),
            value=default_horizon,
            help=t("Number of periods to forecast ahead")
        )

        # Module-specific parameters
        model_params = {}

        if module_type == "StatsForecast" and model_type == "arima":
            with st.sidebar.expander(t("ARIMA order"), expanded=True):
                st.caption(t("ARIMA(p,d,q)(P,D,Q)[m]: p = past values, d = differences, q = past errors. "
                             "The second group is the seasonal part, with m = the season length. "
                             "Tip: the ACF/PACF in the Data Explorer can suggest p and q."))
                oc1, oc2, oc3 = st.columns(3)
                p_ord = int(oc1.number_input("p", 0, 5, 1, key='arima_p'))
                d_ord = int(oc2.number_input("d", 0, 2, 1, key='arima_d'))
                q_ord = int(oc3.number_input("q", 0, 5, 1, key='arima_q'))
                sc1, sc2, sc3 = st.columns(3)
                P_ord = int(sc1.number_input("P", 0, 2, 0, key='arima_P'))
                D_ord = int(sc2.number_input("D", 0, 1, 0, key='arima_D'))
                Q_ord = int(sc3.number_input("Q", 0, 2, 0, key='arima_Q'))
                if (P_ord or D_ord or Q_ord) and season_length < 2:
                    st.warning(t("The seasonal part needs a season length of 2 or more."))
                model_params = {
                    'order': (p_ord, d_ord, q_ord),
                    'seasonal_order': (P_ord, D_ord, Q_ord),
                }

        if module_type == "MLForecast":
            with st.sidebar.expander(t("ML-Specific Parameters")):
                lags_input = st.text_input(
                    t("Lags (comma-separated):"),
                    value="1,12",
                    help=t("Lag features to use (e.g., 1,12 for lag-1 and lag-12)")
                )
                try:
                    lags = [int(x.strip()) for x in lags_input.split(',')]
                except:
                    lags = [1, 12]

        elif module_type == "NeuralForecast":
            with st.sidebar.expander(t("Neural-Specific Parameters")):
                input_size = st.number_input(
                    t("Input size (lookback window):"),
                    min_value=1,
                    max_value=min(100, len(train_df)),
                    value=min(12, len(train_df) // 2),
                    help=t("Number of past observations to use")
                )

                hidden_size = st.number_input(
                    t("Hidden size:"),
                    min_value=4,
                    max_value=128,
                    value=16,
                    help=t("Size of hidden layers")
                )

                max_steps = st.number_input(
                    t("Max training steps:"),
                    min_value=10,
                    max_value=1000,
                    value=100,
                    help=t("Number of training epochs")
                )

                model_params = {
                    'encoder_hidden_size': hidden_size,
                    'max_steps': max_steps
                }

        # Prepare parameters dictionary
        params = {
            'freq': freq,
            'season_length': season_length,
            'horizon': horizon,
            'model_params': model_params
        }

        if module_type == "MLForecast":
            params['lags'] = lags

        if module_type == "NeuralForecast":
            params['input_size'] = input_size

        # Main area - Data Preview
        st.header(t("📊 Data Overview"))

        col1, col2 = st.columns(2)

        with col1:
            st.subheader(t("Data Summary"))
            st.write(t('**Total observations:** {0}').format(len(data)))
            st.write(t('**Date range:** {0} to {1}').format(data['ds'].min().date(), data['ds'].max().date()))
            st.write(t('**Value range:** {0:.2f} to {1:.2f}').format(data['y'].min(), data['y'].max()))
            st.write(t('**Mean:** {0:.2f}').format(data['y'].mean()))
            st.write(t('**Std Dev:** {0:.2f}').format(data['y'].std()))

        with col2:
            st.subheader(t("Train/Test Split"))
            st.write(t('**Training set:** {0} observations').format(len(train_df)))
            st.write(t('**Test set:** {0} observations').format(len(test_df)))
            st.write(t('**Split ratio:** {0}/{1}').format(100-test_size, test_size))

        # Plot time series
        st.subheader(t("Time Series Plot"))
        fig = plot_time_series(data)
        st.plotly_chart(fig, use_container_width=True)

        # Show data table
        with st.expander(t("View Data Table")):
            col_left, col_right = st.columns(2)
            with col_left:
                st.write(t("**First 10 rows:**"))
                st.dataframe(data.head(10))
            with col_right:
                st.write(t("**Last 10 rows:**"))
                st.dataframe(data.tail(10))

        # Data Explorer (same as in Compare mode)
        if render_explorer is not None:
            with st.expander(t("🔎 Data Explorer (trend, seasonality, ACF/PACF, stationarity)")):
                try:
                    render_explorer(data, int(season_length))
                except Exception as e:
                    st.warning(t("The Data Explorer could not be drawn: {0}").format(e))

        # Run Forecast Button
        st.header(t("🚀 Run Forecast"))

        if st.button(t("Run Forecast"), type="primary", use_container_width=True):
            with st.spinner(t('Running {0} with {1} - {2}...').format(strategy, module_type, model_type)):
                results = run_forecast(
                    module_type=module_type,
                    model_type=model_type,
                    strategy=strategy,
                    train_df=train_df,
                    test_df=test_df if strategy == "One-step forecast" else test_df,
                    params=params
                )

                if results is not None:
                    st.session_state.forecast_results = results
                    st.success(t("✅ Forecast completed successfully!"))

        # Display Results
        if st.session_state.forecast_results is not None:
            results = st.session_state.forecast_results

            st.header(t("📈 Forecast Results"))

            # Metrics
            st.subheader(t("Performance Metrics"))
            display_metrics(results['metrics'])

            # Forecast Plot
            st.subheader(t("Forecast vs Actual"))
            fig_forecast = plot_forecast_results(
                results,
                title=f"{module_type} - {model_type} ({strategy})"
            )
            st.plotly_chart(fig_forecast, use_container_width=True)

            # Results table
            with st.expander(t("View Forecast Table")):
                st.dataframe(results['forecasts'])

            # Download results
            st.subheader(t("💾 Download Results"))
            csv = results['forecasts'].to_csv(index=False)
            st.download_button(
                label=t("Download Forecast CSV"),
                data=csv,
                file_name=f"forecast_{module_type}_{model_type}_{strategy.replace(' ', '_')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        # Forecast the future with the model chosen above (periods that have not happened yet)
        if render_future is not None:
            st.divider()
            try:
                render_future(
                    data[['ds', 'y']], freq, int(season_length),
                    [model_type] if module_type == "StatsForecast" else [],
                    [model_type] if module_type == "MLForecast" else [],
                    [model_type] if module_type == "NeuralForecast" else [],
                    params.get('lags', [1, 12]), [], [],
                    int(params.get('input_size', 12)), int(model_params.get('max_steps', 100)),
                    int(horizon), key_prefix='sfc',
                    stats_params={model_type: model_params} if module_type == "StatsForecast" else None,
                    signature=(module_type, model_type, str(model_params), len(data), str(freq), int(season_length)),
                )
            except Exception as e:
                st.warning(t("The future forecast could not be drawn: {0}").format(e))

    else:
        # Show instructions if no data loaded
        st.info(t("👈 Please load data from the sidebar to get started"))

        st.markdown(t("""
        ### Getting Started

        1. **Choose a data source:**
           - Upload your own CSV file with datetime and value columns
           - Or select a pre-loaded sample dataset

        2. **Configure forecasting:**
           - Select forecasting module (Statistical, ML, or Neural)
           - Choose a specific model
           - Pick a forecasting strategy
           - Adjust parameters as needed

        3. **Run forecast and analyze results:**
           - View performance metrics (MAE, RMSE, MAPE)
           - Visualize forecast vs actual values
           - Download results as CSV

        ### Forecasting Strategies

        - **One-step forecast**: Refits model for each prediction (slowest, most accurate)
        - **Multi-step recursive**: Uses previous predictions to forecast ahead (balanced)
        - **Multi-output direct**: Generates all predictions at once (fastest)

        ### Module Capabilities

        | Module | One-step | Recursive | Direct |
        |--------|----------|-----------|--------|
        | StatsForecast | ✅ | ✅ | ❌ |
        | MLForecast | ✅ | ✅ | ✅ |
        | NeuralForecast | ✅ | ✅ | ✅ |
        """))


if __name__ == "__main__":
    main()
    render_sidebar_art()
