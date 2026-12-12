# nixtla-forecasting-app
 
A Streamlit app for time series forecasting. Upload a CSV, pick the date and value columns, and compare statistical, machine learning and neural network models with a rolling back-test. The models come from Nixtla's three libraries: **StatsForecast**, **MLForecast** and **NeuralForecast**.
 
**Live app:** https://nixtla-forecasting-app-azqtrysny4nst9muodntrg.streamlit.app/
 
The interface is available in **English and Spanish** (selector at the top of the sidebar).
 
## What the app does
 
The app has two modes, chosen in the sidebar.
 
**Compare models (back-test)** is the main feature.
- Runs several models from the three libraries in **one run**.
- Tests them with Nixtla's `cross_validation` over several time windows, instead of a single train/test split.
- Averages the metrics over the windows and ranks the models in a **leaderboard**.
- Plots the **top 2 or 3 models** against the actual values for any window.
- Writes a **Forecast Insights** summary that explains the results in plain language.
- Shows the settings that **AutoARIMA and AutoETS** chose in each window.
- Has a **Data Explorer** tab to study the series before modelling it.
- Has a **Forecast** tab that predicts the **future** (periods that have not happened yet) with **prediction intervals**.
- Lets you **save and reload** the configuration as a JSON file.
 
Compare mode has three tabs: **Data Explorer**, **Back-test & results** and **Forecast**.
 
**Single model** is the course template: one model, one train/test split, and three forecasting strategies (one-step, multi-step recursive, multi-output direct). It also has the **Data Explorer** (in an expander) and lets you choose the **ARIMA order** (p,d,q)(P,D,Q) by hand when the `arima` model is selected. At the bottom, **Forecast the future** trains the chosen model on all the data and predicts the next periods with a prediction interval (80%, 90% or 95%), as in the Forecast tab of Compare mode.
 
## Compare mode in detail
 
### Models
 
| Library | Models offered | Default |
|---|---|---|
| StatsForecast | AutoARIMA, AutoETS, SeasonalNaive, Naive, RWDrift | AutoARIMA, AutoETS, SeasonalNaive |
| MLForecast | LightGBM, XGBoost, RandomForest, LinearReg | LightGBM |
| NeuralForecast | NHITS, LSTM, GRU, RNN, MLP | NHITS |
 
The default run uses five models (three statistical, one machine learning, one neural network).
 
### How the three libraries fit together
 
All three libraries read the same table in long format, with columns `unique_id`, `ds` (date) and `y` (value). That is what lets the app run them on the same data and compare them:
 
- **StatsForecast** fits classical statistical models (ARIMA, exponential smoothing, naive methods). It is fast and needs no features.
- **MLForecast** turns the series into a regular machine learning problem. It builds lag features (and optional moving averages) and trains scikit-learn style models, forecasting recursively.
- **NeuralForecast** trains neural networks that look at a window of past values (`input_size`) and predict the whole horizon at once.
 
Each library has its own `cross_validation` method, and all of them return the same shape of result: one row per date and cutoff, with a column per model. The app joins these tables on `(unique_id, ds, cutoff)` and evaluates them together.
 
### Evaluation
 
1. The end of the series is cut into `n_windows` back-test windows, each `h` steps long and spaced `step_size` apart.
2. In every window, each model forecasts the next `h` steps from the data before the cutoff.
3. MAE, RMSE, MAPE and sMAPE are computed **per window** and then averaged.
4. Models are ranked by average MAE.
 
The leaderboard also shows:
- `windows_won`: in how many windows the model had the lowest MAE. A model can have the best average and still win few windows, which means it is not consistent.
- `MAE_std`: how much the MAE changes between windows (smaller = more stable).
- `vs_benchmark_%`: improvement in MAE over a **benchmark** model (SeasonalNaive by default). A negative value means the model is worse than the simple benchmark.
 
The best model is highlighted (green row and a trophy) in the leaderboard.
 
MAPE skips points where the actual value is 0. sMAPE counts 0 versus 0 as a perfect forecast.
 
**Forecast strategy per library.** The back-test does not use the same strategy in every library, because it depends on the model:
 
| Library | Strategy in Compare mode |
|---|---|
| StatsForecast | Fitted once per window, forecasts all `h` steps. ARIMA and ETS are **recursive** by nature. |
| MLForecast | **Recursive** (default) or **Direct**, chosen in *ML parameters → Forecast strategy*. Recursive feeds each prediction back as a lag for the next step, so errors can accumulate. Direct trains one model for each step of the horizon (`max_horizon`), which avoids that accumulation but trains `h` models per window and is slower. |
| NeuralForecast | **Multi-output direct**: the network predicts the whole horizon at once. |
 
One-step-ahead forecasting (refitting at every step) is available in **Single model** mode, together with the other two strategies, but not in Compare mode because it would make a multi-model back-test very slow.
 
**Machine learning options.** Besides the **lags** (for example `1,12` means exactly lag 1 and lag 12, not every lag from 1 to 12), the app can add **moving averages** as features and can **remove the trend before training** (first or seasonal difference). Tree models (LightGBM, Random Forest, XGBoost) cannot predict values outside the range they saw while training, so on a trending series their forecast goes flat. Training on differences fixes this, and the forecasts are converted back automatically. The option is off by default.
 
**Settings chosen by AutoARIMA and AutoETS.** An expander under the leaderboard lists, for every window, the model each one selected (for example `ARIMA(5,0,1)(0,1,1)[12]` or `ETS(M,A,M)`) and its AICc.
 
**Neural networks are trained once** (before the first cutoff) and then predict the later windows. This is much faster. A checkbox in the sidebar retrains the network in every window, which is more rigorous but slower.
 
### Data Explorer tab
 
The first of the three tabs of Compare mode, **Data Explorer**, shows for the loaded series:
- the original series, and optionally its **regular differences** (0 to 3) and **seasonal differences** (0 to 2), which can be combined;
- a **trend / seasonal / residual decomposition** (STL, additive or multiplicative), with the strength of the trend and of the seasonality. The decomposition is always of the original series. In the multiplicative version the seasonal and residual panels show factors around 1.0;
- a **seasonal plot** with one line per cycle (for example one per year), to see whether the seasonal shape repeats;
- the **ACF and PACF** plots with the significance band (of the differenced series, if differences are chosen);
- the **ADF and KPSS** stationarity tests, with a verdict that combines both (also of the differenced series, and the app warns when that is the case).
 
Under each block, a short text explains what the result suggests (for example, "the ACF decays slowly, which is typical of a trend" or "the two tests disagree, so differencing once is a sensible next step"). These readings are rules of thumb, and they say so when the evidence is weak (for example with short series, where the tests have little power). The decomposition needs at least two full seasons of data.
 
### Forecast Insights
 
After a back-test, the **Forecast Insights** section explains the leaderboard in words: which model was best, how consistent it was across windows, which models beat the benchmark, which was the least stable, and a recommendation. It is **rule-based Python** (`insights.py`), with no AI service or API key. The rules are cautious on purpose:
- if the best two models are within 2% of each other, it says they are **tied** instead of naming a winner;
- if the best model did not win in every window, it says the lead is **not consistent**;
- with fewer than 3 windows it warns that the evidence is weak;
- if no model beats the benchmark, it recommends the simple benchmark;
- when models are close, it recommends the simpler one (statistical before machine learning before neural network).
 
### Forecast tab (the future)
 
The back-test says which models were good on the past. The **Forecast** tab trains the selected models on **all** the data and predicts the next periods (you choose how many) with a **prediction interval** of 80%, 90% or 95%:
- **StatsForecast** intervals come from the model itself.
- **MLForecast** intervals are **conformal**: they are built from the errors the model made in the last windows of the data. They need enough rows (about twice the horizon, plus the lags); if there are not enough, the forecast is shown without a band and the app explains why.
- **NeuralForecast** gives the forecast without an interval.
 
The chart shows the recent history, a line where the forecast starts and the band of the chosen model (the best model of the back-test by default). The table can be downloaded as CSV. A forecast is a best guess, not a promise: the intervals assume that the future behaves like the past.
 
### Configuration file
 
**Save configuration** downloads a JSON file with the selected models, the benchmark and the back-test settings (horizon, windows, step, frequency, season length, lags, moving averages, trend removal and neural parameters). **Load a saved configuration** applies it again. Invalid or unknown values in the file are skipped with a message, so a bad file cannot break the app. Only the settings are saved, not the data or the results. Compare mode only.
 
## Input checks
 
The app shows a clear message instead of crashing when it finds:
- an empty file, a file with no rows, a binary file or a file with a single column;
- a date column that does not contain dates (numeric years are accepted and read as January 1st);
- a value column that is not numeric;
- the same column chosen for date and value;
- repeated dates (the app expects one series with one row per date);
- fewer than 10 usable rows;
- a horizon, number of windows or season length that needs more data than the file has.
 
It also detects the separator (comma, semicolon, tab or pipe) and the encoding (UTF-8 or Latin-1). **Missing values** in the series are filled by linear interpolation (and the app says how many). Irregular dates and constant series produce a warning.
 
## Project structure
 
```
streamlit_app.py      User interface and the single-model mode
compare_tab.py        Interface of the compare mode (tabs, sidebar, run, leaderboard, insights, plots)
explorer_tab.py       Interface of the Data Explorer
explorer.py           Differences, decomposition, seasonal plot, ACF/PACF, ADF/KPSS and their readings
forecast_tab.py       Interface of the Forecast tab (future forecast and intervals)
future_forecast.py    Trains the models on all the data and forecasts the future with intervals
evaluation.py         Merges the libraries' results, computes metrics, builds the leaderboard
model_info.py         Settings chosen by AutoARIMA and AutoETS in each window
insights.py           Rule-based written summary of the back-test results
i18n.py               English / Spanish switch for the interface
translations_es.py    Spanish texts of the interface
data_loading.py       Safe CSV reading, column suggestions, cleaning and size checks
config_io.py          Saves, loads and validates the JSON configuration
sample_data.py        Example datasets (AirPassengers and others)
requirements.txt      Python dependencies
.streamlit/config.toml  Green theme (light and dark)
full_pipeline/
  df_statsforecast.py   StatsForecast wrapper + cross_validate_stats
  df_mlforecast.py      MLForecast wrapper + cross_validate_ml
  df_neuralforecast.py  NeuralForecast wrapper + cross_validate_neural
```
 
`streamlit_app.py`, `compare_tab.py`, `explorer_tab.py` and `forecast_tab.py` only handle the interface. The modeling lives in the three `df_*.py` modules, and the rest of the logic lives in `evaluation.py`, `explorer.py`, `insights.py`, `data_loading.py` and `config_io.py`, (and `future_forecast.py`, `model_info.py`), which contain no Streamlit code.
 
## Run it locally
 
Python 3.11 or 3.12 is recommended.
 
```bash
git clone https://github.com/Leogarw/nixtla-forecasting-app.git
cd nixtla-forecasting-app
 
# Optional: a separate environment
conda create -n nixtla python=3.11
conda activate nixtla
 
pip install -r requirements.txt
streamlit run streamlit_app.py
```
 
The app opens at `http://localhost:8501`. Training the neural network can take a few minutes the first time; lowering **Max training steps** in the sidebar makes it faster.
 
To check each library on its own, run the example scripts from the `full_pipeline` folder:
 
```bash
cd full_pipeline
python df_statsforecast.py
python df_mlforecast.py
python df_neuralforecast.py
```
 
## Deploy on Streamlit Community Cloud
 
1. Push the repository to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Choose **Create app**, then select the repository, the `main` branch and `streamlit_app.py` as the main file.
4. In **Advanced settings**, pick Python 3.11 or 3.12.
5. Press **Deploy**. The first install takes several minutes. Later commits to the repository update the app automatically.
 
The app uses no secrets or API keys.
 
## Limitations
 
- Compare mode forecasts **one series at a time**. Files with several series must be filtered or aggregated first.
- The save/load configuration works in compare mode only, not in single-model mode.
- The language selector translates the interface (titles, buttons, labels, short help texts). The long written readings of the Data Explorer and Forecast Insights, the data-loading messages and the chart labels stay in English.
- The future forecast of the neural network has no prediction interval, and the conformal intervals of the machine learning models need enough rows.
- Only the chosen value column is forecast. Other columns are ignored and not used as extra inputs.
- The free Streamlit Cloud tier has limited memory, so very long series or many neural models may be slow.
- A back-test measures how models would have done in the past. It does not guarantee future accuracy.
- The stationarity tests and the Forecast Insights are guides, not proofs. With few observations or windows their conclusions are weak, and the app says so.
 
## Built with
 
[Streamlit](https://streamlit.io), [StatsForecast, MLForecast and NeuralForecast](https://nixtlaverse.nixtla.io), [Plotly](https://plotly.com/python/), pandas and scikit-learn.
