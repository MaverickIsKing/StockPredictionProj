# Stock Prediction with an LSTM

A PyTorch time-series experiment that uses 29 trading sessions to predict the next session's open, high, low, adjusted close, and volume. The bundled dataset contains five tickers. The default experiment selects **LITE** and plots its held-out adjusted-close predictions.

## Run the bundled experiment

Use uv and Python 3.12, the version selected by the repository. Run from the repository root so the scripts can locate the bundled CSV. The training run uses local data and needs no market-data credentials.

```sh
git clone https://github.com/MaverickIsKing/StockPredictionProj.git
cd StockPredictionProj
uv sync --locked
uv run python train.py
```

The script uses CUDA when available and otherwise uses the CPU. It trains for **1,000 full-batch epochs** by default. For a short trial, lower `num_epochs` in `train.py`. The script prints loss every 25 epochs, saves the model parameters to `MyLSTMforStockPred.pth`, and opens a Matplotlib figure showing actual and predicted adjusted close, absolute error, and a test RMSE reference line. [Training script](train.py)

## What the model sees

The default CSV contains 1,254 LITE rows from July 14, 2021 through July 13, 2026. The script forward-fills missing values and constructs 1,224 overlapping 30-session windows. It assigns the first 979 windows to training and the final 245 to testing, preserving their order. [Bundled data](NVDAGOOGTSLAMULITE2026-07-14-19-55-00.csv)

| Stage | Default experiment |
| --- | --- |
| Input | The first 29 rows of each window, with features in the order `Open`, `High`, `Low`, `Adj Close`, `Volume`. |
| Target | All five features from row 30. Adjusted close is the fourth output. |
| Model | A four-layer LSTM with 128 hidden units. A linear layer maps its last time step to five predictions. [Model definition](model.py) |
| Training objective | Mean squared error across all five outputs plus an L3-norm penalty on adjusted-close errors. The optimizer is AdamW. |

## Interpret the plot

- **The target enters the input scaling.** Each window's scaler is fitted on all 30 rows, including the session being predicted. This gives the model information that would be unavailable at forecast time. To evaluate a next-session forecast, fit the scaler on the 29 input rows and use it to transform both inputs and target.
- **The RMSE uses the wrong price scale.** The evaluation code multiplies every standardized output by the window's high-price standard deviation and adds its open-price standard deviation. To recover adjusted close, multiply its standardized value by the adjusted-close standard deviation and add the adjusted-close mean, both taken from the input history.
- **The horizontal axis shows row numbers.** It uses integer indices from the combined CSV. Pairing each prediction with the LITE date from row 30 of its window gives the corresponding trading date.

## Use another ticker or refresh the CSV

The bundled snapshot also includes NVDA, GOOG, TSLA, and MU. Edit the `Ticker` filter in `train.py` to select one. The following command fetches a fresh five-year snapshot of all five tickers from Yahoo Finance.

```sh
uv run python yfinanceTest.py
```

The downloader writes a timestamped CSV in the repository root. To train on that snapshot, update `file_name` in both `train.py` and `dataManip.py`. The model imports `dataManip.py`, which reads its own copy of the configured file during startup. [Downloader](yfinanceTest.py) · [Data preparation](dataManip.py)
