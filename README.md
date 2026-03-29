# Crypto Volatility Horserace

**Multimodal Deep Learning Architecture for Cryptocurrency Volatility Forecasting: A Comparative Benchmarking Study**

## Overview

This project benchmarks a **CNN-BiLSTM with Multi-Head Attention** on fused **market + sentiment + on-chain** features against econometric and ML baselines (ARIMA, GARCH, HAR-RV, GJR-GARCH, SVR, naive persistence, and shallow DL ablations) for **daily realized volatility** on a configurable crypto universe.

### Core Hypothesis

> Asset-specific market, sentiment, and on-chain signals are most useful for forecasting volatility in speculative assets and shock regimes, rather than uniformly across all cryptocurrencies.

## Architecture

```
┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐
│  Pillar 1    │   │  Pillar 2    │   │  Pillar 3            │
│  Market      │   │  Sentiment   │   │  On-Chain            │
│  (yfinance)  │   │  Fear&Greed, │   │  Coin Metrics        │
│  (+ opt CMC) │   │  news,       │   │  Community API       │
│              │   │  FinBERT*)   │   │  (+ opt Glassnode)   │
└──────┬───────┘   └──────┬───────┘   └──────────┬───────────┘
       │                  │                      │
       └──────────────────┼──────────────────────┘
                          ▼
                ┌──────────────────┐
                │   Data Fusion    │
                │  join, ffill,    │
                │  scale, windows  │
                └────────┬─────────┘
                         ▼
      ┌─────────────────────────────────────┐
      │  1D-CNN → Bi-LSTM → Multi-Head Attn │
      │  (widths in config.py, e.g. 32/32)   │
      └─────────────────────────────────────┘
```

\*FinBERT daily polarity when `ENABLE_FINBERT_ON_INGEST=1` or when `data/features/sentiment/finbert_daily.csv` is present.

## Project Structure

```
crypto_horserace/
├── config.py
├── main.py                    # Single entry: collect → preflight → train → evaluate
├── requirements.txt
├── requirements-gpu-wsl.txt   # WSL: use with tensorflow[and-cuda]
├── .env.example               # Copy to .env for API keys (loaded at startup)
├── scripts/
│   └── wsl_tensorflow_gpu_setup.sh
├── src/
│   ├── data_collection.py     # Orchestrates three pillars
│   ├── ingest_market.py
│   ├── ingest_market_cmc.py
│   ├── ingest_sentiment.py
│   ├── sentiment_finbert.py
│   ├── ingest_onchain.py
│   ├── fuse_data.py
│   ├── data_quality.py
│   ├── baselines.py
│   ├── model_cnn_lstm.py
│   ├── model_dl_baselines.py
│   ├── horserace_baselines.py
│   ├── evaluate.py
│   ├── asset_utils.py
│   └── collection_utils.py
├── data/                      # Created at runtime (often gitignored)
├── models/
└── results/
```

## Quick Start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/WSL: source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # add CRYPTOPANIC_API_KEY etc. if you use live APIs

python main.py
```

Phase 1 of `main.py` runs **collection** (`collect_feature_datasets`), then **preflight** (`run_data_preflight`). Reports:

- `results/data_source_report.csv`
- `results/data_quality_report.csv`
- `results/data_preflight_report.json`

If `PAPER_MODE=True` in `config.py`, synthetic sentiment/on-chain fails preflight so you do not train on fake pillars by accident.

**Data layout:** raw and feature CSVs under `data/raw/` and `data/features/`; merged panels under `data/processed/`. Optional local archives are picked up first—see docstrings in `ingest_sentiment.py` and `ingest_onchain.py`.

**Defaults:** `ENABLE_ONCHAIN_API=True` uses Coin Metrics Community (set `COINMETRICS_API_KEY` for enterprise metrics). Google Trends is off by default (`ENABLE_GOOGLE_TRENDS`).

### TensorFlow GPU on Windows (WSL2)

Native Windows TensorFlow 2.11+ does not use NVIDIA GPUs. Use **WSL2 Ubuntu** and:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip build-essential
cd /mnt/c/.../crypto_horserace
chmod +x scripts/wsl_tensorflow_gpu_setup.sh
./scripts/wsl_tensorflow_gpu_setup.sh
source .venv-wsl/bin/activate
python main.py
```

See script header and `.gitattributes` (LF for `*.sh`) if line-ending errors appear on Windows.

**If `GPUs []` after setup:** The default `pip install torch` pulls **CUDA 13** wheels that clash with TensorFlow’s **CUDA 12** pip libraries. The setup script installs **CPU-only PyTorch** (FinBERT does not need a GPU here). If you already ran an older script version, remove the venv and reinstall:

```bash
rm -rf .venv-wsl
./scripts/wsl_tensorflow_gpu_setup.sh
```

Or manually: `pip install "torch>=2.1.0" --index-url https://download.pytorch.org/whl/cpu` after TensorFlow, and uninstall conflicting `nvidia-*` CUDA 13 packages if pip still reports errors (cleanest is a fresh venv).

## Google Colab

There is no bundled notebook. Zip or clone the repo into Colab’s runtime, `pip install -r requirements.txt`, enable a **GPU** runtime, set secrets as environment variables, and run `main.py` (or import and call smaller pieces). Mount Drive if you want persistent `data/` and `results/`.

## Phases

| Phase | Milestone | Deliverable |
|-------|-----------|-------------|
| **Phase 1** | ETL | Three pillars merged, preflight JSON/CSV |
| **Phase 2** | Baselines | ARIMA, GARCH, optional HAR-RV / GJR-GARCH |
| **Phase 3** | DL | CNN-BiLSTM-Attention (+ optional ablations) |
| **Phase 4** | Evaluation | Comparison tables, DM tests, plots, backtest-style metrics |

## Output

Artifacts are written under `results/` with **per-asset, per-horizon suffixes** (e.g. `comparison_table_BTC_USD_h1.csv`). Typical files include comparison tables (RMSE, MAE, DoC, R²), Diebold–Mariano tables, shock/regime slices, prediction overlays, training curves, and attention visuals.

## Data Sources

- **Market:** Yahoo Finance via `yfinance`; optional CoinMarketCap OHLCV with `COINMARKETCAP_API_KEY`
- **Sentiment:** Alternative.me Fear & Greed; optional CryptoPanic (`CRYPTOPANIC_API_KEY`); optional FinBERT daily polarity
- **On-chain:** Coin Metrics (Community or bearer token); optional Glassnode (`GLASSNODE_API_KEY`); local CSV fallbacks supported

## Technology Stack

- Python 3.10+
- TensorFlow / Keras
- pandas, numpy, scikit-learn
- arch, statsmodels
- matplotlib, seaborn
- transformers + torch (FinBERT path)

## Timeframe

Default sample window is set in `config.py` (`START_DATE`, `END_DATE`; optional `CRYPTO_HORSERACE_DATA_EXPERIMENT` preset).
