# Air Quality Time Series Forecasting

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

> **Master's Thesis Project** - Comparative study of Machine Learning and Deep Learning techniques for air quality prediction using the London Average Air Quality Levels (LAAQL) dataset.

## 📋 Overview

This project was developed as part of the Master's Degree in Artificial Intelligence at **Universidad Internacional de La Rioja (UNIR)**. It presents a comprehensive comparison of time series forecasting algorithms to predict ground-level ozone (O₃) concentration in London.

### 🎯 Objectives

1. Compare the performance of statistical and deep learning models for time series forecasting
2. Evaluate different hyperparameter tuning strategies (GridSearch, Optuna, ParameterGrid)
3. Identify the most effective approach for air quality prediction
4. Analyze model behavior across different temporal resolutions (daily vs. monthly)

## 📊 Dataset

**Source:** [London Average Air Quality Levels (LAAQL)](https://data.london.gov.uk/dataset/london-average-air-quality-levels) - King's College London

| Feature | Description |
|---------|-------------|
| **Time Range** | Multi-year hourly observations |
| **Target Variable** | O₃ (Ozone) concentration in µg/m³ |
| **Features** | NO, NO₂, NOx, PM10, PM2.5, SO₂ (Roadside & Background) |
| **Preprocessing** | Missing value handling (>10% threshold), temporal resampling |

## 🤖 Models Implemented

| Model | Type | Tuning Strategy | Description |
|-------|------|-----------------|-------------|
| **SARIMAX** | Statistical | Auto ARIMA (Powell) | Seasonal ARIMA with exogenous variables |
| **LSTM** | Deep Learning | GridSearchCV | Long Short-Term Memory neural network |
| **DeepAR** | Probabilistic DL | Optuna | Amazon's autoregressive RNN for probabilistic forecasting |
| **Neural Prophet** | Hybrid | ParameterGrid | Facebook's neural network-based time series model |

## 📁 Project Structure

```
air-quality-time-series-forecasting/
├── README.md                                    # Project documentation
├── MODELS.md                                    # Detailed model documentation
├── requirements.txt                             # Python dependencies
│
├── notebooks/
│   ├── 01_sarimax_auto_arima.ipynb             # SARIMAX with Auto ARIMA
│   ├── 02_lstm_gridsearch.ipynb                # LSTM with GridSearch
│   ├── 03_deepar_optuna.ipynb                  # DeepAR with Optuna tuning
│   ├── 04_neuralprophet_daily.ipynb            # Neural Prophet (daily sampling)
│   └── 05_neuralprophet_monthly.ipynb          # Neural Prophet (monthly sampling)
│
└── data/
    └── air-quality-london-time-of-day.csv      # Dataset (download required)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook or Google Colab
- GPU recommended for deep learning models

### Installation

```bash
# Clone the repository
git clone https://github.com/cristofima/air-quality-time-series-forecasting.git
cd air-quality-time-series-forecasting

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Notebooks

The notebooks were originally developed in **Google Colab**. You can run them locally or upload to Colab:

```bash
# Local execution
jupyter notebook notebooks/
```

**For Google Colab:**
1. Upload the notebook to Google Colab
2. Upload the dataset to `/content/` directory
3. Run cells sequentially

## 📈 Results Summary

| Model | MSE | MAE | RMSE | MAPE |
|-------|-----|-----|------|------|
| SARIMAX | TBD | TBD | **3.29** | TBD |
| LSTM | TBD | TBD | TBD | TBD |
| DeepAR | TBD | TBD | TBD | TBD |
| Neural Prophet (Daily) | TBD | TBD | TBD | **9.55%** |
| Neural Prophet (Monthly) | TBD | TBD | TBD | TBD |

> **Note:** Results are based on 80/20 train-test split with monthly resampled data.

## 📓 Notebooks Description

### 1. SARIMAX with Auto ARIMA
- Uses `pmdarima` library for automatic ARIMA order selection
- Powell optimization method for parameter estimation
- Seasonal decomposition with m=12 (monthly seasonality)

### 2. LSTM with GridSearch
- Keras/TensorFlow implementation
- MinMaxScaler normalization
- Hyperparameter grid search for optimal architecture

### 3. DeepAR with Optuna
- GluonTS library implementation (PyTorch backend)
- Bayesian hyperparameter optimization with Optuna
- Probabilistic forecasting with confidence intervals

### 4-5. Neural Prophet (Daily/Monthly)
- Meta's NeuralProphet library
- Additive seasonality mode (yearly, weekly, daily)
- ParameterGrid search for changepoint optimization

## 🔧 Key Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| pandas | ≥1.3.0 | Data manipulation |
| numpy | ≥1.21.0 | Numerical operations |
| matplotlib | ≥3.4.0 | Visualization |
| seaborn | ≥0.11.0 | Statistical plots |
| scikit-learn | ≥0.24.0 | ML utilities, metrics |
| statsmodels | ≥0.12.0 | SARIMAX, statistical tests |
| pmdarima | ≥1.8.0 | Auto ARIMA |
| keras/tensorflow | ≥2.6.0 | LSTM neural network |
| gluonts | ≥0.10.0 | DeepAR implementation |
| optuna | ≥2.10.0 | Hyperparameter optimization |
| neuralprophet | ≥0.3.0 | Neural Prophet model |

## 📊 Evaluation Metrics

All models are evaluated using standard regression metrics:

- **MSE** (Mean Squared Error): Penalizes large errors
- **MAE** (Mean Absolute Error): Average absolute deviation
- **RMSE** (Root Mean Squared Error): Same units as target variable
- **MAPE** (Mean Absolute Percentage Error): Percentage-based error metric

## 🎓 Academic Context

| | |
|---|---|
| **Institution** | Universidad Internacional de La Rioja (UNIR) |
| **Program** | Master's Degree in Artificial Intelligence |
| **Project Type** | Trabajo Fin de Máster (TFM) |
| **Author** | Cristopher Coronado |
| **Year** | 2022-2023 |

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🔗 Related Links

- [London Air Quality Network](https://www.londonair.org.uk/)
- [LAAQL Dataset](https://data.london.gov.uk/dataset/london-average-air-quality-levels)
- [GluonTS Documentation](https://ts.gluon.ai/)
- [NeuralProphet Documentation](https://neuralprophet.com/)

## 📬 Contact

**Cristopher Coronado**
- Portfolio: [cristopher-coronado-portfolio.vercel.app](https://cristopher-coronado-portfolio.vercel.app)
- GitHub: [@cristofima](https://github.com/cristofima)
- LinkedIn: [cristopher-coronado](https://linkedin.com/in/cristopher-coronado)

---

⭐ If you found this project useful, please consider giving it a star!
