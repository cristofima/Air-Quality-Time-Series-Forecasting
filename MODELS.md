# Models Documentation

Detailed documentation of the forecasting models implemented in this project.

## Table of Contents

- [1. SARIMAX (Statistical)](#1-sarimax-statistical)
- [2. LSTM (Deep Learning)](#2-lstm-deep-learning)
- [3. DeepAR (Probabilistic Deep Learning)](#3-deepar-probabilistic-deep-learning)
- [4. Neural Prophet (Hybrid)](#4-neural-prophet-hybrid)
- [5. Model Comparison](#5-model-comparison)

---

## 1. SARIMAX (Statistical)

### Overview

SARIMAX (Seasonal AutoRegressive Integrated Moving Average with eXogenous variables) is a classical statistical model for time series forecasting that captures both trend and seasonal patterns.

### Implementation Details

```python
from pmdarima.arima import auto_arima

# Auto ARIMA with seasonal component
model = auto_arima(
    train, 
    m=12,                    # Monthly seasonality
    method='powell',         # Optimization method
    error_action='warn'
)
```

### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `m` | 12 | Seasonal period (monthly data) |
| `method` | powell | Optimization algorithm |
| `seasonal` | True | Enable seasonal component |

### Key Characteristics

- ✅ Interpretable model parameters
- ✅ Works well with limited data
- ✅ Handles seasonality explicitly
- ❌ Assumes linear relationships
- ❌ Limited ability to capture complex patterns

### Output

- Point forecasts
- Confidence intervals
- Model diagnostics (residual analysis, Q-Q plots)

---

## 2. LSTM (Deep Learning)

### Overview

Long Short-Term Memory (LSTM) is a recurrent neural network architecture designed to learn long-term dependencies in sequential data.

### Architecture

```
Input Layer → LSTM Layer(s) → Dropout → Dense → Output
```

### Implementation Details

```python
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout

model = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(n_steps, 1)),
    Dropout(0.2),
    LSTM(units=50, return_sequences=False),
    Dropout(0.2),
    Dense(units=1)
])
```

### Hyperparameter Tuning (GridSearch)

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'units': [25, 50, 100],
    'dropout': [0.1, 0.2, 0.3],
    'epochs': [50, 100],
    'batch_size': [16, 32]
}
```

### Data Preprocessing

1. **Normalization:** MinMaxScaler (0-1 range)
2. **Sequence Creation:** Sliding window approach
3. **Train/Test Split:** 80/20 temporal split

### Key Characteristics

- ✅ Captures long-term dependencies
- ✅ Non-linear relationship modeling
- ✅ Flexible architecture
- ❌ Requires more data
- ❌ Computationally expensive
- ❌ Black-box model

---

## 3. DeepAR (Probabilistic Deep Learning)

### Overview

DeepAR is Amazon's autoregressive recurrent neural network model that produces **probabilistic forecasts**, providing not just point predictions but entire probability distributions.

### Implementation Details

```python
from gluonts.torch.model.deepar import DeepAREstimator
from gluonts.dataset.common import ListDataset

estimator = DeepAREstimator(
    freq="M",
    prediction_length=12,
    context_length=24,
    num_layers=2,
    num_cells=40,
    dropout_rate=0.1,
    trainer_kwargs={"max_epochs": 100}
)
```

### Hyperparameter Tuning (Optuna)

```python
import optuna

def objective(trial):
    params = {
        'num_layers': trial.suggest_int('num_layers', 1, 4),
        'num_cells': trial.suggest_int('num_cells', 20, 100),
        'dropout_rate': trial.suggest_float('dropout_rate', 0.0, 0.5),
        'context_length': trial.suggest_int('context_length', 12, 36)
    }
    # Train and evaluate model
    return validation_loss

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)
```

### Key Characteristics

- ✅ Probabilistic forecasts (uncertainty quantification)
- ✅ Automatic feature learning
- ✅ Handles multiple related time series
- ✅ State-of-the-art performance
- ❌ Requires significant computational resources
- ❌ Complex implementation

### Output

- Probability distributions (quantiles: 0.1, 0.5, 0.9)
- Point forecasts (median)
- Confidence intervals

---

## 4. Neural Prophet (Hybrid)

### Overview

Neural Prophet is Meta's neural network-based time series forecasting library that combines the interpretability of traditional decomposition methods with the flexibility of neural networks.

### Implementation Details

```python
from neuralprophet import NeuralProphet, set_random_seed

model = NeuralProphet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=True,
    seasonality_mode='additive',
    n_changepoints=60,
    epochs=50,
    loss_func='MSE'
)
```

### Hyperparameter Tuning (ParameterGrid)

```python
from sklearn.model_selection import ParameterGrid

params_grid = {
    'n_changepoints': [30, 60, 90],
    'epochs': [50, 100],
    'learning_rate': [0.01, 0.001]
}

grid = ParameterGrid(params_grid)
for params in grid:
    model = NeuralProphet(**params)
    model.fit(train_df)
    # Evaluate
```

### Temporal Resolutions Tested

| Resolution | Notebook | Use Case |
|------------|----------|----------|
| **Daily** | `04_neuralprophet_daily.ipynb` | Captures short-term patterns |
| **Monthly** | `05_neuralprophet_monthly.ipynb` | Focuses on seasonal trends |

### Key Characteristics

- ✅ Interpretable components (trend, seasonality)
- ✅ Automatic changepoint detection
- ✅ Handles missing data
- ✅ Built-in cross-validation
- ✅ Easy to use API
- ❌ Less flexible than pure neural networks

### Component Decomposition

Neural Prophet decomposes the time series into:
- **Trend:** Long-term progression
- **Yearly Seasonality:** Annual patterns
- **Weekly Seasonality:** Day-of-week effects
- **Daily Seasonality:** Hour-of-day effects

---

## 5. Model Comparison

### Methodology

1. **Data Split:** 80% training, 20% testing
2. **Resampling:** Monthly aggregation (mean)
3. **Metrics:** MSE, MAE, RMSE, MAPE

### Comparison Matrix

| Aspect | SARIMAX | LSTM | DeepAR | Neural Prophet |
|--------|---------|------|--------|----------------|
| **Type** | Statistical | Deep Learning | Probabilistic DL | Hybrid |
| **Interpretability** | High | Low | Medium | High |
| **Data Required** | Low | High | Medium | Medium |
| **Computation** | Fast | Slow | Medium | Medium |
| **Uncertainty** | Yes (CI) | No | Yes (quantiles) | Yes (CI) |
| **Seasonality** | Explicit | Learned | Learned | Explicit |
| **Tuning Method** | Auto ARIMA | GridSearch | Optuna | ParameterGrid |

### When to Use Each Model

| Model | Best For |
|-------|----------|
| **SARIMAX** | Strong seasonal patterns, limited data, interpretability needed |
| **LSTM** | Complex non-linear patterns, large datasets, sequence-to-sequence |
| **DeepAR** | Probabilistic forecasts, multiple related series, uncertainty quantification |
| **Neural Prophet** | Balance of interpretability and flexibility, trend analysis |

### Recommendations

Based on this comparative study:

1. **For operational forecasting:** Start with SARIMAX for baseline, then try Neural Prophet
2. **For research/complex patterns:** Use DeepAR or LSTM with proper hyperparameter tuning
3. **For uncertainty quantification:** DeepAR provides the best probabilistic outputs
4. **For interpretability:** Neural Prophet offers the best balance

---

## References

1. Salinas, D., et al. (2020). "DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks"
2. Triebe, O., et al. (2021). "NeuralProphet: Explainable Forecasting at Scale"
3. Hochreiter, S., & Schmidhuber, J. (1997). "Long Short-Term Memory"
4. Box, G. E., et al. (2015). "Time Series Analysis: Forecasting and Control"
