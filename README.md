# Household Power Forecasting

This project implements the machine learning course assignment for multivariate
daily household power forecasting.

## Data

Required raw files in the project root:

- `household_power_consumption.txt`
- `MENSQ_92_previous-1950-2024.csv`

The power data is aggregated from minute level to day level. Weather data is
monthly Météo-France data for department 92 and is joined to daily power records
by year-month.

## Models

- LSTM: `src/models/lstm_model.py`
- Transformer: `src/models/transformer_model.py`
- CNN + Transformer: `src/models/improved_model.py`

Each model is trained separately for 90-day and 365-day prediction.

## Run

Use the local conda environment:

```powershell
conda run -n forerunner_pytorch python run_experiments.py --model all --horizon all --seeds 42 43 44 45 46
```

For a fast smoke test:

```powershell
conda run -n forerunner_pytorch python run_experiments.py --model lstm --horizon 90 --seeds 42 --epochs 1 --smoke-test
```

Outputs:

- processed daily data: `data/processed/daily_power_weather.csv`
- metrics: `results/metrics/`
- figures: `results/figures/`
- checkpoints: `checkpoints/`

