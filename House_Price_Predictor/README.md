# House Price Predictor

This project contains a simple regression-based house price prediction workflow.

## Structure

- `data/house_price_data.csv` - sample dataset used for training and analysis
- `models/` - saved regression models
- `app/app.py` - Streamlit app for predictions
- `generate_data.py` - synthetic data generator
- `eda.py` - quick exploratory data analysis script
- `train.py` - trains linear, ridge, and lasso models

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Workflow

1. Generate data if needed:

```bash
python generate_data.py
```

2. Train and save models:

```bash
python train.py
```

3. Run the Streamlit app:

```bash
streamlit run app/app.py
```

## Notes

The dataset is synthetic and meant for demonstration and learning.