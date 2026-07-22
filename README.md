# Car Price Prediction and Data Analysis

An end-to-end machine-learning project for analyzing vehicle listings and predicting car prices with an artificial neural network. The notebook covers exploratory analysis, extensive data cleaning, dimensionality reduction, feature engineering, preprocessing, model comparison, and artifact export.

Developed in Spring 2025 as a university machine-learning project. The project received a grade of 100%.

## Project Highlights

- Analyzed **34,033 vehicle records** with **148 original features**
- Removed more than 80 irrelevant, redundant, tracking, and empty columns
- Standardized inconsistent physical measurements and automotive specifications
- Handled missing and malformed values with cleaning and median imputation
- Applied a logarithmic transformation to the price target to reduce skew
- Scaled numerical features with `MinMaxScaler`
- encoded categorical features with `OneHotEncoder`
- Compared four TensorFlow neural-network architectures
- Selected a compact three-hidden-layer model for its balance of stability, simplicity, and outlier handling
- Exported the trained model, scaler, and encoder for later inference

## Workflow

1. **Dataset exploration** — dimensions, data types, descriptive statistics, missing values, and distributions
2. **Visualization** — histograms, box plots, scatter plots, and correlation analysis
3. **Feature reduction** — removal of IDs, links, marketing fields, duplicates, and empty columns
4. **Data cleaning** — normalization of units, text formats, and inconsistent numeric values
5. **Preprocessing** — train/validation/test splitting, log-target transformation, scaling, and one-hot encoding
6. **Model development** — iterative tuning of layer sizes, depth, dropout, optimizers, and epochs
7. **Evaluation** — training curves, test mean absolute error, and actual-versus-predicted plots
8. **Export** — Keras model and preprocessing objects saved for reuse

## Model Experiments

| Model | Architecture summary | Test MAE | Outcome |
| --- | --- | ---: | --- |
| Model 1 | 128 → 64 | 0.13 | Strong baseline, but less reliable around outliers |
| Model 2 | 64 → 32 → 16 | 0.14 | **Selected** for stability and lower complexity |
| Model 3 | 128 → 64 → 32 | 0.14 | Similar performance with additional complexity |
| Model 4 | 256 → 128 → 64 → 32 | 0.19 | Most complex and weakest generalization |

The target is log-transformed during training, so the reported MAE values are measured in transformed target space.

## Repository Contents

```text
car-price-prediction.ipynb   # Complete analysis and modeling workflow
requirements.txt             # Python dependencies
```

## Dataset

The notebook expects a file named `Cars_data.csv` in the repository root. The local dataset is approximately 109 MB, which exceeds GitHub's standard 100 MB file limit, so it is intentionally not committed.

```text
car-price-prediction/
├── car-price-prediction.ipynb
└── Cars_data.csv             # Add locally before running
```

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook car-price-prediction.ipynb
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook car-price-prediction.ipynb
```

Place `Cars_data.csv` beside the notebook before running the cells from top to bottom.

## Generated Artifacts

The selected model section exports:

- `trained_model.keras` — trained TensorFlow/Keras model
- `scaler.pkl` — fitted numerical scaler
- `one_hot_encoder.pkl` — fitted categorical encoder

These generated files are ignored by Git and can be recreated by running the notebook.

## Author

**Raghad Elajab**

Computer Science student at Khalifa University

[LinkedIn](https://www.linkedin.com/in/raghad-elajab/) · [GitHub](https://github.com/RaghadElajab)
