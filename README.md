# Regional Dengue Forecasting Model

A research-oriented Python project for collecting, preparing, modeling, and
evaluating dengue data for Nepal. The repository includes the analysis
pipeline, collected and processed datasets, saved model artifacts, evaluation
outputs, and selected model-result figures.

> **Research use only:** Forecasts and evaluation results are experimental.
> They are not medical advice or a substitute for validated public-health
> surveillance and decision-making.

## Project contents

| Path | Description |
|---|---|
| [`nepal-dengue-prediction/main.py`](nepal-dengue-prediction/main.py) | Command-line entry point for the project pipeline |
| [`nepal-dengue-prediction/src/`](nepal-dengue-prediction/src/) | Data collection, preprocessing, feature engineering, training, evaluation, forecasting, and dashboard modules |
| [`nepal-dengue-prediction/data/`](nepal-dengue-prediction/data/) | Raw, processed, and geographic data |
| [`nepal-dengue-prediction/models/`](nepal-dengue-prediction/models/) | Saved machine-learning and neural-network models, plus model metadata and a scaler |
| [`nepal-dengue-prediction/outputs/`](nepal-dengue-prediction/outputs/) | Evaluation metrics, feature-selection and explainability results, and other generated outputs |
| [`figures/`](figures/) | Selected model evaluation and explainability figures |
| [`eeData/fetchData.py`](eeData/fetchData.py) | Google Earth Engine data-fetching utilities |
| `landsat_image_metadata.csv`, `landsat_temperature_timeseries.csv` | Landsat metadata and temperature time-series data |

## Pipeline

The command-line interface is in `nepal-dengue-prediction/`. Available modes:

| Mode | Purpose |
|---|---|
| `collect` | Collect dengue, weather, population, and geographic data through the configured collectors |
| `preprocess` | Clean and merge data, then create model features |
| `eda` | Run exploratory data analysis |
| `train` | Train the configured machine-learning and deep-learning models |
| `evaluate` | Evaluate models and generate explainability results |
| `forecast` | Generate experimental forecasts from processed data and saved models |
| `dashboard` | Launch the Streamlit dashboard |
| `full` | Run collection, preprocessing, analysis, training, evaluation, and forecasting in sequence |

The training code includes tree-based classifiers and sequence models,
including LSTM, bidirectional LSTM, GRU, CNN-LSTM, and Transformer
architectures. The project saves model metrics and explainability outputs
under `outputs/` and trained artifacts under `models/`.

## Setup

```bash
git clone https://github.com/ayushkdl12/Regional-Dengue-Forecasting-Model.git
cd Regional-Dengue-Forecasting-Model/nepal-dengue-prediction

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The dependency list includes machine-learning, geospatial, and dashboard
packages. Installation requirements can vary by operating system and Python
version.

## Run the pipeline

From `nepal-dengue-prediction/`, run an individual stage as needed:

```bash
python main.py --mode preprocess
python main.py --mode train
python main.py --mode evaluate
python main.py --mode forecast
python main.py --mode dashboard
```

`python main.py --mode full` also runs data collection. Collection may require
network access and can replace files in `data/raw/`; review the configured
collectors before running it if you want to preserve the included datasets.
The Earth Engine helper in `eeData/` is separate from the main CLI and requires
Google Earth Engine authentication and a configured project.

## Data and results

- `data/raw/` contains source datasets; `data/processed/` contains merged,
  feature-engineered, prediction, and forecast data.
- `models/` contains serialized model files. Only load serialized artifacts
  from sources you trust.
- `outputs/` contains model summaries, evaluation results, feature-selection
  and explainability outputs, and forecast results.
- `figures/` contains selected evaluation and explainability plots.

Data provenance, coverage, and quality should be checked against the source
files and collection modules before reuse. Re-evaluate the models with an
appropriate temporal validation strategy before drawing conclusions or using
forecasts operationally.
