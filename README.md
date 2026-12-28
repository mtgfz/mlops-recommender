# mlops-recommender

MovieLens 1M recommender used for the MLOps TP1 (project structure, Git, first pipeline) and TP2 (ML Canvas, DVC versioning, reproducible pipeline).

## Installation on Windows

Run these commands in PowerShell from the repository root.

```powershell
py -3.11 -m venv venv
. .\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests/unit
```

## Data and reproduction

The DVC remote is a local folder at `C:\dvc-remote`. On a machine with the populated remote, run `dvc pull` followed by `dvc repro`. GitHub contains only pointers to the data and model. On a fresh machine, fetch MovieLens 1M from GroupLens and rebuild locally.

```powershell
$zip = Join-Path $env:TEMP 'ml-1m.zip'
Invoke-WebRequest https://files.grouplens.org/datasets/movielens/ml-1m.zip -OutFile $zip
Expand-Archive $zip -DestinationPath data/raw -Force
dvc repro
dvc dag
dvc metrics show
dvc status
```

To populate a new remote, create the folder with `New-Item -ItemType Directory -Force C:\dvc-remote` and run `dvc push`.

## TP1 scripts

```powershell
python src/data/load_data.py
python src/data/preprocess.py
python src/models/train.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

View the `recommender-baseline` experiment at http://127.0.0.1:5000. The ingestion script writes a preliminary CSV. Run preprocessing after ingestion to restore the genre column and temporal split.

## Baseline

The pipeline keeps one rating per user and movie, divides ratings by five and reserves the newest 20% for evaluation. Predictions use the movie's mean training rating, with 0.5 for unseen titles. RMSE is measured on the normalized scale.

Expected results for MovieLens 1M are 800,168 training rows, 200,041 test rows and an RMSE of 0.19388. See [the verification report](docs/tp2_verification.md) for the pipeline graph and metrics.

## Layout

See `ml_canvas.yaml` for the ML Canvas, `dvc.yaml` for the pipeline, `configs/config.yaml` for parameters.

## TP3: data validation and feature store

`dvc repro` validates the data and builds the features. Then, from the repository root:

    cd feature_repo
    feast apply
    feast materialize-incremental (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss")
    cd ..
    python tests/test_feast.py
    python src/serving/online_demo.py
