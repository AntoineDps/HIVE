# source/config.py
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
SOURCE_DIR = ROOT / "source"
OUT_DIR = ROOT / "out"
INPUT_DIR = ROOT / "inputs"
PLOT_DIR = ROOT / "plot"
MODEL_DIR = SOURCE_DIR / "models"

# MLflow store of the surrogate identifications (tracking.mlflow): outside
# OneDrive (SQLite database + artifacts), one folder per project. Other
# machine / cluster: set the environment variable HIVE_MLFLOW_DIR.
MLFLOW_DIR = Path(
    os.environ.get(
        "HIVE_MLFLOW_DIR",
        r"C:\Users\antdu953\PhD\research\projects\mlflow_data\wec_modeling_benchmark",
    )
)
