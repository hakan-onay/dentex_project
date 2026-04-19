from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "dentex" / "7812323"

TRAIN_DIR = RAW_DIR / "training-data"
VAL_DIR = RAW_DIR / "validation-data"

TRAIN_QUADRANT_DIR = TRAIN_DIR / "quadrant"
TRAIN_QE_DIR = TRAIN_DIR / "quadrant-enumeration"
TRAIN_QED_DIR = TRAIN_DIR / "quadrant-enumeration-disease"
TRAIN_UNLABELLED_DIR = TRAIN_DIR / "unlabelled"

VAL_QED_DIR = VAL_DIR / "quadrant-enumeration-disease"

TRAIN_QUADRANT_XRAYS = TRAIN_QUADRANT_DIR / "xrays"
TRAIN_QE_XRAYS = TRAIN_QE_DIR / "xrays"
TRAIN_QED_XRAYS = TRAIN_QED_DIR / "xrays"
TRAIN_UNLABELLED_XRAYS = TRAIN_UNLABELLED_DIR / "xrays"
VAL_QED_XRAYS = VAL_QED_DIR / "xrays"

TRAIN_QUADRANT_JSON = TRAIN_QUADRANT_DIR / "train-quadrant.json"
TRAIN_QE_JSON = TRAIN_QE_DIR / "train-quadrant-enumeration.json"
TRAIN_QED_JSON = TRAIN_QED_DIR / "train-quadrant-enumeration-disease.json"

INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOGS_DIR = OUTPUTS_DIR / "logs"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINTS_SSL_DIR = CHECKPOINTS_DIR / "ssl"
CHECKPOINTS_DETECTION_DIR = CHECKPOINTS_DIR / "detection"

for folder in [
    INTERIM_DIR,
    PROCESSED_DIR,
    SPLITS_DIR,
    OUTPUTS_DIR,
    FIGURES_DIR,
    LOGS_DIR,
    CHECKPOINTS_DIR,
    CHECKPOINTS_SSL_DIR,
    CHECKPOINTS_DETECTION_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)