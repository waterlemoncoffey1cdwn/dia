"""Centralized configuration for the DeepDiabetic project."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MANIFESTS_DIR = DATA_DIR / "manifests"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOGS_DIR = OUTPUTS_DIR / "logs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
DEMO_SAMPLES_DIR = PROJECT_ROOT / "demo_samples"
TESTS_DIR = PROJECT_ROOT / "tests"

REQUIRED_DIRS = [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MANIFESTS_DIR,
    SRC_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    LOGS_DIR,
    METRICS_DIR,
    DEMO_SAMPLES_DIR,
]

# Manifest & log file paths
MASTER_MANIFEST_PATH = MANIFESTS_DIR / "master.csv"
TRAIN_MANIFEST_PATH = MANIFESTS_DIR / "train.csv"
VAL_MANIFEST_PATH = MANIFESTS_DIR / "val.csv"
TEST_MANIFEST_PATH = MANIFESTS_DIR / "test.csv"

DATASET_SUMMARY_PATH = LOGS_DIR / "dataset_summary.csv"
PREPARE_DATA_LOG_PATH = LOGS_DIR / "prepare_data.log"
DR_DME_OVERLAP_LOG_PATH = LOGS_DIR / "dr_dme_overlap_excluded.csv"

# ---------------------------------------------------------------------------
# Reproducibility & Core Hyperparameters
# ---------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 224
IMG_CHANNELS = 3
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, IMG_CHANNELS)
BATCH_SIZE = 16

EPOCHS = 30
LEARNING_RATE = 1e-4
FINE_TUNE_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-5
DROPOUT_RATE = 0.3
EARLY_STOPPING_PATIENCE = 5
LR_REDUCE_FACTOR = 0.5
LR_REDUCE_PATIENCE = 2

# ---------------------------------------------------------------------------
# Classes & Label Mappings (Single-Label Softmax)
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "Normal",
    "DR",
    "DME",
    "Glaucoma",
    "Cataract",
    "AMD",
    "Hypertension",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Normalized folder/label aliases mapped to canonical CLASS_NAMES.
# Keys are matched after lowercasing and replacing spaces/hyphens with underscores.
LABEL_ALIASES = {
    # Normal / Healthy
    "normal": "Normal",
    "healthy": "Normal",
    "no_dr": "Normal",
    "nodr": "Normal",
    "0_normal": "Normal",
    "normal_fundus": "Normal",
    # Diabetic Retinopathy (DR)
    "dr": "DR",
    "diabetic_retinopathy": "DR",
    "retinopathy": "DR",
    "npdr": "DR",
    "pdr": "DR",
    "mild_dr": "DR",
    "moderate_dr": "DR",
    "severe_dr": "DR",
    "proliferative_dr": "DR",
    "mild": "DR",
    "moderate": "DR",
    "severe": "DR",
    "proliferate_dr": "DR",
    # Diabetic Macular Edema (DME)
    "dme": "DME",
    "diabetic_macular_edema": "DME",
    "macular_edema": "DME",
    "csme": "DME",
    # Glaucoma
    "glaucoma": "Glaucoma",
    # Cataract
    "cataract": "Cataract",
    "cataracts": "Cataract",
    # Age-related Macular Degeneration (AMD)
    "amd": "AMD",
    "armd": "AMD",
    "age_related_macular_degeneration": "AMD",
    "dry_amd": "AMD",
    "wet_amd": "AMD",
    # Hypertensive Retinopathy
    "hypertension": "Hypertension",
    "hypertensive": "Hypertension",
    "hypertensive_retinopathy": "Hypertension",
}

# Dataset-specific folder overrides (optional per source dataset directory name)
SOURCE_DATASET_FOLDER_MAPPINGS = {
    # Example overrides if a raw dataset uses non-standard subfolder names:
    # "aptos2019": {"0": "Normal", "1": "DR", "2": "DR", "3": "DR", "4": "DR"},
    # "messidor2": {"0": "Normal", "1": "DR", "2": "DR", "3": "DR", "4": "DR"},
}

# ---------------------------------------------------------------------------
# Data Manifest & Deduplication Settings
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

PHASH_SIZE = 8  # 8x8 -> 64-bit perceptual hash
PHASH_HAMMING_THRESHOLD = 4  # <= threshold considered near-duplicate

SUPPORTED_IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)

MANIFEST_COLUMNS = [
    "image_id",
    "original_image_id",
    "image_path",
    "label",
    "source_dataset",
    "patient_id",
    "eye",
    "split",
]

# ---------------------------------------------------------------------------
# Retinal Preprocessing Settings
# ---------------------------------------------------------------------------
PREPROCESS_MODES = ("raw_crop", "ben_graham_clahe")
DEFAULT_PREPROCESS_MODE = "ben_graham_clahe"
FOV_THRESHOLD = 10
BEN_GRAHAM_SIGMA = 10
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
PREPROCESSING_COMPARISON_PATH = FIGURES_DIR / "preprocessing_comparison.png"
