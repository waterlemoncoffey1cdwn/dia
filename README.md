# DeepDiabetic

DeepDiabetic is a multi-class retinal fundus image classification project targeting diabetic and related ocular pathologies (`Normal`, `DR`, `DME`, `Glaucoma`, `Cataract`, `AMD`, `Hypertension`) with leak-free dataset unification, deterministic retinal preprocessing, multi-architecture training/evaluation, Grad-CAM explainability, and an interactive Streamlit screening demo.

> **Disclaimer:** This project is for **research and educational screening demonstration only**. It is **not** a medical device or a substitute for clinical diagnosis.

## Directory Structure

```text
c:\dia\
├── app.py              # Streamlit interactive demo application
├── data/
│   ├── raw/            # Original immutable datasets (never modified)
│   ├── processed/      # Preprocessed image caches / tensors
│   └── manifests/      # Leak-free master, train, val, and test CSV manifests
├── src/
│   ├── config.py       # Centralized paths, classes, and hyperparameters
│   ├── prepare_data.py # Dataset unification, DR/DME separation, pHash dedup, splitting
│   ├── preprocess.py   # Retinal FOV crop, Ben Graham normalization, green-channel CLAHE, tf.data
│   ├── models.py       # EfficientNetB0, VGG16, and ResNet152V2 builders + Grad-CAM helpers
│   ├── train.py        # Two-stage training pipeline (warmup + fine-tuning)
│   ├── evaluate.py     # Test metrics, latency profiling, confusion matrices, and plots
│   └── gradcam.py      # Final-conv-layer Grad-CAM heatmaps and summary grids
├── tests/
│   ├── test_manifests.py
│   ├── test_preprocess.py
│   └── test_models_and_gradcam.py
├── models/             # Saved `.keras` checkpoints
├── outputs/
│   ├── figures/        # Preprocessing comparisons, curves, confusion matrices, Grad-CAM grids
│   ├── logs/           # Dataset summaries and per-epoch training histories
│   └── metrics/        # Model comparison and per-class evaluation CSVs
├── demo_samples/       # Sample fundus images (`.jpg`, `.jpeg`, `.png`) for the demo app
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Verify configuration:

```bash
python -c "import src.config; print(src.config.CLASS_NAMES)"
```

## Data Manifest Pipeline

Place raw datasets inside `data/raw/<dataset_name>/` (folder-per-class and/or CSV-annotated datasets), then run:

```bash
python -m src.prepare_data
```

This generates:
- `data/manifests/master.csv`
- `data/manifests/train.csv`
- `data/manifests/val.csv`
- `data/manifests/test.csv`
- `outputs/logs/dataset_summary.csv`

Verify manifest integrity with:

```bash
pytest tests/test_manifests.py
```

## Training & Evaluation

Train a model (two-stage warmup + fine-tuning):

```bash
python src/train.py --arch efficientnetb0 --loss weighted_ce
```

Run a quick 1-epoch dry run:

```bash
python src/train.py --arch efficientnetb0 --dry_run
```

Evaluate trained checkpoints on the test manifest (metrics, confusion matrices, training curves, Grad-CAM grid):

```bash
python src/evaluate.py --arch efficientnetb0
```

## Populating `demo_samples/` & Launching the Streamlit Demo App

1. **Populate `demo_samples/` (optional quick-select samples):**
   Copy held-out test fundus images (`.jpg`, `.jpeg`, or `.png`) into `demo_samples/`. Naming files with the class name (e.g. `normal_sample.jpg`, `dr_sample.png`, `dme_sample.jpg`, `glaucoma_sample.png`, `cataract_sample.jpg`, `amd_sample.png`, `hypertension_sample.jpg`) or placing them in class-named subfolders lets the sidebar quick-select picker display one sample per class.
2. **Verify a trained checkpoint exists in `models/`** (e.g. `models/efficientnetb0_best.keras`).
3. **Launch the 3-tab web app** (`Predict`, `Model Comparison`, `About & Preprocessing`) from the project root:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.
