# HOTOSM African Highway Segmentation Challenge — Starter Framework

End-to-end, reproducible baseline and local evaluation suite for the [Zindi HOTOSM African Highway Segmentation Challenge](https://zindi.world/competitions/hotosm-african-highway-segmentation).
![Road Extraction Comparison](assets/hero_visual.png)

## Project Layout

```text
hotosm-road-segmentation/
├── notebooks/colab_starter.ipynb      # Google Colab GPU starter notebook
├── scripts/
│   ├── eda_template.py                # Inspect CSV schema, image sizes, and region splits
│   └── validate_sub.py                # Strict Zindi submission validator
├── src/hotosm_roads/
│   ├── config.py                      # Config dataclasses, deterministic seeding, device picker
│   ├── dataset.py                     # PyTorch Dataset + domain-generalization augmentations
│   ├── losses.py                      # BCE + SoftDice + Soft-clDice topology loss
│   ├── metrics.py                     # Local 50% Buffered F1 + 30% APLS + 20% TOPO F1 scorer
│   ├── model.py                       # SMP backbones + D4 dihedral TTA + TinyUNet fallback
│   ├── wkt_utils.py                   # Mask <-> MULTILINESTRING WKT skeleton-graph vectorizer
│   ├── train.py                       # Region-aware CV training + OOF scoring
│   └── infer.py                       # Multi-fold ensembled inference + submission export
└── tests/                             # Unit & synthetic end-to-end smoke tests
```

## Compute Options: Colab vs. Kaggle vs. Your Mac

- **Google Colab (Free Tier)**: Usually allocates an **NVIDIA T4 (16 GB VRAM)** with ~4–12h session caps and requires unzipping images onto `/content/` (avoid reading thousands of tiles directly from Google Drive).
- **Kaggle Notebooks (Free Tier)**: Gives **30 hours/week** of **T4 x2** or **P100 (16 GB)** with no credit card required (compliant with Zindi's no-credit-card-trial rule) and persistent datasets (keep uploaded competition data **Private**!).
- **Local Mac (Apple M5, 24 GB Unified Memory)**: Supports PyTorch **MPS** acceleration. Great for EDA, metric verification, post-processing tuning, and training `512x512` models (`resnet34` / `convnext_tiny`) locally without session disconnects.

## Quickstart (Local Mac with `uv`)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
pytest -q
```

## Workflow Once You Download the Zindi Data

1. **Inspect the dataset** (check exact CSV filenames, column names, `metres_per_pixel`, and region/source columns):
   ```bash
   python scripts/eda_template.py --data-dir /path/to/data --train-csv Train.csv --test-csv Test.csv
   ```
2. **Train with GroupKFold** (critical because test imagery comes from unseen regions & sources):
   ```bash
   python -m hotosm_roads.train --data-dir /path/to/data --train-csv Train.csv --group-col <region_col> --fold 0
   ```
3. **Generate and validate `submission.csv`**:
   ```bash
   python -m hotosm_roads.infer --data-dir /path/to/data --test-csv Test.csv --checkpoints outputs/best_fold0.pt
   python scripts/validate_sub.py outputs/submission.csv --sample-csv /path/to/data/SampleSubmission.csv
   ```

## Why This Pipeline Targets All 3 Competition Metrics

- **Buffered Centreline F1 (50%)**: Targets are rasterized using each tile's `metres_per_pixel` so the model learns scale-consistent physical road widths around the 1 m buffer.
- **APLS (30%) & TOPO F1 (20%)**:
  - `RoadTopologyLoss` combines **Soft-clDice** with BCE + Dice so predictions preserve thin road connectivity instead of breaking at shadows/trees.
  - `mask_to_multilinestring_wkt` applies hysteresis thresholding, physical-radius morphological closing, 1px skeletonization, junction-aware polyline tracing, short spur pruning, and small-gap endpoint bridging before Douglas-Peucker simplification.
