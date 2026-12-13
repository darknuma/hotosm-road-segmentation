# Final Zindi HOTOSM Road Segmentation Solution

## Architecture & Semi-Supervised Pipeline
1. **Stage-1 Teacher Ensemble (5 Models, 3 Spatial Folds):**
   - `MiT-B3` (Folds 0, 1 @ 512px) + `ConvNeXt-Small` (Folds 0, 1 @ 512px; Fold 2 @ 640px) with `Unet` decoder.
   - Trained with `RoadTopologyLoss` (`0.35` Weighted BCE `pos_weight=10.0` + `0.45` MicroSoftDice + `0.20` Soft-clDice).
2. **High-Agreement Test Pseudo-Labeling (`pseudo_test.csv`, 2,627 tiles):**
   - Selected from 8-way dihedral TTA teacher cache: 2,023 confident road tiles (`max_prob >= 0.85`, 5-model `std <= 0.11`) + 604 confident empty tiles (`max_prob <= 0.15`, `23.0%` empty balance).
   - Assigned `fold = -1` (train-only) so 3-fold OOF validation (`4,792` real tiles) remained 100% leak-free.
3. **Stage-2 Final Symmetric Ensemble (Exact 1/3 Weight Per Spatial Fold):**
   - Blend weights: `[['mitb3_pseudo_f0', 0.12666666666666668], ['conv_pseudo_f0', 0.11333333333333334], ['convbase_pseudo_f0', 0.09333333333333334], ['mitb3_pseudo_f1', 0.16666666666666666], ['conv_pseudo_f1', 0.16666666666666666], ['mitb3_pseudo_f2', 0.14666666666666667], ['conv_pseudo_f2', 0.13666666666666666], ['conv640_f2', 0.049999999999999996]]`
   - 4,792-tile leak-free OOF: `0.5406` (`slot2` base068) / `0.5415` (`slot3` OOF-tuned).

## Reproducing Final Submission CSVs
```bash
PYTHONPATH=src python scripts/reproduce_final_ensemble.py \
  --test-dir /path/to/test \
  --checkpoints-root /path/to/hotosm_outputs \
  --manifest artifacts/final_ensemble_manifest.json \
  --variant slot2 \
  --output-csv outputs/submission_slot2.csv
```
