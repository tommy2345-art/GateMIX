# Training and evaluation

## Pipeline

| Step | Script | Produces |
|---|---|---|
| 1. master tables | `src/preprocess/build_master.py` | `data/processed/{s2450,s669}_master.tsv` |
| 2. family splits | `src/preprocess/audit_homology.py` | `data/splits/verified_folds.tsv` |
| 3. ESM-2 inputs | `src/features/build_esm_inputs.py` | FASTA + key order for the encoder |
| 4. ESM-2 embeddings | `src/features/extract_esm2.py` | `features/esm2/tensors/*.pt` (~16 GB) |
| 5. structure features | `src/preprocess/build_structures.py`, `extract_dssp.py` | RSA, SS, pLDDT |
| 6. LLR | `src/preprocess/mpnn_batch.py`, `mpnn_llr.py` | ProteinMPNN log-likelihood ratios |
| 7. train | `src/train_stage5.py --model M4 --fold {0..4}` | per-fold checkpoints, out-of-fold predictions |
| 8. evaluate | `tools/s669_evaluate_v2.py` | S669 ensemble metrics |

Steps 3-6 require external resources (ESM-2 weights, ProteinMPNN, PDB/AlphaFold structures) and are the expensive part; step 7 takes minutes per fold on a 6 GB GPU.

## Hyperparameters

| Parameter | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 5e-4 |
| Weight decay | 1e-4 |
| Batch size | 4 |
| Max epochs | 60 |
| Early stopping | patience 12 on inner-validation MAE |
| Target scaling | dG / 5.0 |
| Seed | 42 |
| Loss | 0.5 * [MSE(p_f, y) + MSE(p_r, -y)] + lambda * mean((p_f + p_r)^2) |
| Lambda schedule | min(0.2, 0.02 * epoch) |

## Fold protocol

- Outer split: five folds assigned by homologous family, so a family never straddles train and validation.
- Model selection uses an inner validation split carved from the outer training families; the outer fold is touched once, for prediction.
- S669 is evaluated once, averaging the five fold models with equal weight.

## Hardware

Reference run: RTX 3060 Laptop (6 GB), WSL2, Python 3.10, PyTorch 2.5.1 + CUDA 12.4. The ESM-2 encoder is run offline and frozen; only the 4,204,545-parameter head is trained.

## Reproducing the released numbers

```bash
python src/train_stage5.py --model M4 --fold 0   # ... folds 1-4
python tools/stage5_aggregate.py --model M4      # out-of-fold + S669 ensemble
```

`tools/` contains only the scripts needed for the released model; the wider audit toolbox lives in the companion archive repository.

## What moves the numbers

- The fold assignment (`data/splits/verified_folds.tsv`). Different family partitions shift MAE by about 0.02.
- The ESM-2 layer. Layer 33 is fixed here; other layers change both accuracy and calibration.
- The antisymmetry weight schedule. Removing it costs about 0.06 MAE on S669 but slightly lowers `anti_ratio`; the released model keeps it.
