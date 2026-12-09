# GateMIX

**A multimodal model for protein mutation stability (ΔΔG) prediction**

GateMIX predicts the change in folding free energy caused by a single point mutation. It combines a frozen protein language model, a structure-aware evolutionary prior, and eight explicit physicochemical descriptors, then compresses them through a bidirectional GRU with a local mutation-site branch.

This repository releases **GateMIX-Prior (M4)**, the configuration with the best external accuracy and the most stable behaviour across seeds.

| External benchmark (S669, 669 mutations) | MAE ↓ | PCC ↑ | family macro MAE ↓ |
|---|---:|---:|---:|
| **GateMIX-Prior (M4)** | **0.9532** | **0.5616** | **1.1582** |
| C4P-GR (linear baseline) | 0.9550 | 0.5462 | 1.1986 |
| B07-paired (paired MLP baseline) | 0.9566 | 0.5444 | 1.2233 |
| GateMIX-Gate (M5, not released) | 0.9698 | 0.5550 | 1.1666 |

![S669 comparison](results/figures/s669_comparison.png)

---

## How it works

![Architecture](results/figures/architecture.png)

```
sequence ──► frozen ESM-2 (layer 33, 1280-d) ──► three BiGRU branches (wt / mut / diff)
                                                        │
mutation site ──► local slice ──► 256-d projection ◄─────┤
                                                        │
8 priors ──► mask ──► scaled ──────────────────────────►│
   (llr, rsa, ss_h, ss_e, ss_c, ΔV, ΔH, pLDDT)          │
                                                        ▼
                                          MLP head (1040 → 256 → 128 → 1)
```

- **Sequence representation.** Frozen ESM-2 layer-33 embeddings, 1280-d per residue, for wild type and mutant.
- **Local branch.** At the mutation site, the wild-type and mutant embeddings are sliced and combined (`mut-wt`, `mut*wt`), projected to 256-d. This lets the model see the site locally without a 3D network.
- **Structure-aware prior.** ProteinMPNN provides a log-likelihood ratio for the substitution under the folded backbone; it flips sign under a direction swap, so it carries directional information.
- **Physical descriptors.** RSA, three secondary-structure states, van der Waals volume change, hydropathy change and pLDDT. Each has a missing-value mask, so incomplete structures degrade gracefully.
- **Head.** The 1040-d concatenation goes through 256 → 128 → 1.

Only the head and the projection layers are trained: **4,204,545 parameters** on top of the frozen 650 M encoder (counted from the instantiated model, not estimated).

Full architecture details, including the gate variant that is *not* released, are in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Results

**S2450 (internal, five-fold, family-isolated)**

| MAE | PCC | SCC | projected MAE | family macro MAE |
|---:|---:|---:|---:|---:|
| 0.9535 | 0.5644 | 0.5731 | 0.9404 | 1.0585 |

**S669 — direct / reverse / total (the protocol used by DDGemb and by the S669 benchmark paper)**

| view | records | MAE | RMSE | PCC | SCC |
|---|---:|---:|---:|---:|---:|
| Direct | 669 | 0.9532 | 1.3739 | 0.5616 | 0.6124 |
| Reverse | 669 | 0.9578 | 1.3784 | 0.5640 | 0.6125 |
| **Total** | **1338** | **0.9555** | 1.3762 | **0.6953** | 0.7236 |

Reverse is a genuine second forward pass with wild type and mutant swapped (sequence, local slice, LLR and the sign-flipped priors), not a copy of the forward prediction with a minus sign. The 1338 total rows come from 669 experiments, so they are not independent samples; the total view is for comparability, the direct view is the one to quote for accuracy.

Antisymmetry on the same run: Anti-MAE 0.0871, `anti_ratio` 0.0534, corr(forward, reverse) −0.9934. `anti_ratio = Σ|p_forward + p_reverse| / Σ(|p_forward| + |p_reverse|)`; a small value means the two directions cancel, which a correlation alone does **not** show.

### Against published methods on S669

| method | Direct PCC | Total PCC | Direct MAE | Total MAE |
|---|---:|---:|---:|---:|
| PROSTATA | 0.49 | 0.65 | 1.00 | 1.00 |
| DDGemb | 0.53 | 0.68 | 0.99 | 0.99 |
| **GateMIX-Prior** | **0.5616** | **0.6953** | **0.9532** | **0.9555** |

Two caveats, both material. Published values are the two-decimal aggregates from the DDGemb paper (Table 2); no per-sample predictions were released, so this is a cross-paper comparison, not a paired test, and no significance claim is made. The benchmark data itself is the official DDGemb release — `data/tables/S669.tsv` columns 1–5 are byte-equal to it, and the FASTA hashes match (see `results/official_data_provenance.json`), so both models are scored on the same 669 mutations.

All numbers are in [results/m4_metrics.json](results/m4_metrics.json).

### On the external benchmark

**Prediction vs measurement.** Hexagons are mutation counts (log scale). The dashed line is the identity; the solid line is the least-squares fit of measured on predicted. The fit is close to identity (slope 1.02) but the predictions are compressed: predicted SD 0.90 against measured SD 1.63, which is where most of the MAE comes from.

![Predicted vs measured](results/figures/s669_pred_vs_true.png)

**Where the error sits.** The model is accurate on small effects and degrades on large ones: MAE 0.38 below 0.5 kcal/mol, 1.51 in the 2–4 bin and 3.74 above 4 kcal/mol (only 28 mutations). Large effects are both rarer and harder.

![Error by effect size](results/figures/s669_error_by_magnitude.png)

**Directional consistency.** Because ΔΔG(A→B) = −ΔΔG(B→A), a well-behaved model should map a forward prediction to its mirror. The cloud hugs the mirror line: `anti_ratio` 0.053 means the sum f+r retains only ~5 % of the total predicted magnitude. A correlation of −0.99 alone would not prove this — the residual is what matters.

![Directional consistency](results/figures/s669_antisymmetry.png)

**Residuals.** Mean residual +0.24 kcal/mol: the model under-predicts destabilisation slightly.

![Residuals](results/figures/s669_residuals.png)

The four evaluation panels are generated from `results/s669_predictions_m4.tsv` by `tools/make_figures.py`, which asserts that the recomputed MAE, PCC and SCC match the published JSON before writing anything; the architecture diagram comes from `tools/make_architecture.py`.

## Comparison with published methods

![Published comparison](results/figures/published_comparison.png)

Hatched bars are the values reported by the other methods; the solid bar is this repository. Everything is scored on the **same 669 mutations**: the S669 table here is byte-identical to the official DDGemb release (SHA256 match), with position, WT and MT agreeing on all 669 records and ΔΔG differing by 0.

| method | Direct PCC | Total PCC | Direct MAE | Total MAE |
|---|---:|---:|---:|---:|
| PROSTATA (reported) | 0.49 | 0.65 | 1.00 | 1.00 |
| DDGemb (reported) | 0.53 | 0.68 | 0.99 | 0.99 |
| **GateMIX-Prior** | **0.5616** | **0.6953** | **0.9532** | **0.9555** |

**What this is and is not.** The comparison is on identical inputs, but the published numbers are two-decimal aggregates and no per-sample predictions were released, so it is a cross-paper point-estimate comparison, not a paired test; no significance is claimed. The published values are quoted from Table 2 of the DDGemb paper and were not re-derived here.

The full module — protocol definition, the reason Total PCC exceeds Direct PCC, the verification checklist and the reproduction commands — is in [docs/COMPARISON.md](docs/COMPARISON.md).

## Quick start

```bash
pip install -r requirements.txt

# build the model and run a forward pass on random tensors (no data needed)
python tests/test_model.py
```

Training and evaluation:

```bash
# 1. prepare tables and splits (data/tables and data/splits are included)
python src/preprocess/build_master.py

# 2. extract ESM-2 embeddings (needs the weights; ~16 GB cache)
python src/features/build_esm_inputs.py
python src/features/extract_esm2.py

# 3. train GateMIX-Prior on fold 0 of the five-fold split
python src/train_stage5.py --model M4 --fold 0

# 4. evaluate on S669 (uses the shipped five-fold predictions; no ESM cache needed)
python tools/s669_evaluate_v2.py --model M4
```

Step 4 runs in a few seconds and reproduces the published Direct / Reverse / Total numbers from the 75 files in `results/s669/predictions/`: it checks that each model has exactly five fold files, that every fold covers the 669 records, and that the ensemble is well formed. Omit `--model` to evaluate all 15 configurations.

See [docs/TRAINING.md](docs/TRAINING.md) for the full pipeline and hardware notes.

## Data

| Included | Not included |
|---|---|
| `data/tables/` — S2450 and S669 feature tables (labels, LLR, mutation metadata) | raw PDB / AlphaFold structures |
| `data/splits/` — five-fold family-isolated assignments | ESM-2 embedding cache (~16 GB, regenerated by `src/features`) |
| `results/` — metrics and figures | trained checkpoints (train locally or request) |

Provenance and licensing of every table are in [docs/DATA.md](docs/DATA.md).

## Citation

If you use this model, cite the repository:

```bibtex
@software{gatemix2026,
  title  = {GateMIX: a multimodal model for protein mutation stability prediction},
  author = {Huang, Guanyu},
  year   = {2026},
  url    = {https://github.com/tommy2345-art/GateMIX}
}
```

## Licence

Code: MIT. Data tables and results: CC BY 4.0. See [LICENSE](LICENSE) and [LICENSE-DOCS](LICENSE-DOCS).

## Limitations

- **S669 informed the choice of M4**: 15 configurations were compared on it, so it is not an untouched test set and the numbers are optimistic for unseen proteins.
- One external benchmark only; external evaluation uses a single seed (42) with a five-fold ensemble.
- Predictions are compressed towards zero (predicted SD 0.90 vs measured 1.63); large destabilising effects are under-predicted.
- Trained and evaluated on mutation-level data; it does not model multi-point or epistatic effects.
- Prior features come from static structures; flexible loops and disorder are poorly described.
- The model is a research prototype; do not use it as the sole basis for engineering decisions.
