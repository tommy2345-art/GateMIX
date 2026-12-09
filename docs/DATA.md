# Data

## What is included

| Path | Rows | Content | Origin |
|---|---:|---|---|
| `data/tables/S2450_5Fold_Features_LLR.tsv` | 2,450 | mutation, label, fold, LLR, mutation metadata | S2450 release accompanying the original study |
| `data/tables/S2450_5Fold_Strict.tsv` | 2,450 | cleaned table used for the five-fold protocol | same |
| `data/tables/S2450_5Fold_Strict_more.tsv` | 2,450 | table with the physical-prior columns | same |
| `data/tables/S669_Features_LLR.tsv` | 652 | external benchmark features | S669 release |
| `data/tables/S669_more.tsv` | 669 | external benchmark with priors | S669 release |
| `data/tables/S669.tsv` | 669 | external benchmark labels | S669 release |
| `data/splits/verified_folds.tsv` | 2,450 | fold + homologous-family assignment | this project |
| `data/splits/homology_groups.tsv` | 202 | family → representative sequence | this project |
| `data/splits/outer_fold_assignments.tsv` | 2,450 | full assignment with labels | this project |

## What is not included

- **Structures** (PDB / AlphaFold): rebuild from RCSB PDB and the AlphaFold DB.
- **ESM-2 embeddings**: ~16 GB of per-residue tensors. Regenerate with `src/features/build_esm_inputs.py` then `src/features/extract_esm2.py`.
- **ProteinMPNN LLR**: recompute with `src/preprocess/mpnn_batch.py` and `mpnn_llr.py` (the precomputed column is present in the tables above).

## Provenance

- **S2450** descends from ProTherm via the S2648 → S2450 cleaning used in the stability-prediction literature (proteins with >25 % identity to S669 removed).
- **S669** is a widely used external benchmark derived from ThermoMutDB; this release contains 669 records covering 652 unique mutations over 87 proteins and 79 homologous families.

The tables redistributed here are the author's own derived copies. They are provided for research reproducibility; the underlying databases keep their own terms. If you redistribute further, attribute the original databases (ProTherm, ThermoMutDB) and the S669 benchmark.

## Licence

- Feature tables and splits: CC BY 4.0.
- Code that consumes them: MIT.

## Integrity

`results/m4_metrics.json` records the metrics computed from these exact tables. If you rebuild the tables, expect small numeric differences from upstream database revisions; pin the copies in `data/tables/` if you need the published numbers exactly.
