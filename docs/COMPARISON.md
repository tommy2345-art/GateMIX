# Comparison with published methods

This module compares GateMIX-Prior with methods reported on the same benchmark. It is written to be checkable: every number below is either recomputed from files in this repository or quoted from a named table, and the two are never mixed without a label.

## 1. What is being compared, and on what data

All methods are scored on **S669**, the external benchmark introduced by Pancotti et al. (2022) and used by DDGemb.

| Item | Value |
|---|---|
| Records | 669 |
| Unique mutations | 652 (17 records repeat a mutation) |
| Proteins | 87 |
| Homologous families | 79 |

The files used here are the **official DDGemb release**, not a re-derived copy:

| File | SHA256 | Status |
|---|---|---|
| `S669.tsv` | `a992842b…` | byte-identical |
| `S2450.tsv` | `1dfc63c6…` | byte-identical |
| `S669.fasta` | — | byte-identical, 87 sequences |
| `S2450.fasta` | — | byte-identical, 115 sequences |

Field-level alignment over all 669 records: position, wild type and mutant match **1.0000**; experimental ΔΔG maximum absolute difference **0.0**. Nineteen official identifiers carry a `WT<pos><mut>` suffix in the `PDB` column, which is the only string-level difference. Full record: [`results/official_data_provenance.json`](../results/official_data_provenance.json).

## 2. The protocol

![Protocol](../results/figures/benchmark_protocol.png)

- **Direct** — the 669 experimental records, predicted WT → MT.
- **Reverse** — the same models run again with WT and MT swapped, scored against the negated label. This is a real second forward pass: sequence, local slice, LLR and the sign-flipped priors all change.
- **Total** — direct and reverse predictions concatenated, scored against `[y, −y]`.

The 1338 total rows come from 669 experiments. They are **not** independent samples, and any interval computed on them must keep the pairs together (family-clustered bootstrap in this project).

## 3. Results

| Method | Source | Direct PCC | Total PCC | Direct MAE | Total MAE |
|---|---|---:|---:|---:|---:|
| PROSTATA | reported (2 dp) | 0.49 | 0.65 | 1.00 | 1.00 |
| DDGemb | reported (2 dp) | 0.53 | 0.68 | 0.99 | 0.99 |
| **GateMIX-Prior** | this repo (4 dp) | **0.5616** | **0.6953** | **0.9532** | **0.9555** |

![Comparison](../results/figures/published_comparison.png)

GateMIX reverse: PCC 0.5640, MAE 0.9578 (DDGemb reports 0.52 / 0.99; PROSTATA does not report a reverse value in the source table).

## 4. Why Total PCC is higher than Direct PCC

This is a property of the protocol, not evidence that individual predictions improve. Take three mutations whose predictions are anti-correlated with the measurements only because of a mean shift:

| Mutation | measured | predicted |
|---|---:|---:|
| forward 1 | −3 | −2 |
| forward 2 | −2 | −3 |
| forward 3 | −1 | −2 |
| **Direct PCC (n = 3)** | | **0.00** |
| reverse rows (same models, swapped) | +3, +2, +1 | +2, +3, +2 |
| **Total PCC (n = 6)** | | **0.91** |

Direct MAE = Total MAE = 1.00: the errors are unchanged, only the correlation moves. The reverse rows are exact mirrors, so the concatenated distribution is symmetric about zero and the sign information dominates the variance.

(Two points are not enough to make this point: any two distinct points have |PCC| = 1. That is why three rows are used here.)

The lesson: report Direct and Total together, never Total alone.

## 5. What the comparison supports — and what it does not

| Claim | Status |
|---|---|
| Both methods are scored on the same 669 mutations | **Supported** (hash-verified) |
| GateMIX point estimates are higher than the reported DDGemb values on Direct and Total | **Supported as a point-estimate comparison** |
| GateMIX is statistically better than DDGemb | **Not supported** — no per-sample predictions from DDGemb, so no paired test |
| The difference is due to architecture rather than preprocessing, training data or implementation | **Not supported** — those factors are not isolated here |

The published values are two-decimal aggregates. With 669 records, a difference of 0.03 in PCC is well inside what sampling noise can produce; without paired predictions no interval can be attached, so none is claimed.

## 6. Verification status

| Check | Done | How |
|---|---|---|
| Benchmark files identical to the official release | ✅ | SHA256 of four files |
| Field-level alignment of the 669 records | ✅ | position / WT / MT / ΔΔG |
| GateMIX metrics recomputed from per-sample predictions | ✅ | `tools/make_figures.py` asserts against `results/m4_metrics.json` |
| Published values re-derived in this repository | ❌ | quoted from Table 2 of Savojardo et al. (2025) |
| Paired test against DDGemb | ❌ | requires their per-sample predictions |

## 7. Reproduce this page

```bash
python tools/build_s669_table.py --predictions <s669_predictions_v2.tsv>
python tools/make_figures.py            # asserts direct/total metrics
python tools/make_comparison_figures.py # redraws both figures from the JSON
```

The reported values live in [`results/published_comparison.json`](../results/published_comparison.json) with their source string, so the figure cannot drift from the text.

## 8. References

1. Pancotti C, Benevenuta S, Birolo G, et al. Predicting protein stability changes upon single-point mutation: a thorough comparison of the available tools on a new mutation database. *Briefings in Bioinformatics*, 2022, 23(2): bbab555.
2. Savojardo C, Manfredi M, Martelli P L, Casadio R. DDGemb: predicting protein stability change upon single- and multi-point variations with embeddings and deep learning. *Bioinformatics*, 2025, 41(1): btaf019.
3. DDGemb dataset page: <https://ddgemb.biocomp.unibo.it/datasets/> (accessed 2026-12-09).

---

## 中文摘要

本模块把 GateMIX 与文献报告值放在同一基准上比较，并明确区分"已核验"与"仅引用"。

- **同一基准**：本项目的 S669 / S2450 与 DDGemb 官方发布**逐字节一致**（SHA256 相同），669 条记录的位置、WT、MT 完全对齐，ΔΔG 最大差 0。
- **同一协议**：Direct（669 条实验记录）、Reverse（交换 WT/MT 再推理，669 条）、Total（1338 条拼接）。1338 不是独立样本。
- **点估计更好**：Direct PCC 0.5616 对 0.53，Total PCC 0.6953 对 0.68，MAE 0.9532/0.9555 对 0.99。
- **不作显著性声明**：文献只发布两位小数汇总值，没有逐样本预测，无法做配对检验；差异是否超出抽样噪声，目前不能判断。
- **未独立核验**：文献数值按原文 Table 2 引用，本仓库未重新推导。

一句话：**同数据、同协议、点估计更优；但这是跨论文比较，不是统计检验。**

