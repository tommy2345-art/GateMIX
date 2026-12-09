#!/usr/bin/env python3
"""
audit_homology.py — stage 2.5 / 2.6 (v1.1, after external review).

Fixes over v1.0:
  * self-alignments are now really excluded (the old filter compared against the
    DataFrame.query *method* and therefore matched every row)
  * every hit carries query/ and target/-aligned fields, so qcov never sits next
    to a fold number belonging to the other protein
  * identity comes from the back-trace (qaln/taln), not from the rounded pident
  * the historical Strict_Fold and the official DDGemb CVFOLD are audited apart
  * "affected" is reported as mutations AND records (records = 2 x mutations)

Protocols (pre-registered, not tuned on results):
    P30           identity > 30 %, both coverages >= 0.40, evalue <= 1e-3
    P25           identity > 25 %, both coverages >= 0.40, evalue <= 1e-3
    P25-Fragment  identity > 25 %, either coverage >= 0.40, evalue <= 1e-3
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from preprocess.io_legacy import read_processed  # noqa: E402

RES = REPO / "results"
SPLITS = REPO / "data" / "splits"
EVALUE, ID_P30, ID_P25, COV = 1e-3, 30.0, 25.0, 0.40

RAW_COLS = ["query", "target", "pident", "nident", "alnlen", "qlen", "tlen",
            "qstart", "qend", "tstart", "tend", "qcov", "tcov", "evalue", "bits",
            "qaln", "taln", "cigar", "fident"]


class DSU:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main() -> int:
    SPLITS.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("STAGE 2.5 - homology audit (v1.1)")
    print("=" * 70)

    raw_path = RES / "stage2_homology_hits.raw.tsv"
    hits = pd.read_csv(raw_path, sep="\t", names=RAW_COLS, dtype={"qaln": str, "taln": str})
    for c in ("pident", "nident", "alnlen", "qlen", "tlen", "qstart", "qend",
              "tstart", "tend", "qcov", "tcov", "evalue", "bits", "fident"):
        hits[c] = pd.to_numeric(hits[c], errors="coerce")

    # ---- exact identity from the alignment strings ----
    def exact(row) -> float:
        q, t = row["qaln"], row["taln"]
        if not isinstance(q, str) or not isinstance(t, str) or len(q) != len(t) or not q:
            return row["pident"] / 100.0
        same = sum(1 for a, b in zip(q, t) if a == b and a != "-")
        return same / len(q)

    hits["identity_exact"] = hits.apply(exact, axis=1)
    hits["identity_from_pident"] = hits.pident / 100.0
    max_dev = float((hits.identity_exact - hits.identity_from_pident).abs().max())
    n_nident_real = int((hits.nident > 0).sum())
    print(f"hits                : {len(hits)}")
    print(f"nident available    : {n_nident_real} rows (backtrace enabled)")
    print(f"max |exact - pident/100| : {max_dev:.6f}")

    # ---- self-alignment removal (this is the v1.0 bug) ----
    n_self = int((hits["query"] == hits["target"]).sum())
    hits = hits[hits["query"] != hits["target"]].copy()
    print(f"self-alignments removed  : {n_self}")

    hits["pair"] = [tuple(sorted((q, t))) for q, t in zip(hits["query"], hits["target"])]
    hits = hits.sort_values("bits", ascending=False).drop_duplicates("pair")
    n_pairs = len(hits)

    hits["identity"] = hits.identity_exact
    hits["pass_p30"] = ((hits.identity > 0.30) & (hits.qcov >= COV) &
                        (hits.tcov >= COV) & (hits.evalue <= EVALUE))
    hits["pass_p25"] = ((hits.identity > 0.25) & (hits.qcov >= COV) &
                        (hits.tcov >= COV) & (hits.evalue <= EVALUE))
    hits["pass_fragment"] = ((hits.identity > 0.25) &
                             ((hits.qcov >= COV) | (hits.tcov >= COV)) &
                             (hits.evalue <= EVALUE))
    hits["ds_a"] = [p[0].split(":")[0] for p in hits["pair"]]
    hits["ds_b"] = [p[1].split(":")[0] for p in hits["pair"]]
    hits["kind"] = np.where(hits.ds_a == hits.ds_b, "within_" + hits.ds_a, "cross")

    print(f"unordered cross-protein pairs : {n_pairs}")
    print(f"  P30 {int(hits.pass_p30.sum())}   P25 {int(hits.pass_p25.sum())}   "
          f"P25-Frag {int(hits.pass_fragment.sum())}")

    # ---- protein bookkeeping ----
    m2450 = read_processed(REPO / "data" / "processed" / "s2450_sequence_verified.tsv")
    m669 = read_processed(REPO / "data" / "processed" / "s669_sequence_verified.tsv")
    allm = pd.concat([m2450, m669], ignore_index=True)
    allm["ref_id"] = allm.dataset.astype(str) + ":" + allm.canonical_protein_id.astype(str)
    fwd = allm[allm.direction.astype(str).str.lower().str.startswith("for")]

    mut_count = fwd.groupby("ref_id").mutation_id.nunique().to_dict()
    strict_fold = (allm.dropna(subset=["legacy_fold"]).groupby("ref_id")
                   .legacy_fold.agg(lambda s: int(s.iloc[0])).to_dict())
    cvfold = (allm.dropna(subset=["cvfold"]).groupby("ref_id")
              .cvfold.agg(lambda s: int(s.iloc[0])).to_dict())
    ds_of = allm.groupby("ref_id").dataset.first().to_dict()
    pos_of = fwd.groupby("ref_id").sequence_position.apply(set).to_dict()

    # ---- annotate with query/target aligned fields ----
    hits["query_fold_official"] = hits["query"].map(cvfold)
    hits["target_fold_official"] = hits["target"].map(cvfold)
    hits["query_fold_legacy"] = hits["query"].map(strict_fold)
    hits["target_fold_legacy"] = hits["target"].map(strict_fold)
    hits["query_mut_count"] = hits["query"].map(mut_count)
    hits["target_mut_count"] = hits["target"].map(mut_count)
    hits["protein_a"] = [p[0] for p in hits["pair"]]
    hits["protein_b"] = [p[1] for p in hits["pair"]]
    hits["a_fold_legacy"] = hits["protein_a"].map(strict_fold)
    hits["b_fold_legacy"] = hits["protein_b"].map(strict_fold)
    hits["same_fold_legacy"] = hits.a_fold_legacy == hits.b_fold_legacy
    hits["same_fold_official"] = (hits["protein_a"].map(cvfold) ==
                                  hits["protein_b"].map(cvfold))
    hits.to_csv(RES / "stage2_homology_hits.tsv", sep="\t", index=False)

    # ---- three-protocol / three-split audit ----
    tr = hits[hits.kind == "within_S2450"].copy()
    tr.to_csv(RES / "stage2_train_homology.tsv", sep="\t", index=False)

    def split_audit(df: pd.DataFrame, col: str) -> dict:
        sub = df[df.pass_p25]
        return {"pairs": int(len(sub)), "cross_fold": int((~sub[col]).sum())}

    legacy_a = split_audit(tr, "same_fold_legacy")
    official_a = split_audit(tr, "same_fold_official")
    cross_legacy = tr[tr.pass_p25 & ~tr.same_fold_legacy]
    cross_official = tr[tr.pass_p25 & ~tr.same_fold_official]
    affected_prot = set(cross_legacy.protein_a) | set(cross_legacy.protein_b)
    affected_mut = int(sum(mut_count.get(p, 0) for p in affected_prot))
    affected_rec = affected_mut * 2

    print(f"\nS2450 internal cross-protein pairs : {len(tr)}")
    print(f"  P25                              : {legacy_a['pairs']}")
    print(f"    cross-fold under legacy Strict_Fold : {legacy_a['cross_fold']}")
    print(f"    cross-fold under official CVFOLD    : {official_a['cross_fold']}")
    print(f"  affected proteins {len(affected_prot)}  mutations {affected_mut}  "
          f"records {affected_rec} ({affected_rec/4900*100:.2f}% of 4900)")

    # ---- external + fragment ----
    ext = hits[hits.kind == "cross"].copy()
    extc = ext[ext.pass_p25 | ext.pass_p30 | ext.pass_fragment]
    extc.to_csv(RES / "stage2_external_conflicts.tsv", sep="\t", index=False)

    frag_rows = []
    for _, r in hits[hits.pass_fragment & ~hits.pass_p25].iterrows():
        for prot, s, e in ((r["query"], r.qstart, r.qend), (r["target"], r.tstart, r.tend)):
            inside = sorted(p for p in pos_of.get(prot, set()) if s <= p <= e)
            if inside:
                frag_rows.append({"protein": prot,
                                  "partner": r["target"] if prot == r["query"] else r["query"],
                                  "identity": round(float(r.identity), 4),
                                  "qcov": r.qcov, "tcov": r.tcov, "evalue": r.evalue,
                                  "aln_start": int(s), "aln_end": int(e),
                                  "mutations_inside_alignment": len(inside),
                                  "example_positions": ";".join(map(str, inside[:5]))})
    pd.DataFrame(frag_rows).to_csv(RES / "stage2_fragment_risks.tsv", sep="\t", index=False)

    print(f"\nS2450 x S669 cross pairs : {len(ext)}   flagged {len(extc)} "
          f"(P30 {int(ext.pass_p30.sum())}, P25 {int(ext.pass_p25.sum())}, "
          f"frag {int(ext.pass_fragment.sum())})")
    print(f"fragment hits covering a mutation : {len(frag_rows)}")

    # ---- components + folds ----
    dsu = DSU()
    for p in hits[hits.pass_p25]["pair"]:
        dsu.union(p[0], p[1])
    by_seq = defaultdict(list)
    for rid, seq in zip(allm.ref_id, allm.reference_sequence_sha256):
        if isinstance(seq, str) and seq:
            by_seq[seq].append(rid)
    for rids in by_seq.values():
        for a in rids[1:]:
            dsu.union(rids[0], a)
    for rid in allm.ref_id.unique():
        dsu.find(rid)

    groups: dict[str, list[str]] = defaultdict(list)
    for rid in allm.ref_id.unique():
        groups[dsu.find(rid)].append(rid)
    gid = {root: f"HG{i:04d}" for i, root in enumerate(sorted(groups), start=1)}

    grow = [{"homology_group_id": gid[root], "reference_sequence_id": rid,
             "dataset": ds_of.get(rid, ""), "n_forward_mutations": mut_count.get(rid, 0),
             "legacy_fold": strict_fold.get(rid, -1), "official_cvfold": cvfold.get(rid, -1),
             "group_size": len(members)}
            for root, members in groups.items() for rid in sorted(members)]
    gdf = pd.DataFrame(grow).sort_values(["homology_group_id", "reference_sequence_id"])
    gdf.to_csv(SPLITS / "homology_groups.tsv", sep="\t", index=False)

    train_groups = (gdf[gdf.dataset == "S2450"].groupby("homology_group_id")
                    .agg(n_mut=("n_forward_mutations", "sum")))
    loads = [0] * 5
    assign: dict[str, int] = {}
    for g, row in sorted(train_groups.iterrows(), key=lambda kv: (-kv[1].n_mut, kv[0])):
        f = min(range(5), key=lambda i: (loads[i], i))
        assign[g] = f
        loads[f] += int(row.n_mut)
    gdf["verified_fold"] = gdf.homology_group_id.map(assign).astype("Int64")

    biggest = train_groups.n_mut.idxmax()
    big_prot = gdf[(gdf.homology_group_id == biggest)].nlargest(1, "n_forward_mutations")
    print(f"\nhomology groups : {len(groups)}  (S2450 only: "
          f"{gdf[gdf.dataset == 'S2450'].homology_group_id.nunique()})")
    print(f"largest family  : {biggest} with {int(train_groups.loc[biggest,'n_mut'])} mutations"
          f" ({big_prot.reference_sequence_id.iloc[0]}) -> fold "
          f"{int(assign[biggest])}, ~{train_groups.loc[biggest,'n_mut']/490*100:.1f}% of that fold")

    conflict_train = set(extc[extc.pass_p25 | extc.pass_p30][["query", "target"]].stack())
    conflict_train = {p for p in conflict_train if p.startswith("S2450")}
    elig = gdf[gdf.dataset == "S2450"].copy()
    elig["conflicts_with_test"] = elig.reference_sequence_id.isin(conflict_train)
    elig["external_eligible"] = ~elig.conflicts_with_test
    elig["exclusion_reason"] = np.where(elig.conflicts_with_test,
                                        "P25/P30 conflict with an S669 protein", "")
    elig[["reference_sequence_id", "homology_group_id", "verified_fold",
          "conflicts_with_test", "external_eligible", "exclusion_reason"]] \
        .to_csv(SPLITS / "external_eligibility.tsv", sep="\t", index=False)

    gmap = gdf.set_index("reference_sequence_id")
    vf = allm[["sample_id", "dataset", "ref_id", "direction", "legacy_fold"]].copy()
    vf["reference_sequence_id"] = vf.ref_id
    vf["reference_sequence_hash"] = allm.reference_sequence_sha256
    vf["homology_group_id"] = vf.ref_id.map(gmap.homology_group_id)
    vf["verified_fold"] = vf.ref_id.map(gmap.verified_fold).astype("Int64")
    vf.loc[vf.dataset == "S669", "verified_fold"] = pd.NA
    vf["split_protocol"] = "verified_p25"
    vf["external_eligible"] = np.where(
        vf.dataset == "S669", True,
        vf.ref_id.map(elig.set_index("reference_sequence_id").external_eligible))
    vf["exclusion_reason"] = np.where(
        vf.dataset == "S669", "",
        vf.ref_id.map(elig.set_index("reference_sequence_id").exclusion_reason))
    vf = vf.drop(columns=["ref_id"])
    vf.to_csv(SPLITS / "verified_folds.tsv", sep="\t", index=False)

    fold_sum = (vf[vf.dataset == "S2450"].groupby("verified_fold", dropna=False)
                .agg(n_records=("sample_id", "size"),
                     n_proteins=("reference_sequence_id", "nunique"),
                     n_groups=("homology_group_id", "nunique")).reset_index())
    fold_sum.to_csv(SPLITS / "fold_summary.tsv", sep="\t", index=False)

    audit = {
        "protocols": {"P30": "identity>30 & both cov>=0.40 & e<=1e-3",
                      "P25": "identity>25 & both cov>=0.40 & e<=1e-3",
                      "P25-Fragment": "identity>25 & either cov>=0.40 & e<=1e-3"},
        "identity_source": "alignment backtrace (qaln/taln), max deviation from "
                           f"pident/100 = {max_dev:.6f}",
        "self_alignments_removed": n_self,
        "cross_protein_pairs": int(n_pairs),
        "pass_p30": int(hits.pass_p30.sum()),
        "pass_p25": int(hits.pass_p25.sum()),
        "pass_fragment": int(hits.pass_fragment.sum()),
        "train_pairs": int(len(tr)),
        "train_p25": legacy_a["pairs"],
        "train_p25_cross_legacy_strict": legacy_a["cross_fold"],
        "train_p25_cross_official_cvfold": official_a["cross_fold"],
        "affected_proteins": len(affected_prot),
        "affected_mutations": affected_mut,
        "affected_records": affected_rec,
        "affected_record_share": round(affected_rec / 4900, 4),
        "external_p30": int(ext.pass_p30.sum()),
        "external_p25": int(ext.pass_p25.sum()),
        "external_fragment": int(ext.pass_fragment.sum()),
        "fragment_sites_covering_mutation": len(frag_rows),
        "homology_groups": int(len(groups)),
        "homology_groups_s2450": int(gdf[gdf.dataset == "S2450"].homology_group_id.nunique()),
        "largest_family": biggest,
        "largest_family_mutations": int(train_groups.loc[biggest, "n_mut"]),
        "fold_loads": {int(k): int(v) for k, v in zip(fold_sum.verified_fold, fold_sum.n_records)
                       if pd.notna(k)},
        "generated": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    (RES / "stage2_fold_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (SPLITS / "split_manifest.json").write_text(json.dumps({
        "generated": audit["generated"],
        "protocol": "verified_p25",
        "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (SPLITS / "homology_groups.tsv", SPLITS / "verified_folds.tsv",
                              SPLITS / "external_eligibility.tsv",
                              SPLITS / "fold_summary.tsv")},
    }, indent=2), encoding="utf-8")

    print("\n" + json.dumps({k: v for k, v in audit.items()
                             if k not in ("protocols", "identity_source", "generated")},
                            indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
