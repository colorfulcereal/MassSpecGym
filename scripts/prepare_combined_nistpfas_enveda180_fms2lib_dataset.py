"""
Merges FMS2Lib (Yang et al., ChemRxiv 10.26434/chemrxiv.15010212/v1,
github.com/huiUofT/FMS2Lib) into combined_nistpfas_enveda180_with_fold_MH_only.tsv
(the existing 800,104-spectrum / 177,444-molecule training set), tagging every
row's origin and respecting molecule-level fold assignment to avoid leakage:

- Molecules FMS2Lib shares with the existing set (by 14-char InChIKey
  connectivity layer, same matching convention used in the FMS2Lib EDA) keep
  their EXISTING fold -- their FMS2Lib spectra are appended as extra
  replicates, not resplit.
- Molecules FMS2Lib adds that are genuinely new get a FRESH Murcko Histogram
  Split (https://dreams-docs.readthedocs.io/en/latest/tutorials/murcko_hist_split.html),
  transcribed verbatim from scripts/prepare_combined_nistpfas_enveda180_dataset.py's
  assign_folds(), run only on this new pool -- same precedent as that script
  running a fresh split only on Enveda-180's then-new molecules while
  preserving NIST-PFAS's original fold.

Every row gets a new `source_dataset` column: "pre_fms2lib" for everything
already in the input file, "fms2lib" for newly added rows.

Known placeholder: FMS2Lib's own MGF has no collision-energy field (per its
docs/DATA_AND_MODELS.md, "Interpretation and scope"); we write 30.0 as a
placeholder, matching FMS2Lib's own convention. Confirmed NOT read by
scripts/train_PFAS_multihead_model.py's MultiHeadPFASDataset (no
collision_energy/StandardMeta usage there), so this is inert for the
intended retraining, but flagged here for any other consumer of this file.

Usage:
    python scripts/prepare_combined_nistpfas_enveda180_fms2lib_dataset.py \\
        --existing-tsv ~/Downloads/DreaMS-PFAS-Paper/combined_nistpfas_enveda180_with_fold_MH_only.tsv \\
        --fms2lib-mgf <path>/FMS2Lib/data/FMS2Lib/FMS2Lib.mgf \\
        --output combined_nistpfas_enveda180_fms2lib_with_fold_MH_only.tsv \\
        --val-mols-frac 0.15
"""
import argparse
from collections import defaultdict

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from dreams.algorithms.murcko_hist.murcko_hist import murcko_hist, are_sub_hists

from massspecgym.data.transforms import MolToPFASVector, MolToIsolatedCF2Vector, MolToIsolatedCF3Vector

TARGET_COLUMNS = [
    "Unnamed: 0.1", "Unnamed: 0", "identifier", "mzs", "intensities", "smiles",
    "inchikey", "formula", "precursor_formula", "parent_mass", "precursor_mz",
    "adduct", "instrument_type", "collision_energy", "fold",
    "simulation_challenge", "name", "is_PFAS",
    "ion_mode_true", "has_chain_pfas", "has_isolated_cf2", "has_isolated_cf3",
    "source_dataset",
]

FMS2LIB_COLLISION_ENERGY_PLACEHOLDER = 30.0


def parse_mgf_full(path):
    """Like analyze_fms2lib.parse_mgf but keeps the actual peak mz/intensity
    values (needed to write mzs/intensities columns), not just a peak count."""
    records = []
    cur = {}
    mzs, intens = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                cur = {}
                mzs, intens = [], []
            elif line == "END IONS":
                cur["mzs"] = mzs
                cur["intensities"] = intens
                records.append(cur)
            elif "=" in line and line.split("=")[0].isupper():
                k, _, v = line.partition("=")
                cur[k] = v
            else:
                parts = line.split()
                if len(parts) == 2:
                    mzs.append(parts[0])
                    intens.append(parts[1])
    return pd.DataFrame(records)


def assign_folds(mol_info: dict, val_mols_frac: float = 0.15) -> dict:
    """Verbatim copy of prepare_combined_nistpfas_enveda180_dataset.py's
    assign_folds() -- see that file's docstring for the full algorithm
    description. mol_info: inchikey14 -> {"smiles": str}. Returns
    inchikey14 -> "train" | "val"."""
    inchikeys = list(mol_info.keys())
    n = len(inchikeys)
    print(f"[assign_folds] Computing Murcko histograms for {n} molecules...")

    hist_by_ik = {}
    n_errors = 0
    for i, ik in enumerate(inchikeys):
        if i % 10000 == 0:
            print(f"  ... {i}/{n}")
        smiles = mol_info[ik]["smiles"]
        h = {}
        try:
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is not None:
                h = murcko_hist(mol)
        except Exception:
            n_errors += 1
        hist_by_ik[ik] = h
    if n_errors:
        print(f"[assign_folds] {n_errors} molecules failed Murcko histogram computation (treated as empty histogram)")

    groups = defaultdict(list)
    for ik in inchikeys:
        groups[str(hist_by_ik[ik])].append(ik)
    group_list = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    group_hist = {hs: hist_by_ik[iks[0]] for hs, iks in group_list}
    n_groups = len(group_list)
    print(f"[assign_folds] {n} molecules -> {n_groups} distinct Murcko histograms")

    median_i = n_groups // 2
    cum_val_mols = 0
    val_idx, train_idx = [], []

    for i in range(median_i, -1, -1):
        current_hist = group_hist[group_list[i][0]]
        is_val_subhist = any(
            are_sub_hists(current_hist, group_hist[group_list[j][0]], k=3, d=4)
            for j in val_idx
        )
        if is_val_subhist:
            train_idx.append(i)
        else:
            if cum_val_mols / n <= val_mols_frac:
                cum_val_mols += len(group_list[i][1])
                val_idx.append(i)
            else:
                train_idx.append(i)

    train_idx.extend(range(median_i + 1, n_groups))
    assert len(train_idx) + len(val_idx) == n_groups

    fold_map = {}
    for i in val_idx:
        for ik in group_list[i][1]:
            fold_map[ik] = "val"
    for i in train_idx:
        for ik in group_list[i][1]:
            fold_map[ik] = "train"
    return fold_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-tsv", required=True)
    parser.add_argument("--fms2lib-mgf", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--val-mols-frac", type=float, default=0.15)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    pfas_chain_checker = MolToPFASVector()
    cf2_checker = MolToIsolatedCF2Vector()
    cf3_checker = MolToIsolatedCF3Vector()

    # ---- Pass 1: stream the existing TSV, build inchikey14 -> fold, write it straight through ----
    print(f"Streaming existing TSV ({args.existing_tsv}) -- building fold map and writing through...")
    existing_fold_map = {}
    n_existing = 0
    first_chunk = True
    with open(args.output, "w") as out:
        for chunk in pd.read_csv(args.existing_tsv, sep="\t", dtype=str, chunksize=args.chunksize):
            chunk = chunk.reindex(columns=TARGET_COLUMNS[:-1])  # existing file has no source_dataset col yet
            chunk["source_dataset"] = "pre_fms2lib"
            ik14 = chunk["inchikey"].fillna("").str[:14]
            for ik, fold in zip(ik14, chunk["fold"]):
                if ik and ik not in existing_fold_map:
                    existing_fold_map[ik] = fold
            chunk.to_csv(out, sep="\t", index=False, header=first_chunk, mode="a" if not first_chunk else "w")
            first_chunk = False
            n_existing += len(chunk)
            print(f"  ... {n_existing} existing rows streamed, {len(existing_fold_map)} unique molecules so far", flush=True)
    print(f"Existing rows written through: {n_existing}, unique molecules: {len(existing_fold_map)}")

    # ---- Parse FMS2Lib.mgf fully (with real peaks this time) ----
    print(f"\nParsing FMS2Lib.mgf ({args.fms2lib_mgf})...")
    fms = parse_mgf_full(args.fms2lib_mgf)
    print(f"  total FMS2Lib spectra: {len(fms)}")

    print("Computing structural labels + InChIKey + formula for all FMS2Lib spectra...")
    def classify(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        inchikey = Chem.MolToInchiKey(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        has_chain = pfas_chain_checker.has_pf_chain_ge_2(smiles)
        has_cf2 = bool(cf2_checker._has_isolated_cf2_only(mol))
        has_cf3 = bool(cf3_checker._has_isolated_cf3_only(mol))
        return inchikey, formula, has_chain, has_cf2, has_cf3

    results = fms["SMILES"].apply(classify)
    fms = fms[results.notna()].copy()
    results = results[results.notna()]
    fms["inchikey"] = results.apply(lambda r: r[0])
    fms["formula"] = results.apply(lambda r: r[1])
    fms["has_chain_pfas"] = results.apply(lambda r: int(r[2]))
    fms["has_isolated_cf2"] = results.apply(lambda r: int(r[3]))
    fms["has_isolated_cf3"] = results.apply(lambda r: int(r[4]))
    fms["inchikey14"] = fms["inchikey"].str[:14]
    print(f"  FMS2Lib spectra with valid SMILES: {len(fms)}, unique molecules: {fms['inchikey14'].nunique()}")

    # ---- Fold assignment: existing molecules keep their fold, new molecules get a fresh Murcko split ----
    already_known_mask = fms["inchikey14"].isin(existing_fold_map)
    n_already = int(already_known_mask.sum())
    n_new = len(fms) - n_already
    print(f"\nFMS2Lib spectra for already-known molecules: {n_already} (fold preserved)")
    print(f"FMS2Lib spectra for NEW molecules: {n_new}")

    new_mols = fms.loc[~already_known_mask].drop_duplicates(subset="inchikey14")
    mol_info_for_murcko = {row.inchikey14: {"smiles": row.SMILES} for row in new_mols.itertuples()}
    print(f"\nRunning fresh Murcko Histogram Split on {len(mol_info_for_murcko)} new FMS2Lib molecules "
          f"({n_already} FMS2Lib-covered molecules keep their existing fold)...")
    new_fold_map = assign_folds(mol_info_for_murcko, args.val_mols_frac)

    n_val_new = sum(1 for f in new_fold_map.values() if f == "val")
    n_new_mols = len(new_fold_map)
    print(f"\nNew-molecule fold split: {n_new_mols - n_val_new} train "
          f"({100*(n_new_mols-n_val_new)/n_new_mols:.2f}%) / {n_val_new} val "
          f"({100*n_val_new/n_new_mols:.2f}%)  [target was {args.val_mols_frac*100:.0f}%]")

    def resolve_fold(ik14):
        return existing_fold_map.get(ik14) or new_fold_map.get(ik14, "train")

    fms["fold"] = fms["inchikey14"].apply(resolve_fold)

    # ---- Build output rows and append ----
    print(f"\nAppending {len(fms)} FMS2Lib rows to {args.output} ...")
    out_df = pd.DataFrame({
        "Unnamed: 0.1": "", "Unnamed: 0": "",
        "identifier": fms["IDENTIFIER"],
        "mzs": fms["mzs"].apply(lambda xs: ",".join(xs)),
        "intensities": fms["intensities"].apply(lambda xs: ",".join(xs)),
        "smiles": fms["SMILES"],
        "inchikey": fms["inchikey"],
        "formula": fms["formula"],
        "precursor_formula": "",
        "parent_mass": "",
        "precursor_mz": fms["PRECURSOR_MZ"],
        "adduct": fms["ADDUCT"],
        "instrument_type": fms.get("INSTRUMENT_TYPE", "Orbitrap"),
        "collision_energy": FMS2LIB_COLLISION_ENERGY_PLACEHOLDER,
        "fold": fms["fold"],
        "simulation_challenge": "",
        "name": "",
        "is_PFAS": fms["has_chain_pfas"],
        "ion_mode_true": fms.get("IONMODE", "positive"),
        "has_chain_pfas": fms["has_chain_pfas"],
        "has_isolated_cf2": fms["has_isolated_cf2"],
        "has_isolated_cf3": fms["has_isolated_cf3"],
        "source_dataset": "fms2lib",
    })[TARGET_COLUMNS]
    out_df.to_csv(args.output, sep="\t", index=False, header=False, mode="a")

    print(f"\n=== Done. Total rows in {args.output}: {n_existing + len(out_df)} "
          f"({n_existing} pre_fms2lib + {len(out_df)} fms2lib) ===")

    # ---- Per-category, per-source train/val representation sanity check ----
    print("\n=== Spectrum-level category representation (FMS2Lib rows only), train vs val ===")
    def category_row(r):
        if r["has_chain_pfas"]:
            return "chain_pfas"
        if r["has_isolated_cf2"] or r["has_isolated_cf3"]:
            return "isolated_cf2_or_cf3"
        return "other"
    fms["category"] = fms.apply(category_row, axis=1)
    ct = fms.groupby(["category", "fold"]).size().unstack(fill_value=0)
    print(ct)
    for cat in ct.index:
        row = ct.loc[cat]
        total = row.sum()
        val = row.get("val", 0)
        if total > 0 and val == 0:
            print(f"  [WARNING] category '{cat}' has ZERO val representation among FMS2Lib rows ({total} total)")


if __name__ == "__main__":
    main()
