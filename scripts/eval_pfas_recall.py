"""
Evaluate the trained multi-head PFAS model (HalogenDetectorDreamsMultiHead)
against a labeled feature list: scores every spectrum in a folder of raw
.mzML files (reusing run_pfas_multihead_inference.py's quality gate and
per-head tagging), matches each labeled feature to the spectra whose
precursor m/z falls within tolerance, derives ground truth for has_f / cf2
/ cf3 / chain directly from each feature's SMILES using the *same* RDKit
checkers used to build the training labels (massspecgym.data.transforms),
and reports per-head recall plus the named false negatives.

Ground truth definitions (must match training label construction):
    has_f : molecule contains at least one fluorine atom
    cf2   : MolToIsolatedCF2Vector  -- isolated CF2 groups, no PFAS chain
    cf3   : MolToIsolatedCF3Vector  -- isolated CF3 groups, no PFAS chain
    chain : MolToPFASVector.has_pf_chain_ge_2 -- >=2 connected PF-carbons

A feature only counts toward recall if at least one quality-passed,
polarity-consistent spectrum in the folder matches its m/z within
tolerance -- i.e. it was actually found and scored. Unmatched features
are reported separately (extraction/detection coverage), not folded into
recall, since a missing match is not necessarily a model failure.

Usage:
    python3 scripts/eval_pfas_recall.py \
        --in_dir ~/Downloads/"Roman_Data 2"/soil_nrw \
        --feature_list_csv ~/Downloads/"Roman_Data 2"/soil_nrw/feature_list.csv \
        --ckpt_path ~/Downloads/DreaMS-PFAS-Multi-Head-Enveda180_NIST-PFAS-monomer-adducts-only.ckpt \
        --out_prefix results/soil_nrw
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pfas_multihead_inference import (  # noqa: E402
    find_input_files, load_mzml_spectra, load_mgf_spectra, run_inference,
)

from dreams.utils.dformats import DataFormatA
from massspecgym.data.transforms import (
    SpecTokenizer, MolToPFASVector, MolToIsolatedCF2Vector, MolToIsolatedCF3Vector,
)
from massspecgym.models.pfas import HalogenDetectorDreamsMultiHead
from massspecgym.models.pfas.multihead import TASKS, PER_TASK_THRESHOLDS

ADDUCT_POLARITY = {"[M-H]-": "negative", "[M+H]+": "positive"}


def ground_truth_from_smiles(smiles: str, pfas_checker, cf2_checker, cf3_checker) -> dict | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n_f = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
    return {
        "has_f": n_f > 0,
        "cf2": bool(cf2_checker._has_isolated_cf2_only(mol)),
        "cf3": bool(cf3_checker._has_isolated_cf3_only(mol)),
        "chain": bool(pfas_checker.has_pf_chain_ge_2(smiles)),
        "n_f_atoms": n_f,
    }


def normalize_adduct(a) -> str:
    if pd.isna(a):
        return ""
    return str(a).strip()


def run_folder_inference(in_dir: Path, ckpt_path: str, device: torch.device,
                          n_highest_peaks: int, hidden_dim: int, batch_size: int) -> pd.DataFrame:
    print(f"Loading model from {ckpt_path} onto {device}...")
    model = HalogenDetectorDreamsMultiHead.load_from_checkpoint(
        ckpt_path, hidden_dim=hidden_dim, loss_weights=(1.0, 1.0, 1.0, 1.0), map_location=device,
    )
    model.eval()
    model.to(device)
    tokenizer = SpecTokenizer(n_peaks=n_highest_peaks)
    dformat = DataFormatA()

    files = find_input_files(str(in_dir))
    print(f"Found {len(files)} input file(s) under {in_dir}.")
    all_results = []
    for f in files:
        print(f"Processing {f.name}...")
        if f.suffix.lower() == ".mzml":
            df = load_mzml_spectra(f, dformat)
        elif f.suffix.lower() == ".mgf":
            df = load_mgf_spectra(f, dformat)
        else:
            continue
        print(f"  {len(df)} spectra parsed.")
        result = run_inference(df, model, tokenizer, device, batch_size=batch_size)
        all_results.append(result)
    return pd.concat(all_results, ignore_index=True)


def match_feature(pred: pd.DataFrame, feature_mz: float, polarity: str, tol_da: float) -> pd.DataFrame:
    mask = (
        (pred["quality"] == "All checks passed")
        & (pred["ion_mode"] == polarity)
        & ((pred["precursor_mz"] - feature_mz).abs() <= tol_da)
    )
    return pred.loc[mask]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in_dir", required=True)
    parser.add_argument("--feature_list_csv", required=True)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--out_prefix", required=True, help="Prefix for output files, e.g. results/soil_nrw")
    parser.add_argument("--assume_adduct", default="[M-H]-",
                         help="Adduct to assume for features when the feature list has no adduct column.")
    parser.add_argument("--allowed_adducts", default="[M-H]-,[M+H]+",
                         help="Comma-separated adducts in-scope for this model (others reported as out-of-scope).")
    parser.add_argument("--ppm_tol", type=float, default=10.0)
    parser.add_argument("--n_highest_peaks", type=int, default=60)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available()
                               else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    allowed_adducts = {a.strip() for a in args.allowed_adducts.split(",")}

    pred = run_folder_inference(Path(args.in_dir), args.ckpt_path, device,
                                 args.n_highest_peaks, args.hidden_dim, args.batch_size)
    pred_csv = f"{args.out_prefix}_predictions.csv"
    pred.to_csv(pred_csv, index=False)
    print(f"Wrote {len(pred)} spectrum predictions to {pred_csv}")

    feat = pd.read_csv(args.feature_list_csv)
    if "adduct" not in feat.columns:
        feat["adduct"] = args.assume_adduct
    feat["adduct"] = feat["adduct"].apply(normalize_adduct)
    feat["mz"] = pd.to_numeric(feat["mz"], errors="coerce") if "mz" in feat.columns else np.nan

    pfas_checker, cf2_checker, cf3_checker = MolToPFASVector(), MolToIsolatedCF2Vector(), MolToIsolatedCF3Vector()

    rows = []
    for _, r in feat.iterrows():
        smiles = r.get("SMILES")
        name = r.get("name", "")
        adduct = r["adduct"]
        mz = r["mz"]
        gt = ground_truth_from_smiles(smiles, pfas_checker, cf2_checker, cf3_checker) if isinstance(smiles, str) else None

        rec = {"name": name, "SMILES": smiles, "formula": r.get("formula"), "mz": mz, "adduct": adduct}
        if gt is None:
            rec["status"] = "no_smiles_or_unparseable"
            rows.append(rec)
            continue
        if adduct not in allowed_adducts:
            rec["status"] = f"out_of_scope_adduct ({adduct})"
            rows.append({**rec, **gt})
            continue
        if pd.isna(mz):
            rec["status"] = "no_mz"
            rows.append({**rec, **gt})
            continue

        polarity = ADDUCT_POLARITY[adduct]
        tol_da = max(mz * args.ppm_tol * 1e-6, 0.005)
        matches = match_feature(pred, mz, polarity, tol_da)

        rec["status"] = "matched" if len(matches) else "unmatched"
        rec["n_matched_spectra"] = len(matches)
        for task in TASKS:
            if len(matches):
                prob = matches[f"{task}_prob"].max()
                rec[f"{task}_prob_max"] = prob
                rec[f"{task}_flagged"] = bool(prob >= PER_TASK_THRESHOLDS[task])
            else:
                rec[f"{task}_prob_max"] = np.nan
                rec[f"{task}_flagged"] = np.nan
        rows.append({**rec, **gt})

    feat_out = pd.DataFrame(rows)
    feat_csv = f"{args.out_prefix}_feature_recall.csv"
    feat_out.to_csv(feat_csv, index=False)
    print(f"Wrote {len(feat_out)} feature-level rows to {feat_csv}")

    # Summary
    print("\n=== Summary ===")
    print(f"Total features: {len(feat_out)}")
    print(feat_out["status"].value_counts().to_string())
    matched = feat_out[feat_out["status"] == "matched"]
    print(f"\nMatched features: {len(matched)}")
    gt_map = {"has_f": "has_f", "cf2": "cf2", "cf3": "cf3", "chain": "chain"}
    for task in TASKS:
        gt_col = gt_map[task]
        if gt_col not in matched.columns:
            continue
        pos = matched[matched[gt_col] == True]  # noqa: E712
        n_pos = len(pos)
        n_flagged = pos[f"{task}_flagged"].sum() if n_pos else 0
        recall = n_flagged / n_pos if n_pos else float("nan")
        print(f"  {task}: GT+ matched = {n_pos}, flagged = {int(n_flagged)}, recall = {recall:.1%}" if n_pos else
              f"  {task}: no matched GT+ features")
        if n_pos and n_flagged < n_pos:
            fn = pos[pos[f"{task}_flagged"] == False]  # noqa: E712
            print(f"    False negatives ({len(fn)}): " + ", ".join(fn["name"].astype(str).tolist()[:20]))


if __name__ == "__main__":
    main()
