"""
Phase 1 of the memory-safe two-phase PFAS recall pipeline.

Parses one folder of raw .mzML/.mgf (quality gate + precursor m/z + ion
mode only -- no DreaMS/PyTorch model loaded here, so this is cheap and
safe to run repeatedly, one folder at a time, without the memory blowup
that comes from loading the model itself), derives ground truth for
has_f/cf2/cf3/chain from a feature_list.csv's SMILES using the same RDKit
checkers used to build the model's training labels
(massspecgym.data.transforms), matches each feature to the spectra whose
precursor m/z falls within tolerance, and appends one row per matched/
unmatched/unlabeled spectrum to a shared "golden manifest" CSV.

The manifest does NOT store raw peaks (mz/intensities) -- those stay in
the mzML files. It stores (folder, file_name, row_idx) so Phase 2
(scripts/run_golden_inference.py) can re-open each file once, re-extract
exactly those rows by position, and score them with a single model load
shared across every folder.

`row_idx` is the 0-based position of the spectrum within that file's
MSData.from_mzml().to_pandas() output -- stable across runs as long as
the file itself doesn't change, since parsing is deterministic.

Usage (run once per folder/subfolder, in sequence):
    python3 scripts/build_pfas_golden_manifest.py \
        --in_dir ~/Downloads/"Roman_Data 2"/soil_nrw \
        --folder soil_nrw \
        --feature_list_csv ~/Downloads/"Roman_Data 2"/soil_nrw/feature_list.csv \
        --assume_adduct "[M-H]-" \
        --manifest_csv results/jonathan_golden_manifest.csv

    # Unannotated folder -- no --feature_list_csv -- emits one row per
    # quality-passed spectrum with match_status=unlabeled, GT columns NaN.
    python3 scripts/build_pfas_golden_manifest.py \
        --in_dir ~/Downloads/"Roman_Data 2"/soil_sediments_eof \
        --folder soil_sediments_eof \
        --manifest_csv results/jonathan_golden_manifest.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pfas_multihead_inference import find_input_files, load_mzml_spectra, load_mgf_spectra  # noqa: E402

from dreams.utils.dformats import DataFormatA
from massspecgym.data.transforms import MolToPFASVector, MolToIsolatedCF2Vector, MolToIsolatedCF3Vector

ADDUCT_POLARITY = {"[M-H]-": "negative", "[M+H]+": "positive"}
ION_MODE_NAMES = {0: "negative", 1: "positive", 2: "unknown"}


def ground_truth_from_smiles(smiles: str, pfas_checker, cf2_checker, cf3_checker) -> dict | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n_f = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
    return {
        "gt_has_f": n_f > 0,
        "gt_cf2": bool(cf2_checker._has_isolated_cf2_only(mol)),
        "gt_cf3": bool(cf3_checker._has_isolated_cf3_only(mol)),
        "gt_chain": bool(pfas_checker.has_pf_chain_ge_2(smiles)),
        "n_f_atoms": n_f,
    }


def normalize_adduct(a) -> str:
    return "" if pd.isna(a) else str(a).strip()


def make_dformat(max_mz: float):
    """DataFormatA with max_mz/max_prec_mz overridden -- default (1000.0) reproduces the
    installed dreams package's own hardcoded cutoff byte-for-byte; a higher value admits
    spectra with fragment peaks (or a precursor) above 1000 Da that would otherwise be
    silently dropped by the quality gate before ever reaching the manifest/model."""
    class _DFormat(DataFormatA):
        pass
    _DFormat.max_mz = max_mz
    _DFormat.max_prec_mz = max_mz
    return _DFormat()


def parse_folder_spectra(in_dir: Path, max_mz: float = 1000.0) -> pd.DataFrame:
    """All spectra in in_dir, quality-gated, with a stable row_idx per file. No model loaded."""
    dformat = make_dformat(max_mz)
    files = find_input_files(str(in_dir))
    print(f"Found {len(files)} input file(s) under {in_dir}.")
    parts = []
    for f in files:
        print(f"  Parsing {f.name}...")
        if f.suffix.lower() == ".mzml":
            df = load_mzml_spectra(f, dformat)
        elif f.suffix.lower() == ".mgf":
            df = load_mgf_spectra(f, dformat)
        else:
            continue
        df = df.drop(columns=["mz", "intensities"]).copy()
        df["row_idx"] = np.arange(len(df))
        df["ion_mode"] = df["ion_mode_idx"].map(ION_MODE_NAMES)
        parts.append(df.drop(columns=["ion_mode_idx"]))
        print(f"    {len(df)} spectra.")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def match_feature(spec: pd.DataFrame, feature_mz: float, polarity: str, tol_da: float) -> pd.DataFrame:
    mask = (
        (spec["quality"] == "All checks passed")
        & (spec["ion_mode"] == polarity)
        & ((spec["precursor_mz"] - feature_mz).abs() <= tol_da)
    )
    return spec.loc[mask]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in_dir", required=True)
    parser.add_argument("--folder", required=True, help="Label for the 'folder' column in the manifest.")
    parser.add_argument("--manifest_csv", required=True)
    parser.add_argument("--feature_list_csv", default=None,
                         help="Omit for an unannotated folder (every quality-passed spectrum is emitted as unlabeled).")
    parser.add_argument("--assume_adduct", default="[M-H]-",
                         help="Adduct to assume for features when the feature list has no adduct column.")
    parser.add_argument("--allowed_adducts", default="[M-H]-,[M+H]+")
    parser.add_argument("--ppm_tol", type=float, default=10.0)
    parser.add_argument("--max_mz", type=float, default=1000.0,
                         help="Quality-gate m/z upper bound (fragment peaks and precursor), passed to "
                              "DataFormatA. Default 1000.0 matches the installed dreams package's own "
                              "hardcoded cutoff; raise it to admit spectra with peaks above that.")
    parser.add_argument("--quality_summary_csv", default=None,
                         help="If given, appends this folder's full quality-gate tally (every spectrum in --in_dir, "
                              "not just matched ones) so write-ups don't need Phase 2 to re-touch every file.")
    args = parser.parse_args()

    allowed_adducts = {a.strip() for a in args.allowed_adducts.split(",")}
    spec = parse_folder_spectra(Path(args.in_dir), max_mz=args.max_mz)
    spec["folder"] = args.folder

    if args.quality_summary_csv:
        qcounts = spec["quality"].value_counts().rename_axis("quality").reset_index(name="n_spectra")
        qcounts.insert(0, "folder", args.folder)
        qcounts.insert(1, "n_files", spec["file_name"].nunique())
        qpth = Path(args.quality_summary_csv)
        qpth_fresh = (not qpth.exists()) or qpth.stat().st_size == 0
        qcounts.to_csv(qpth, mode="w" if qpth_fresh else "a", header=qpth_fresh, index=False)
        print(f"Appended quality summary for '{args.folder}' to {qpth}.")

    base_cols = ["folder", "file_name", "row_idx", "scan_number", "retention_time",
                 "precursor_mz", "ion_mode", "quality", "charge"]

    if args.feature_list_csv is None:
        # Unannotated folder: one manifest row per quality-passed spectrum, no GT.
        passed = spec[spec["quality"] == "All checks passed"].copy()
        for col in ["feature_name", "SMILES", "formula", "adduct", "confidence_level",
                    "gt_has_f", "gt_cf2", "gt_cf3", "gt_chain"]:
            passed[col] = np.nan
        passed["match_status"] = "unlabeled"
        manifest_rows = passed[base_cols + ["feature_name", "SMILES", "formula", "adduct",
                                             "confidence_level", "gt_has_f", "gt_cf2", "gt_cf3",
                                             "gt_chain", "match_status"]]
    else:
        feat = pd.read_csv(args.feature_list_csv)
        if "adduct" not in feat.columns:
            feat["adduct"] = args.assume_adduct
        feat["adduct"] = feat["adduct"].apply(normalize_adduct)
        feat["mz"] = pd.to_numeric(feat["mz"], errors="coerce") if "mz" in feat.columns else np.nan
        if "Confidence Level" in feat.columns:
            feat["confidence_level"] = feat["Confidence Level"]
        else:
            feat["confidence_level"] = np.nan

        pfas_checker, cf2_checker, cf3_checker = MolToPFASVector(), MolToIsolatedCF2Vector(), MolToIsolatedCF3Vector()
        rows = []
        for _, r in feat.iterrows():
            smiles = r.get("SMILES")
            name, adduct, mz, conf = r.get("name", ""), r["adduct"], r["mz"], r["confidence_level"]
            gt = ground_truth_from_smiles(smiles, pfas_checker, cf2_checker, cf3_checker) if isinstance(smiles, str) else None

            rec = {"feature_name": name, "SMILES": smiles, "formula": r.get("formula"),
                   "adduct": adduct, "confidence_level": conf,
                   "gt_has_f": np.nan, "gt_cf2": np.nan, "gt_cf3": np.nan, "gt_chain": np.nan}
            if gt is None:
                matches = pd.DataFrame()
                status = "no_smiles_or_unparseable"
            elif adduct not in allowed_adducts:
                rec.update(gt)
                matches = pd.DataFrame()
                status = f"out_of_scope_adduct ({adduct})"
            elif pd.isna(mz):
                rec.update(gt)
                matches = pd.DataFrame()
                status = "no_mz"
            else:
                rec.update(gt)
                polarity = ADDUCT_POLARITY[adduct]
                tol_da = max(mz * args.ppm_tol * 1e-6, 0.005)
                matches = match_feature(spec, mz, polarity, tol_da)
                status = "matched" if len(matches) else "unmatched"

            if len(matches):
                for _, m in matches.iterrows():
                    row = {c: m[c] for c in base_cols}
                    row.update(rec)
                    row["match_status"] = status
                    rows.append(row)
            else:
                row = {c: np.nan for c in base_cols}
                row["folder"] = args.folder
                row.update(rec)
                row["match_status"] = status
                rows.append(row)
        manifest_rows = pd.DataFrame(rows)[base_cols + ["feature_name", "SMILES", "formula", "adduct",
                                                          "confidence_level", "gt_has_f", "gt_cf2", "gt_cf3",
                                                          "gt_chain", "match_status"]]

    out_pth = Path(args.manifest_csv)
    write_header = (not out_pth.exists()) or out_pth.stat().st_size == 0
    manifest_rows.to_csv(out_pth, mode="w" if write_header else "a", header=write_header, index=False)
    print(f"Appended {len(manifest_rows)} rows to {out_pth} (folder={args.folder}).")
    print(manifest_rows["match_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
