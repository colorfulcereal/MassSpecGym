"""
Phase 2 of the memory-safe two-phase PFAS recall pipeline.

Loads the DreaMS-PFAS multi-head checkpoint exactly ONCE, then walks the
golden manifest (built by scripts/build_pfas_golden_manifest.py) grouped
by (folder, file_name): for each file, reopens it, re-extracts its full
spectra (mz/intensities -- the manifest itself never stored these),
scores every spectrum exactly as run_pfas_multihead_inference.py does,
then frees that file's data before moving to the next. The model/
tokenizer are the only things that stay resident across the whole run --
at most one file's raw spectra are ever in memory at once, so this never
repeats the 5-processes-loading-the-model-concurrently OOM.

Writes one consolidated predictions CSV (every spectrum, every folder)
and joins it back to the manifest's ground truth to print pooled +
per-folder recall.

Usage:
    python3 scripts/run_golden_inference.py \
        --manifest_csv results/jonathan_golden_manifest.csv \
        --ckpt_path ~/Downloads/DreaMS-PFAS-Multi-Head-Enveda180_NIST-PFAS-monomer-adducts-only.ckpt \
        --roots "afff_neg=/path/to/afff/neg,afff_pos=/path/to/afff/pos,soil_nrw=/path/to/soil_nrw,soils_rastatt=/path/to/soils_rastatt,papers=/path/to/papers,soil_sediments_eof=/path/to/soil_sediments_eof" \
        --out_csv results/jonathan_golden_predictions.csv \
        --recall_csv results/jonathan_golden_feature_recall.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pfas_multihead_inference import load_mzml_spectra, load_mgf_spectra, run_inference  # noqa: E402

from dreams.utils.dformats import DataFormatA
from massspecgym.data.transforms import SpecTokenizer
from massspecgym.models.pfas import HalogenDetectorDreamsMultiHead
from massspecgym.models.pfas.multihead import TASKS, PER_TASK_THRESHOLDS


def make_dformat(max_mz: float):
    """DataFormatA with max_mz/max_prec_mz overridden -- see build_pfas_golden_manifest.py's
    copy of this helper for the full rationale. Must be used with the SAME --max_mz the
    manifest was built with, or the quality gate here and the manifest's row set disagree."""
    class _DFormat(DataFormatA):
        pass
    _DFormat.max_mz = max_mz
    _DFormat.max_prec_mz = max_mz
    return _DFormat()


def parse_roots(spec: str) -> dict[str, Path]:
    roots = {}
    for part in spec.split(","):
        folder, path = part.split("=", 1)
        roots[folder.strip()] = Path(path.strip())
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest_csv", required=True)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--roots", required=True, help="Comma list of folder=path, mapping manifest 'folder' values to their mzML directory.")
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--recall_csv", required=True)
    parser.add_argument("--n_highest_peaks", type=int, default=60)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--max_mz", type=float, default=1000.0,
                         help="Quality-gate + tokenizer m/z upper bound -- must match the value "
                              "--manifest_csv was built with (build_pfas_golden_manifest.py's --max_mz).")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available()
                               else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    roots = parse_roots(args.roots)
    manifest = pd.read_csv(args.manifest_csv)
    print(f"Loaded manifest: {len(manifest)} rows across folders {sorted(manifest['folder'].unique())}")

    print(f"Loading model from {args.ckpt_path} onto {device} (once)...")
    model = HalogenDetectorDreamsMultiHead.load_from_checkpoint(
        args.ckpt_path, hidden_dim=args.hidden_dim, loss_weights=(1.0, 1.0, 1.0, 1.0), map_location=device,
    )
    model.eval()
    model.to(device)
    tokenizer = SpecTokenizer(n_peaks=args.n_highest_peaks, matchms_kwargs={"mz_to": args.max_mz})
    dformat = make_dformat(args.max_mz)

    pred_parts = []
    file_groups = manifest.dropna(subset=["file_name"])[["folder", "file_name"]].drop_duplicates()
    for _, (folder, file_name) in file_groups.iterrows():
        root = roots.get(folder)
        if root is None:
            print(f"  WARNING: no root path given for folder '{folder}' -- skipping {file_name}.")
            continue
        f = root / file_name
        if not f.exists():
            print(f"  WARNING: {f} not found -- skipping.")
            continue
        print(f"Scoring {folder}/{file_name}...")
        if f.suffix.lower() == ".mzml":
            df = load_mzml_spectra(f, dformat)
        elif f.suffix.lower() == ".mgf":
            df = load_mgf_spectra(f, dformat)
        else:
            continue
        df["row_idx"] = np.arange(len(df))
        df["folder"] = folder
        print(f"  {len(df)} spectra parsed.")
        result = run_inference(df, model, tokenizer, device, batch_size=args.batch_size)
        result["row_idx"] = df["row_idx"]
        result["folder"] = folder
        pred_parts.append(result)
        del df, result

    pred = pd.concat(pred_parts, ignore_index=True)
    pred.to_csv(args.out_csv, index=False)
    print(f"\nWrote {len(pred)} spectrum predictions to {args.out_csv}")

    # Join manifest GT rows (matched/unlabeled) back to their scored spectrum by (folder, file_name, row_idx).
    matched_manifest = manifest[manifest["match_status"].astype(str).str.startswith(("matched", "unlabeled"))].copy()
    joined = matched_manifest.merge(
        pred, on=["folder", "file_name", "row_idx"], how="left", suffixes=("", "_pred"),
    )
    joined.to_csv(args.recall_csv, index=False)
    print(f"Wrote {len(joined)} joined GT+prediction rows to {args.recall_csv}")

    print("\n=== Pooled recall (all annotated folders) ===")
    gt_cols = {"has_f": "gt_has_f", "cf2": "gt_cf2", "cf3": "gt_cf3", "chain": "gt_chain"}
    matched_only = joined[joined["match_status"] == "matched"]
    # Collapse to one row per feature (a feature can match >1 spectrum): flagged if ANY matched spectrum fires.
    for task in TASKS:
        gt_col = gt_cols[task]
        pos = matched_only[matched_only[gt_col] == True]  # noqa: E712
        if not len(pos):
            print(f"  {task}: no matched GT+ rows")
            continue
        agg = pos.groupby("feature_name")[f"{task}_prob"].max().reset_index()
        agg["flagged"] = agg[f"{task}_prob"] >= PER_TASK_THRESHOLDS[task]
        n_pos, n_flagged = len(agg), int(agg["flagged"].sum())
        print(f"  {task}: GT+ features = {n_pos}, flagged = {n_flagged}, recall = {n_flagged/n_pos:.1%}")
        if n_flagged < n_pos:
            fn = agg.loc[~agg["flagged"], "feature_name"].tolist()
            print(f"    False negatives ({len(fn)}): " + ", ".join(fn[:30]))

    print("\n=== Per-folder recall ===")
    for folder in sorted(matched_only["folder"].dropna().unique()):
        sub = matched_only[matched_only["folder"] == folder]
        print(f"--- {folder} ---")
        for task in TASKS:
            gt_col = gt_cols[task]
            pos = sub[sub[gt_col] == True]  # noqa: E712
            if not len(pos):
                continue
            agg = pos.groupby("feature_name")[f"{task}_prob"].max().reset_index()
            agg["flagged"] = agg[f"{task}_prob"] >= PER_TASK_THRESHOLDS[task]
            n_pos, n_flagged = len(agg), int(agg["flagged"].sum())
            print(f"  {task}: GT+ = {n_pos}, flagged = {n_flagged}, recall = {n_flagged/n_pos:.1%}")


if __name__ == "__main__":
    main()
