"""
Filter combined_nistpfas_enveda180_with_fold.tsv down to a fixed set of
adducts (default: [M+H]+ and [M-H]-, per Roman's feedback that the other
adducts -- mostly dimers like [2M+Na]+ -- were dragging down performance).

Reads in chunks since the source file is several GB with long mzs/
intensities string columns per row. Fold membership (train/val) is not
recomputed here: it was assigned per-molecule upstream in
prepare_combined_nistpfas_enveda180_dataset.py's assign_folds(), so
dropping rows by adduct only removes some spectra per molecule and
doesn't need a new split.

Usage:
    python3 scripts/filter_dataset_by_adduct.py \
        --in_tsv ~/Downloads/DreaMS-PFAS-Paper/combined_nistpfas_enveda180_with_fold.tsv \
        --out_tsv ~/Downloads/DreaMS-PFAS-Paper/combined_nistpfas_enveda180_with_fold_MH_only.tsv
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

DEFAULT_IN_TSV = str(
    Path.home() / "Downloads" / "DreaMS-PFAS-Paper" / "combined_nistpfas_enveda180_with_fold.tsv"
)
DEFAULT_OUT_TSV = str(
    Path.home() / "Downloads" / "DreaMS-PFAS-Paper" / "combined_nistpfas_enveda180_with_fold_MH_only.tsv"
)

# [M-H]- appears in the source file both as plain hyphen-minus and as an
# en-dash variant ([M–H]–) -- same chemical species, just a text-encoding
# difference upstream. Both are normalized to the hyphen-minus form so
# real M-H spectra aren't silently dropped.
ADDUCT_NORMALIZATION = {"[M–H]–": "[M-H]-"}
KEEP_ADDUCTS = {"[M+H]+", "[M-H]-"}

CHUNK_SIZE = 100_000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in_tsv", default=DEFAULT_IN_TSV)
    parser.add_argument("--out_tsv", default=DEFAULT_OUT_TSV)
    args = parser.parse_args()

    in_pth = Path(args.in_tsv)
    out_pth = Path(args.out_tsv)

    free_bytes = shutil.disk_usage(out_pth.parent).free
    print(f"Free disk space at {out_pth.parent}: {free_bytes / 1e9:.1f} GB")

    n_kept = 0
    adduct_counts = {}
    fold_counts = {}
    first_chunk = True

    for chunk in pd.read_csv(in_pth, sep="\t", chunksize=CHUNK_SIZE):
        chunk["adduct"] = chunk["adduct"].replace(ADDUCT_NORMALIZATION)
        kept = chunk[chunk["adduct"].isin(KEEP_ADDUCTS)]
        if kept.empty:
            continue

        kept.to_csv(out_pth, sep="\t", mode="w" if first_chunk else "a", header=first_chunk, index=False)
        first_chunk = False

        n_kept += len(kept)
        for adduct, count in kept["adduct"].value_counts().items():
            adduct_counts[adduct] = adduct_counts.get(adduct, 0) + count
        for fold, count in kept["fold"].value_counts().items():
            fold_counts[fold] = fold_counts.get(fold, 0) + count

    print(f"Wrote {n_kept} rows to {out_pth}")
    print("By adduct:")
    for adduct, count in sorted(adduct_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {adduct}: {count}")
    print("By fold:")
    for fold, count in sorted(fold_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {fold}: {count}")


if __name__ == "__main__":
    main()
