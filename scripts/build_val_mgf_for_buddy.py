"""
Builds an MGF of the combined TSV's validation fold, for running BUDDY
(original or FMS2Lib-retrained) as an external has_f baseline against
DreaMS-PFAS. By default writes the FULL val fold; pass --n to take a random
subsample instead (used earlier for a quick 5,000-spectrum benchmark).

Usage (Lightning Studio or local, same TSV path convention as
scripts/train_PFAS_multihead_model.py):
    python scripts/build_val_mgf_for_buddy.py \
        --tsv /teamspace/studios/this_studio/files/combined_nistpfas_enveda180_fms2lib_with_fold_MH_only.tsv \
        --out-mgf val_full.mgf \
        --out-truth val_full_truth.csv

    # or, for a quick subsample:
    python scripts/build_val_mgf_for_buddy.py --tsv ... --n 5000 --seed 0 \
        --out-mgf val_subsample_5000.mgf --out-truth val_subsample_5000_truth.csv
"""
import argparse
import re

import numpy as np
import pandas as pd


def adduct_to_mgf_fields(adduct):
    a = str(adduct)
    if a.endswith("+"):
        return a, "positive", "1+"
    elif a.endswith("-"):
        return a, "negative", "1-"
    return a, "positive", "1+"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", required=True, help="Path to the combined merged TSV (needs mzs, intensities, smiles, precursor_mz, adduct, identifier, fold columns)")
    parser.add_argument("--out-mgf", required=True)
    parser.add_argument("--out-truth", required=True, help="CSV with identifier, has_f, adduct, precursor_mz for the written spectra")
    parser.add_argument("--n", type=int, default=0, help="Random subsample size (0 = write the full val fold, no sampling)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cols = ["identifier", "mzs", "intensities", "smiles", "precursor_mz", "adduct", "fold"]
    val_rows = []
    n_read = 0
    for chunk in pd.read_csv(args.tsv, sep="\t", usecols=cols, chunksize=200_000):
        n_read += len(chunk)
        v = chunk[chunk["fold"] == "val"]
        if len(v):
            val_rows.append(v)
        print(f"  ... streamed {n_read} rows, val so far {sum(len(x) for x in val_rows)}", flush=True)

    val_df = pd.concat(val_rows, ignore_index=True)
    print(f"Total val rows: {len(val_df)}")

    val_df["has_f"] = val_df["smiles"].apply(lambda s: 1 if re.search("f", str(s), re.IGNORECASE) else 0)
    print(f"Val has_f positive rate: {val_df['has_f'].mean():.4f}")

    if args.n and args.n < len(val_df):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(val_df), size=args.n, replace=False)
        sub = val_df.iloc[idx].reset_index(drop=True)
    else:
        sub = val_df

    print(f"Writing {len(sub)} spectra, has_f positive rate: {sub['has_f'].mean():.4f}, n_pos={sub['has_f'].sum()}")

    n_written = 0
    with open(args.out_mgf, "w") as f:
        for _, row in sub.iterrows():
            try:
                mzs = [float(x) for x in str(row["mzs"]).split(",")]
                intens = [float(x) for x in str(row["intensities"]).split(",")]
            except Exception:
                continue
            if len(mzs) == 0 or len(mzs) != len(intens):
                continue
            adduct, mode, charge = adduct_to_mgf_fields(row["adduct"])
            f.write("BEGIN IONS\n")
            f.write(f"TITLE={row['identifier']}\n")
            f.write(f"FEATURE_ID={row['identifier']}\n")
            f.write(f"PEPMASS={row['precursor_mz']}\n")
            f.write(f"PRECURSOR_MZ={row['precursor_mz']}\n")
            f.write(f"CHARGE={charge}\n")
            f.write(f"IONMODE={mode}\n")
            f.write(f"ADDUCT={adduct}\n")
            f.write("MS_LEVEL=2\n")
            for mz, inten in zip(mzs, intens):
                f.write(f"{mz} {inten}\n")
            f.write("END IONS\n\n")
            n_written += 1

    print(f"Wrote {n_written} spectra to {args.out_mgf}")
    sub[["identifier", "has_f", "adduct", "precursor_mz"]].to_csv(args.out_truth, index=False)
    print(f"Wrote truth table to {args.out_truth}")


if __name__ == "__main__":
    main()
