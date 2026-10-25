"""
Score raw .mzML/.mgf spectra with the trained multi-head PFAS model
(HalogenDetectorDreamsMultiHead: has_f / cf2 / cf3 / chain).

Interface modeled after the DreaMS-Fluorine tutorial
(https://dreams-docs.readthedocs.io/en/latest/tutorials/dreams_fluorine.html):
point it at a folder (or a single file) of raw spectra, get back a CSV of
per-spectrum predictions with confidence tags. Unlike DreaMS-Fluorine,
this model was trained on both ion modes, so both are scored here --
polarity is read directly off each spectrum rather than assumed.

Usage:
    python3 scripts/run_pfas_multihead_inference.py \
        --in_dir path/to/spectra_or_single_file.mzML \
        --ckpt_path path/to/checkpoints_<seed>/last.ckpt \
        --out_csv pfas_multihead_predictions.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyopenms as oms
import torch
from matchms.importing import load_from_mgf

from dreams.utils.data import MSData
from dreams.utils.dformats import DataFormatA

from massspecgym.data.transforms import SpecTokenizer
from massspecgym.models.pfas import HalogenDetectorDreamsMultiHead
from massspecgym.models.pfas.multihead import TASKS, PER_TASK_THRESHOLDS

import matchms

CONFIDENT_HIT_THRESHOLD = 0.9  # flat high-confidence tier, mirrors the
                                 # DreaMS-Fluorine tutorial's "> 0.9 hit" tag


def find_input_files(in_dir: str) -> list[Path]:
    pth = Path(in_dir)
    if pth.is_file():
        return [pth]
    return sorted(
        p for p in pth.iterdir()
        if p.suffix.lower() in (".mzml", ".mgf")
    )


def read_mzml_polarity_map(pth: Path) -> dict[int, int]:
    """
    scan_number -> ion_mode index (0=negative, 1=positive, 2=unknown).
    MSData.from_mzml's own dataframe doesn't expose polarity (it's read
    and dropped internally by dreams.utils.io.read_mzml), so it's read
    directly here via pyopenms instead.

    Kept for backward compatibility / debugging; load_mzml_spectra no
    longer uses this -- see read_mzml_polarity_list below for why.
    """
    exp = oms.MSExperiment()
    oms.MzMLFile().load(str(pth), exp)
    polarity_map = {}
    for spec in exp:
        if spec.getMSLevel() <= 1:
            continue
        native_id = spec.getNativeID()
        scan_number = _scan_number_from_native_id(native_id)
        polarity = spec.getInstrumentSettings().getPolarity()
        if polarity == oms.IonSource.Polarity.POSITIVE:
            polarity_map[scan_number] = 1
        elif polarity == oms.IonSource.Polarity.NEGATIVE:
            polarity_map[scan_number] = 0
        else:
            polarity_map[scan_number] = 2
    return polarity_map


def _scan_number_from_native_id(native_id: str) -> int:
    # Thermo/Agilent-style native IDs look like "controllerType=0 controllerNumber=1 scan=1234"
    if "scan=" in native_id:
        return int(native_id.split("scan=")[-1].split()[0])
    return int(native_id) if native_id.isdigit() else -1


def read_mzml_polarity_list(pth: Path) -> list[int]:
    """
    Ion-mode index (0=negative, 1=positive, 2=unknown) for every MS-level>1
    spectrum, in file order.

    Matching polarity back to MSData's dataframe by scan number (as
    read_mzml_polarity_map does) silently breaks on non-Thermo native IDs:
    e.g. Sciex/Agilent-style "scanId=74592" native IDs don't contain
    "scan=" and aren't bare digits, so _scan_number_from_native_id returns
    -1 for every spectrum and every row gets tagged "unknown" ion mode --
    which the model then takes as a real input feature, not a missing
    value. MSData.to_pandas()'s row order matches pyopenms's MS2-only
    iteration order 1:1 (verified against precursor m/z), regardless of
    vendor, so positional alignment in load_mzml_spectra is used instead.
    """
    exp = oms.MSExperiment()
    oms.MzMLFile().load(str(pth), exp)
    polarities = []
    for spec in exp:
        if spec.getMSLevel() <= 1:
            continue
        polarity = spec.getInstrumentSettings().getPolarity()
        if polarity == oms.IonSource.Polarity.POSITIVE:
            polarities.append(1)
        elif polarity == oms.IonSource.Polarity.NEGATIVE:
            polarities.append(0)
        else:
            polarities.append(2)
    return polarities


def load_mzml_spectra(pth: Path, dformat: DataFormatA) -> pd.DataFrame:
    msdata = MSData.from_mzml(pth, verbose_parser=False)
    df = msdata.to_pandas()
    polarities = read_mzml_polarity_list(pth)
    if len(polarities) == len(df):
        df["ion_mode_idx"] = polarities
    else:
        print(f"  WARNING: {len(polarities)} MS2 spectra read for polarity but "
              f"{len(df)} rows in MSData for {pth.name} -- falling back to "
              f"scan-number matching (may tag everything 'unknown').")
        polarity_map = read_mzml_polarity_map(pth)
        df["ion_mode_idx"] = df["scan_number"].map(polarity_map).fillna(2).astype(int)
    df["quality"] = [
        dformat.val_spec(np.asarray(spec), prec_mz, return_problems=True)
        for spec, prec_mz in zip(df["spectrum"], df["precursor_mz"])
    ]
    df["mz"] = df["spectrum"].apply(lambda s: np.asarray(s)[0])
    df["intensities"] = df["spectrum"].apply(lambda s: np.asarray(s)[1])
    df["file_name"] = pth.name
    df["retention_time"] = df["RT"]
    return df[[
        "file_name", "scan_number", "retention_time", "charge", "precursor_mz",
        "ion_mode_idx", "quality", "mz", "intensities",
    ]]


def load_mgf_spectra(pth: Path, dformat: DataFormatA) -> pd.DataFrame:
    rows = []
    for i, spec in enumerate(load_from_mgf(str(pth))):
        ion_mode_str = str(spec.metadata.get("ionmode", "")).lower()
        if "positive" in ion_mode_str:
            ion_mode_idx = 1
        elif "negative" in ion_mode_str:
            ion_mode_idx = 0
        else:
            ion_mode_idx = 2

        prec_mz = spec.metadata.get("precursor_mz")
        peak_array = np.vstack([spec.peaks.mz, spec.peaks.intensities])
        quality = dformat.val_spec(peak_array, prec_mz, return_problems=True)

        rows.append({
            "file_name": pth.name,
            "scan_number": spec.metadata.get("scans", i),
            "retention_time": spec.metadata.get("retention_time"),
            "charge": spec.metadata.get("charge"),
            "precursor_mz": prec_mz,
            "ion_mode_idx": ion_mode_idx,
            "quality": quality,
            "mz": spec.peaks.mz,
            "intensities": spec.peaks.intensities,
        })
    return pd.DataFrame(rows)


def build_model_inputs(df: pd.DataFrame, tokenizer: SpecTokenizer) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """
    Returns (spec_tensor [N, n_peaks+1, 2], ion_mode_tensor [N], valid_mask [N]).
    Rows whose spectrum fails tokenization (e.g. no peaks) are marked invalid
    rather than dropped, so the output CSV still has one row per input spectrum.
    """
    spec_tensors = []
    valid_mask = np.ones(len(df), dtype=bool)
    for i, row in df.iterrows():
        try:
            spec = matchms.Spectrum(
                mz=np.asarray(row["mz"], dtype=float),
                intensities=np.asarray(row["intensities"], dtype=float),
                metadata={"precursor_mz": row["precursor_mz"]},
            )
            spec_tensors.append(tokenizer(spec))
        except Exception:
            valid_mask[df.index.get_loc(i)] = False
            spec_tensors.append(torch.zeros(tokenizer.n_peaks + 1, 2, dtype=torch.float64))

    spec_tensor = torch.stack(spec_tensors).float()
    ion_mode_tensor = torch.tensor(df["ion_mode_idx"].to_numpy(), dtype=torch.float32)
    return spec_tensor, ion_mode_tensor, valid_mask


NOT_SCORED_TAG = "Not scored (failed quality check)"


def tag_prediction(prob: float, task: str) -> str:
    if prob >= CONFIDENT_HIT_THRESHOLD:
        return "> 0.9 hit"
    if prob >= PER_TASK_THRESHOLDS[task]:
        return f"> {PER_TASK_THRESHOLDS[task]} hit"
    return ""


def run_inference(df: pd.DataFrame, model: HalogenDetectorDreamsMultiHead, tokenizer: SpecTokenizer,
                   device: torch.device, batch_size: int = 128) -> pd.DataFrame:
    """
    Mirrors detect_PFAS.py's quality-gating convention (DataFormatA + only
    scoring spectra where val_spec == "All checks passed", same as its
    `msdata.form_subset(idx=np.where(quality_lvls == 'All checks passed'))`
    step) -- but keeps every input spectrum as a row in the output instead
    of silently dropping the filtered-out ones, so nothing disappears
    without a visible reason.
    """
    spec_tensor, ion_mode_tensor, valid_mask = build_model_inputs(df, tokenizer)
    quality_ok = (df["quality"] == "All checks passed").to_numpy()
    score_mask = quality_ok & valid_mask

    all_probs = {task: np.full(len(df), np.nan) for task in TASKS}
    score_idx = np.where(score_mask)[0]
    with torch.inference_mode():
        for start in range(0, len(score_idx), batch_size):
            batch_idx = score_idx[start:start + batch_size]
            x = spec_tensor[batch_idx].to(device)
            ion_mode = ion_mode_tensor[batch_idx].to(device)
            logits = model.forward(x, ion_mode)
            for task in TASKS:
                probs = torch.sigmoid(logits[task]).cpu().numpy()
                all_probs[task][batch_idx] = probs

    out = df.drop(columns=["mz", "intensities", "ion_mode_idx"]).copy()
    ion_mode_names = {0: "negative", 1: "positive", 2: "unknown"}
    out["ion_mode"] = df["ion_mode_idx"].map(ion_mode_names)
    out.loc[~valid_mask, "quality"] = "Failed tokenization"

    for task in TASKS:
        out[f"{task}_prob"] = all_probs[task]
        out[f"{task}_tag"] = [
            tag_prediction(p, task) if scored else NOT_SCORED_TAG
            for p, scored in zip(all_probs[task], score_mask)
        ]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in_dir", required=True, help="Folder of .mzML/.mgf files, or a single file path.")
    parser.add_argument("--ckpt_path", required=True, help="Path to a HalogenDetectorDreamsMultiHead .ckpt.")
    parser.add_argument("--out_csv", default="pfas_multihead_predictions.csv")
    parser.add_argument("--n_highest_peaks", type=int, default=60)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Loading model from {args.ckpt_path} onto {device}...")
    model = HalogenDetectorDreamsMultiHead.load_from_checkpoint(
        args.ckpt_path,
        hidden_dim=args.hidden_dim,
        loss_weights=(1.0, 1.0, 1.0, 1.0),
        map_location=device,
    )
    model.eval()
    model.to(device)

    tokenizer = SpecTokenizer(n_peaks=args.n_highest_peaks)
    dformat = DataFormatA()

    files = find_input_files(args.in_dir)
    print(f"Found {len(files)} input file(s) under {args.in_dir}.")

    all_results = []
    for f in files:
        print(f"Processing {f}...")
        if f.suffix.lower() == ".mzml":
            df = load_mzml_spectra(f, dformat)
        elif f.suffix.lower() == ".mgf":
            df = load_mgf_spectra(f, dformat)
        else:
            print(f"  Skipping unsupported file type: {f}")
            continue
        print(f"  {len(df)} spectra parsed.")
        result = run_inference(df, model, tokenizer, device, batch_size=args.batch_size)
        all_results.append(result)

    if not all_results:
        print("No spectra processed -- nothing written.")
        return

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(final_df)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
