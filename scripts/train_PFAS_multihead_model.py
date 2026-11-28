import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning import Trainer
import numpy, sys
import wandb
from pathlib import Path
import torch.optim as optim
import pandas as pd

from massspecgym.data import MassSpecDataset, MassSpecDataModule
from massspecgym.data.transforms import SpecTokenizer, MolFingerprinter
from massspecgym.models.base import Stage
from massspecgym.models.retrieval.base import MassSpecGymModel
from massspecgym.models.pfas import HalogenDetectorDreamsMultiHead
from sklearn.metrics import precision_score, recall_score, accuracy_score
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities import grad_norm

from torch import nn
import torch.nn.functional as F
from massspecgym.models.base import Stage
from dreams.api import PreTrainedModel
from dreams.models.dreams.dreams import DreaMS as DreaMSModel
from torchmetrics.classification import BinaryPrecision, BinaryRecall, BinaryAccuracy
import numpy as np
from rdkit import Chem
from massspecgym.data.transforms import MolToPFASVector
import numpy as np
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
import pytorch_lightning as pl
import time
import re

numpy.set_printoptions(threshold=sys.maxsize)

seed = int(time.time())
pl.seed_everything(seed)

DEBUG = False

if DEBUG:
    split_pth = None  # combined TSV's own 'fold' column drives the split (see below)
else:
    split_pth = None

# Check if MPS is available, otherwise use CUDA
if torch.backends.mps.is_available():
    mps_device = torch.device("mps")
else:
    mps_device = None


def ion_mode_idx_from_true_label(ion_mode_true) -> int:
    """0 = negative, 1 = positive, 2 = unknown. Uses the dataset's real
    ion_mode_true bonus column (ground truth for Enveda-180, derived from
    adduct for NIST-PFAS -- see prepare_combined_nistpfas_enveda180_dataset.py)
    rather than re-deriving from adduct, since the real label is already
    in the file (validated 0% mismatch against the adduct-heuristic,
    dreams-pfas-workshop-paper.md section 14)."""
    m = str(ion_mode_true).lower()
    if "positive" in m:
        return 1
    if "negative" in m:
        return 0
    return 2


class MultiHeadPFASDataset(MassSpecDataset):
    """
    Dataset for the multi-head fluorine/PFAS-type model. Reads the
    precomputed bonus columns already in
    combined_nistpfas_enveda180_with_fold.tsv (has_chain_pfas,
    has_isolated_cf2, has_isolated_cf3, ion_mode_true) rather than
    recomputing them via RDKit; derives has_f (same regex convention used
    everywhere in this repo) and is_oecd_pfas on the fly (cheap).
    """

    def __getitem__(
        self, i: int, transform_spec: bool = True, transform_mol: bool = True
    ) -> dict:
        spec = self.spectra[i]
        metadata = self.metadata.iloc[i]
        mol = metadata["smiles"]

        item = {}

        item['has_f'] = 1 if re.search("f", mol, re.IGNORECASE) else 0
        item['ion_mode'] = ion_mode_idx_from_true_label(metadata["ion_mode_true"])
        item['has_chain_pfas'] = int(metadata["has_chain_pfas"])
        item['has_isolated_cf2'] = int(metadata["has_isolated_cf2"])
        item['has_isolated_cf3'] = int(metadata["has_isolated_cf3"])
        item['is_oecd_pfas'] = int(
            item['has_chain_pfas'] or item['has_isolated_cf2'] or item['has_isolated_cf3']
        )

        if transform_spec and self.spec_transform:
            if isinstance(self.spec_transform, dict):
                for key, transform in self.spec_transform.items():
                    item[key] = transform(spec) if transform is not None else spec
            else:
                item["spec"] = self.spec_transform(spec)
        else:
            item["spec"] = spec

        if transform_mol and self.mol_transform:
            if isinstance(self.mol_transform, dict):
                for key, transform in self.mol_transform.items():
                    item[key] = transform(mol) if transform is not None else mol
            else:
                item["mol"] = self.mol_transform(mol)
        else:
            item["mol"] = mol

        item.update({
            k: metadata[k] for k in ["precursor_mz"]
        })

        if self.return_mol_freq:
            item["mol_freq"] = metadata["mol_freq"]

        if self.return_identifier:
            item["identifier"] = metadata["identifier"]

        for k, v in item.items():
            if not isinstance(v, str):
                item[k] = torch.as_tensor(v, dtype=self.dtype)

        return item


### Training Code ###
torch.set_float32_matmul_precision('high')
# python3.11 train_PFAS_multihead_model.py
# Init hyperparameters
max_epochs = 1
n_peaks = 60
threshold = 0.5  # multi-head, not yet threshold-tuned per the single-task 0.2 convention
lr = 1e-5
num_iterations = 1
random_init = False  # Set to True to ablate transfer learning (random DreaMS weights)
hidden_dim = 128  # Option B FFN hidden layer size
loss_weights = (1.0, 1.0, 1.0, 2.5)  # (has_f, cf2, cf3, chain)
# chain upweighted 2026-11-28: the FMS2Lib retrain (seed 1795803338) caused a real,
# reproduced-on-two-checkpoint-pairs chain recall regression on external data
# (Jonathan's labeled set, concentrated in the soil_nrw matrix, -16 to -23 points)
# despite FMS2Lib contributing zero new chain-positive examples -- traced to
# negative transfer in the shared, fully fine-tuned backbone diluting chain's
# already-thin signal (2.89% positive rate in train) once ~7.4% more unrelated
# data was merged in. Upweighting chain's loss gives it more pull in the shared-
# backbone gradient update, to compete with that -- untested hypothesis, the point
# of this retrain is to check it against Jonathan's data the same way the
# regression was found, not to assume it works.
enable_calibration_reporting = False  # disabled for now per request -- flip to True to re-enable

# Larger than the single-task scripts' default 64: cf2/cf3/chain's
# positive rate is low across the whole dataset (a few percent each), so
# a batch of 64 would frequently contain 0 or very few positive examples
# for those heads. Cheap to increase since DreaMS's forward pass
# dominates compute regardless of head count.
if DEBUG:
    batch_size = 1
else:
    batch_size = 128

for i in range(0, num_iterations):
    dataset = MultiHeadPFASDataset(
        spec_transform=SpecTokenizer(n_peaks=n_peaks),
        mol_transform=MolToPFASVector(),
        #pth='/teamspace/studios/this_studio/files/combined_nistpfas_enveda180_with_fold.tsv',
        #pth='/teamspace/studios/this_studio/files/combined_nistpfas_enveda180_with_fold_MH_only.tsv',
        # 2026-10-24: now includes FMS2Lib (63,046 spectra, all classes, not just
        # isolated-CF2/CF3) merged in via
        # scripts/prepare_combined_nistpfas_enveda180_fms2lib_dataset.py -- FMS2Lib
        # molecules shared with the existing set kept their existing fold; new
        # FMS2Lib molecules got a fresh Murcko Histogram Split. Re-upload the new
        # TSV to this exact path on Lightning Studio before running.
        pth='/teamspace/studios/this_studio/files/combined_nistpfas_enveda180_fms2lib_with_fold_MH_only.tsv',
    )

    data_module = MassSpecDataModule(
        dataset=dataset,
        batch_size=batch_size,
        split_pth=split_pth,
        num_workers=4
    )

    print(f'learning_rate = {lr}')
    model = HalogenDetectorDreamsMultiHead(
        seed=seed,
        hidden_dim=hidden_dim,
        loss_weights=loss_weights,
        threshold=threshold,
        batch_size=batch_size,
        lr=lr,
        random_init=random_init,
        enable_calibration_reporting=enable_calibration_reporting,
    )

    init_tag = "RandomInit" if random_init else "Pretrained"
    wandb_logger = WandbLogger(project=f'PFASDetection-MultiHead-CombinedNISTPFASEnveda180-MHOnly')
    dataset_version = "with_fms2lib"  # distinguishes this run from pre-2026-10-24 runs in the same wandb project

    # No checkpoint was ever saved for prior runs of this script, which
    # made it impossible to reload a trained model for post-hoc analysis
    # (e.g. per-example failure-mode inspection) without a full retrain.
    # save_last always keeps a reloadable final checkpoint regardless of
    # how val_/loss trends; monitor also keeps the best-val_loss epoch.
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"checkpoints_{seed}",
        filename="multihead-{epoch}-{step}",
        save_last=True,
        save_top_k=1,
        monitor="val_/loss",
        mode="min",
    )

    trainer = Trainer(
            accelerator="auto",
            devices="auto",
            max_epochs=max_epochs,
            logger=wandb_logger,
            callbacks=[checkpoint_callback],
            val_check_interval=0.2)

    wandb_logger.experiment.config["batch_size"] = batch_size
    wandb_logger.experiment.config["n_peaks"] = n_peaks
    wandb_logger.experiment.config["threshold"] = threshold
    wandb_logger.experiment.config["random_init"] = random_init
    wandb_logger.experiment.config["hidden_dim"] = hidden_dim
    wandb_logger.experiment.config["loss_weights"] = loss_weights
    wandb_logger.experiment.config["enable_calibration_reporting"] = enable_calibration_reporting
    wandb_logger.experiment.config["dataset_version"] = dataset_version

    data_module.prepare_data()
    data_module.setup()

    trainer.validate(model, datamodule=data_module)
    trainer.fit(model, datamodule=data_module)

    wandb.finish()
