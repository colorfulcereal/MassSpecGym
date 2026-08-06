import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics.classification import BinaryPrecision, BinaryRecall, BinaryAccuracy
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

from massspecgym.models.base import Stage
from massspecgym.models.pfas.base import HalogenDetectorDreamsTest

TASKS = ["has_f", "cf2", "cf3", "chain"]
METRIC_CLASSES = {"precision": BinaryPrecision, "recall": BinaryRecall, "accuracy": BinaryAccuracy}
ION_MODE_NAMES = {0: "negative", 1: "positive", 2: "unknown"}

# Per-head best-F1 operating points, used only to label predictions in the
# per-example validation dump (val_predictions_*.csv) for failure-mode
# analysis -- distinct from self.threshold (0.5), which drives the live
# training-time precision/recall/accuracy metrics uniformly across heads.
PER_TASK_THRESHOLDS = {"has_f": 0.5, "cf2": 0.3, "cf3": 0.3, "chain": 0.2}


class HalogenDetectorDreamsMultiHead(HalogenDetectorDreamsTest):
    """
    General fluorine/PFAS-type predictor with 4 heads sharing one DreaMS +
    ion-mode-concat trunk (Option B fusion, same as HalogenDetectorDreamsIonModeFFN):

      Head 1 (has_f):  binary, F or not.
      Head 2 (cf2):    binary, isolated CF2 present.
      Head 3 (cf3):    binary, isolated CF3 present.
      Head 4 (chain):  binary, chain PFAS present.

    Flat multi-label design: every head is trained on every example
    unconditionally (no masking by any other head's label), so multiple
    heads can fire positive on the same example. This replaces an earlier
    hierarchical/masked design (has_f -> oecd_pfas -> subtype[cf2,cf3,chain],
    each downstream head's loss masked to the upstream head's
    true-positive subset) per the project mentor's suggestion to frame
    this as flat multi-class multi-label classification rather than a
    cascade of conditional classifiers.

    Extends HalogenDetectorDreamsTest (not MassSpecGymModel directly) per
    explicit choice -- reuses its DreaMS backbone loading / random_init
    ablation support from __init__, but overrides forward/step/
    on_batch_end/metrics entirely, since the parent's single-binary-task
    structure doesn't fit a 4-head model.
    """

    def __init__(self, ion_mode_vocab_size: int = 3, hidden_dim: int = 128,
                 loss_weights: tuple = (1.0, 1.0, 1.0, 1.0),
                 enable_calibration_reporting: bool = True,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ion_mode_vocab_size = ion_mode_vocab_size
        self.hidden_dim = hidden_dim
        self.loss_weights = loss_weights  # order: (has_f, cf2, cf3, chain) -- matches TASKS
        self.enable_calibration_reporting = enable_calibration_reporting

        # Replace the parent's single Linear(1024,1) head + single metric
        # trio with the shared trunk + 4 heads + per-head metrics.
        del self.lin_out
        del self.train_precision, self.train_recall, self.train_accuracy
        del self.val_precision, self.val_recall, self.val_accuracy

        self.fc_shared = nn.Linear(1024 + ion_mode_vocab_size, hidden_dim)
        self.head_has_f = nn.Linear(hidden_dim, 1)
        self.head_cf2 = nn.Linear(hidden_dim, 1)
        self.head_cf3 = nn.Linear(hidden_dim, 1)
        self.head_chain = nn.Linear(hidden_dim, 1)
        for layer in [self.fc_shared, self.head_has_f, self.head_cf2, self.head_cf3, self.head_chain]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

        # NOTE: keyed by two separate ModuleDicts (not one nested under
        # "train"/"val" stage keys) because "train" collides with
        # nn.Module's own .train() method name -- nn.ModuleDict.add_module
        # raises if a key shadows an existing attribute.
        def _make_metric_dict():
            return nn.ModuleDict({
                f"{task}_{metric_name}": metric_cls()
                for task in TASKS
                for metric_name, metric_cls in METRIC_CLASSES.items()
            })
        self.metrics_train = _make_metric_dict()
        self.metrics_val = _make_metric_dict()

    def forward(self, x, ion_mode):
        embedding = self.main_model(x)[:, 0, :]  # [B, 1024]
        ion_mode_onehot = F.one_hot(
            ion_mode.long(), num_classes=self.ion_mode_vocab_size
        ).float()  # [B, k]
        combined = torch.cat([embedding, ion_mode_onehot], dim=1)  # [B, 1024+k]
        shared = F.relu(self.fc_shared(combined))  # [B, hidden_dim] -- the hidden non-linearity
        return {
            "has_f": self.head_has_f(shared).squeeze(1),
            "cf2": self.head_cf2(shared).squeeze(1),
            "cf3": self.head_cf3(shared).squeeze(1),
            "chain": self.head_chain(shared).squeeze(1),
        }

    def step(self, batch: dict, stage: Stage) -> dict:
        x = batch["spec"]
        ion_mode = batch["ion_mode"]
        targets = {
            "has_f": batch["has_f"].float(),
            "cf2": batch["has_isolated_cf2"].float(),
            "cf3": batch["has_isolated_cf3"].float(),
            "chain": batch["has_chain_pfas"].float(),
        }

        logits = self.forward(x, ion_mode)

        # Flat multi-label: every head's loss is a plain full-batch BCE,
        # unmasked -- no head's label gates another's loss.
        losses = {
            task: F.binary_cross_entropy_with_logits(logits[task], targets[task], reduction="mean")
            for task in TASKS
        }

        weights = dict(zip(TASKS, self.loss_weights))
        loss = sum(weights[task] * losses[task] for task in TASKS)

        return {
            "loss": loss,
            **{f"loss_{task}": losses[task].detach() for task in TASKS},
        }

    def on_batch_end(self, outputs: dict, batch: dict, batch_idx: int, stage: Stage) -> None:
        x = batch["spec"]
        ion_mode = batch["ion_mode"]
        true_labels = {
            "has_f": batch["has_f"].long(),
            "cf2": batch["has_isolated_cf2"].long(),
            "cf3": batch["has_isolated_cf3"].long(),
            "chain": batch["has_chain_pfas"].long(),
        }

        logits = self.forward(x, ion_mode)
        pred_labels = {task: (torch.sigmoid(logits[task]) >= self.threshold).long() for task in TASKS}

        m = self.metrics_train if stage.to_pref() == "train_" else self.metrics_val
        for task in TASKS:
            m[f"{task}_precision"].update(pred_labels[task], true_labels[task])
            m[f"{task}_recall"].update(pred_labels[task], true_labels[task])
            m[f"{task}_accuracy"].update(pred_labels[task], true_labels[task])

        if stage.to_pref() == "val_":
            # Collect predicted probability + true label for every task,
            # unconditionally, over the whole val set -- feeds the full
            # PR-table reporting below.
            for task in TASKS:
                probs = torch.sigmoid(logits[task])
                self.all_predicted_probs[task].extend(probs.detach().cpu().numpy().tolist())
                self.all_true_labels[task].extend(true_labels[task].detach().cpu().numpy().tolist())

            identifiers = batch.get("identifier", ["NA"] * len(true_labels["has_f"]))
            self.all_identifiers.extend(identifiers)
            ion_modes = batch.get("ion_mode", None)
            if ion_modes is not None:
                self.all_ion_modes.extend(ion_modes.detach().cpu().numpy().tolist())
            else:
                self.all_ion_modes.extend([None] * len(true_labels["has_f"]))

        self.log_dict(
            {
                f"{stage.to_pref()}/loss": outputs["loss"],
                **{f"{stage.to_pref()}/loss_{task}": outputs[f"loss_{task}"] for task in TASKS},
            },
            prog_bar=True,
            on_epoch=True,
            batch_size=self.batch_size,
        )

    def _reset_metrics_train(self):
        for metric in self.metrics_train.values():
            metric.reset()

    def _reset_metrics_val(self):
        for metric in self.metrics_val.values():
            metric.reset()
        self.all_predicted_probs = {task: [] for task in TASKS}
        self.all_true_labels = {task: [] for task in TASKS}
        self.all_identifiers = []
        self.all_ion_modes = []

    def _compute_and_log_epoch_metrics(self, stage_key: str, log_prefix: str) -> None:
        m = self.metrics_train if stage_key == "train" else self.metrics_val
        log_dict = {}
        for task in TASKS:
            precision = m[f"{task}_precision"].compute()
            recall = m[f"{task}_recall"].compute()
            accuracy = m[f"{task}_accuracy"].compute()
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) != 0 else torch.tensor(0.0)
            log_dict[f"{log_prefix}/{task}_precision"] = precision
            log_dict[f"{log_prefix}/{task}_recall"] = recall
            log_dict[f"{log_prefix}/{task}_accuracy"] = accuracy
            log_dict[f"{log_prefix}/{task}_f1"] = f1
        self.log_dict(log_dict, prog_bar=True, on_epoch=True, on_step=False)

    def on_train_epoch_end(self) -> None:
        self._compute_and_log_epoch_metrics("train", "train_")

    def on_validation_epoch_end(self) -> None:
        self._compute_and_log_epoch_metrics("val", "val_")

        if len(self.all_predicted_probs["has_f"]) == 0:
            return

        ion_modes = np.array(self.all_ion_modes, dtype=object)
        has_ion_mode = (ion_modes != None).any()  # noqa: E711 (elementwise None check)
        seed_dir = self._get_seed_output_dir()  # inherited from HalogenDetectorDreamsTest

        for task in TASKS:
            y_true = np.array(self.all_true_labels[task])
            y_prob = np.array(self.all_predicted_probs[task])

            # Flat model: every head is a top-level, unconditional
            # prediction -- no upstream gate, so there's only ever one PR
            # table per task (unlike the old hierarchical model, which
            # needed separate cascaded/true-pipeline variants to account
            # for upstream gating).
            df_thresh = self._compute_pr_table(y_true, y_prob)
            print(f"\n=== [{task}] Precision / Recall / Accuracy / F1 / TPR / FPR by Threshold "
                  f"(full val set, n={len(y_true)}) ===")
            print(df_thresh.to_string(index=False))
            df_thresh.to_csv(os.path.join(seed_dir, f"pr_table_{task}_{self.seed}.csv"), index=False)

            if has_ion_mode:
                for mode_idx, mode_name in ION_MODE_NAMES.items():
                    mask = (ion_modes == mode_idx)
                    n = int(mask.sum())
                    if n == 0:
                        continue
                    df_mode = self._compute_pr_table(y_true[mask], y_prob[mask])
                    out_pth = os.path.join(seed_dir, f"pr_table_{task}_ion_mode_{mode_name}_{self.seed}.csv")
                    df_mode.to_csv(out_pth, index=False)
                    print(f"Wrote per-mode PR table for [{task}] {mode_name} mode (n={n}) to {out_pth}")

        # Per-example prediction dump -- enables offline failure-mode
        # analysis (FP/FN characterization per head, cross-head
        # intersection questions like "when cf2 misses, does has_f still
        # catch it") without retraining. `identifier` joins back to the
        # source TSV for smiles/inchikey/precursor_mz/etc. Predicted
        # labels use each head's own best-F1 threshold (PER_TASK_THRESHOLDS),
        # not the shared self.threshold used for training-time metrics.
        pred_data = {
            "identifier": self.all_identifiers,
            "ion_mode": self.all_ion_modes,
        }
        for task in TASKS:
            y_true_task = np.array(self.all_true_labels[task])
            y_prob_task = np.array(self.all_predicted_probs[task])
            pred_data[f"true_{task}"] = y_true_task
            pred_data[f"prob_{task}"] = y_prob_task
            pred_data[f"pred_{task}"] = (y_prob_task >= PER_TASK_THRESHOLDS[task]).astype(int)
        df_val_predictions = pd.DataFrame(pred_data)
        val_pred_pth = os.path.join(seed_dir, f"val_predictions_{self.seed}.csv")
        df_val_predictions.to_csv(val_pred_pth, index=False)
        print(f"Wrote per-example validation predictions ({len(df_val_predictions)} rows) to {val_pred_pth}")

        # Optional: derive is_oecd_pfas = cf2 OR cf3 OR chain, purely for
        # reporting -- NOT a trained head, no loss/metric. Useful for
        # comparing against the earlier hierarchical model's dedicated
        # oecd_pfas head. Probabilistic OR (not thresholded) so the PR
        # sweep stays meaningful across the full 0.0-1.0 threshold range.
        prob_cf2 = np.array(self.all_predicted_probs["cf2"])
        prob_cf3 = np.array(self.all_predicted_probs["cf3"])
        prob_chain = np.array(self.all_predicted_probs["chain"])
        derived_oecd_prob = 1 - (1 - prob_cf2) * (1 - prob_cf3) * (1 - prob_chain)

        true_cf2 = np.array(self.all_true_labels["cf2"])
        true_cf3 = np.array(self.all_true_labels["cf3"])
        true_chain = np.array(self.all_true_labels["chain"])
        derived_oecd_true = ((true_cf2 == 1) | (true_cf3 == 1) | (true_chain == 1)).astype(int)

        df_derived = self._compute_pr_table(derived_oecd_true, derived_oecd_prob)
        out_pth = os.path.join(seed_dir, f"pr_table_derived_oecd_pfas_{self.seed}.csv")
        df_derived.to_csv(out_pth, index=False)
        print(f"\n=== [derived_oecd_pfas = cf2 OR cf3 OR chain, NOT a trained head] "
              f"Precision / Recall / Accuracy / F1 / TPR / FPR by Threshold (n={len(derived_oecd_true)}) ===")
        print(df_derived.to_string(index=False))
        print(f"Wrote derived oecd_pfas PR table to {out_pth}")

        if self.enable_calibration_reporting:
            self._save_combined_calibration_figure()
        else:
            print("\n[INFO] Calibration curve / score distribution reporting disabled "
                  "(enable_calibration_reporting=False) -- skipping.")

    def _save_combined_calibration_figure(self) -> None:
        """
        One combined figure, 4 rows (one per task) x 2 cols (calibration
        curve + score distribution), evaluated over the full val set
        unconditionally for every task -- generalizes
        HalogenDetectorDreamsTest.save_calibration_curve (single-task) to
        all 4 binary tasks. Per-task CSVs are still saved individually.
        """
        seed_dir = self._get_seed_output_dir()  # inherited from HalogenDetectorDreamsTest
        fig, axes = plt.subplots(len(TASKS), 2, figsize=(12, 5 * len(TASKS)))
        for row, task in enumerate(TASKS):
            y_true = np.array(self.all_true_labels[task])
            y_prob = np.array(self.all_predicted_probs[task])

            try:
                fraction_of_positives, mean_predicted_prob = calibration_curve(
                    y_true, y_prob, n_bins=10, strategy='uniform'
                )
            except ValueError as e:
                print(f"[WARNING] Could not compute calibration curve for task '{task}' "
                      f"(likely only one class present in this val set): {e}")
                fraction_of_positives, mean_predicted_prob = np.array([]), np.array([])

            pd.DataFrame({
                'mean_predicted_prob': mean_predicted_prob,
                'fraction_of_positives': fraction_of_positives,
            }).to_csv(os.path.join(seed_dir, f"calibration_curve_{task}_{self.seed}.csv"), index=False)

            pd.DataFrame({
                'predicted_prob': y_prob,
                'true_label': y_true,
            }).to_csv(os.path.join(seed_dir, f"score_distribution_{task}_{self.seed}.csv"), index=False)

            ax_cal = axes[row, 0]
            ax_cal.plot(mean_predicted_prob, fraction_of_positives,
                        marker='o', color='steelblue', lw=2, label=task)
            ax_cal.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly calibrated')
            ax_cal.set_xlabel('Mean Predicted Probability')
            ax_cal.set_ylabel('Fraction of Positives')
            ax_cal.set_title(f'Calibration Curve: {task}')
            ax_cal.legend(loc='upper left')

            ax_dist = axes[row, 1]
            ax_dist.hist(y_prob[y_true == 0], bins=20, alpha=0.6, color='steelblue', label='negative')
            ax_dist.hist(y_prob[y_true == 1], bins=20, alpha=0.6, color='tomato', label='positive')
            ax_dist.set_xlabel('Predicted Probability')
            ax_dist.set_ylabel('Count')
            ax_dist.set_title(f'Score Distribution: {task}')
            ax_dist.legend()

        plt.tight_layout()
        out_pth = os.path.join(seed_dir, f"calibration_curve_multihead_{self.seed}.png")
        plt.savefig(out_pth, dpi=200)
        plt.close(fig)
        print(f"\nSaved combined calibration figure to {out_pth}")
