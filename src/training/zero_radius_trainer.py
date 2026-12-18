from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .supervised import LabeledDataset, TimeSeriesAugmentations, _state_dict_to_cpu
from .ac_ecos import GradientList, gradient_cosine, gradient_norm
from .alignment_trainer import AlignmentCalibratedTrainer


class ZeroRadiusDirectTrainer(AlignmentCalibratedTrainer):
    """Direct updates for zero-radius ECOS."""

    def __init__(
        self,
        *args: Any,
        experiment_variant: str,
        first_gradient_scope: str = "input",
        match_adversarial_parameter_gradient: bool = False,
        input_gradient_source: str = "joint",
        use_positive_second: bool = True,
        joint_reliable_weight: float = 0.0,
        force_clean_only: bool = False,
        force_reliable_l1: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            *args,
            optimizer_variant="fixed_low",
            fixed_low_multiplier=0.0,
            **kwargs,
        )
        if first_gradient_scope not in {"full", "input", "none"}:
            raise ValueError("first_gradient_scope must be full, input or none.")
        if input_gradient_source not in {"joint", "original", "positive"}:
            raise ValueError(
                "input_gradient_source must be joint, original or positive."
            )
        self.experiment_variant = str(experiment_variant)
        self.first_gradient_scope = first_gradient_scope
        self.match_adversarial_parameter_gradient = bool(
            match_adversarial_parameter_gradient
        )
        self.input_gradient_source = input_gradient_source
        self.use_positive_second = bool(use_positive_second)
        self.joint_reliable_weight = max(0.0, float(joint_reliable_weight))
        self.force_clean_only = bool(force_clean_only)
        self.force_reliable_l1 = bool(force_reliable_l1)
        self._runtime_seconds = 0.0

    def _input_gradient_only(
        self,
        xb: torch.Tensor,
        yb: torch.Tensor,
        l1_criterion: nn.Module,
        mse_criterion: nn.Module,
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        original_loss, positive_loss, reliable_loss = self._fixed_loss_components(
            xb,
            yb,
            l1_criterion,
            mse_criterion,
            epoch,
            use_mse_calibration_for_main=False,
        )
        if self.input_gradient_source == "original":
            source_loss = original_loss
        elif self.input_gradient_source == "positive":
            source_loss = positive_loss
        else:
            source_loss = reliable_loss
        gradient = torch.autograd.grad(
            source_loss,
            xb,
            retain_graph=False,
            allow_unused=True,
        )[0]
        if gradient is None:
            gradient = torch.zeros_like(xb)
        gradient = gradient.detach()
        return gradient, {
            "input_gradient_abs_mean": float(gradient.abs().mean().item()),
            "first_parameter_gradient_norm": 0.0,
            "original_positive_cosine": float("nan"),
            "positive_original_norm_ratio": float("nan"),
        }

    def _branch_loss(
        self,
        xb: torch.Tensor,
        yb: torch.Tensor,
        l1_criterion: nn.Module,
        mse_criterion: nn.Module,
        epoch: int,
        *,
        calibrated: bool,
    ) -> torch.Tensor:
        if self.use_positive_second:
            return self._compute_train_loss(
                xb,
                yb,
                l1_criterion,
                mse_criterion,
                epoch,
                use_mse_calibration_for_main=calibrated,
            )
        prediction, _ = self.network(xb)
        return self._main_task_loss(
            prediction,
            yb,
            l1_criterion,
            mse_criterion,
            epoch,
            use_mse_calibration_for_main=calibrated,
        )

    def _custom_second_loss(
        self,
        xb: torch.Tensor,
        xb_adv: torch.Tensor,
        yb: torch.Tensor,
        l1_criterion: nn.Module,
        mse_criterion: nn.Module,
        epoch: int,
    ) -> Tuple[torch.Tensor, float, float]:
        clean_weight = max(0.0, float(self.clean_second_weight))
        adversarial_weight = max(0.0, float(self.adv_second_weight))
        if self.force_clean_only or not self.use_input_adv or self.adv_epsilon <= 0:
            clean_weight, adversarial_weight = 1.0, 0.0
        total = clean_weight + adversarial_weight
        if total <= 0:
            clean_weight, adversarial_weight, total = 1.0, 0.0, 1.0
        clean_fraction = clean_weight / total
        adversarial_fraction = adversarial_weight / total
        clean_loss: Optional[torch.Tensor] = None
        adversarial_loss: Optional[torch.Tensor] = None
        if clean_fraction > 0:
            clean_loss = self._branch_loss(
                xb.detach(),
                yb,
                l1_criterion,
                mse_criterion,
                epoch,
                calibrated=True,
            )
        if adversarial_fraction > 0:
            adversarial_loss = self._branch_loss(
                xb_adv,
                yb,
                l1_criterion,
                mse_criterion,
                epoch,
                calibrated=True,
            )
        if clean_loss is None:
            assert adversarial_loss is not None
            second_loss = adversarial_loss
        elif adversarial_loss is None:
            second_loss = clean_loss
        else:
            second_loss = (
                clean_fraction * clean_loss
                + adversarial_fraction * adversarial_loss
            )
        if self.joint_reliable_weight > 0:
            reliable_loss = self._compute_train_loss(
                xb.detach(),
                yb,
                l1_criterion,
                mse_criterion,
                epoch,
                use_mse_calibration_for_main=False,
            )
            weight = self.joint_reliable_weight
            second_loss = (second_loss + weight * reliable_loss) / (1.0 + weight)
        return second_loss, clean_fraction, adversarial_fraction

    def _record_direct(self, metrics: Dict[str, float]) -> None:
        self._record(metrics)

    def fine_tune(
        self,
        x: Any,
        y: Any,
        x_val: Optional[Any] = None,
        y_val: Optional[Any] = None,
        restore_best: bool = True,
        eval_every: int = 1,
        early_stopping_patience: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
        x_test: Optional[Any] = None,
        y_test: Optional[Any] = None,
    ) -> None:
        self._optimizer_metric_sums = {}
        self._optimizer_metric_squares = {}
        self._optimizer_metric_counts = {}
        if x_val is None or y_val is None:
            raise ValueError("Zero-radius training requires a validation set.")
        if x_test is not None or y_test is not None:
            raise ValueError("Test data must not be passed into fine_tune().")

        parameters = self._trainable_parameters()
        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        l1_criterion = nn.L1Loss().to(self.device)
        mse_criterion = nn.MSELoss().to(self.device)
        loader = DataLoader(
            LabeledDataset(x, y),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
        )
        self.network.to(self.device).train()

        best_val_mse = float("inf")
        best_val_mae = float("inf")
        best_epoch = -1
        best_state = _state_dict_to_cpu(self.network)
        epochs_without_improvement = 0
        eval_every = max(1, int(eval_every))
        run_start = time.perf_counter()

        for epoch in tqdm(range(self.num_epochs), desc="[Zero-Rho Direct Fine-tuning]"):
            losses: List[float] = []
            epoch_start = time.perf_counter()
            for xb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                if self.use_preprocessing:
                    xb = TimeSeriesAugmentations.preprocess_series(xb)
                optimizer.zero_grad(set_to_none=True)

                input_metrics: Dict[str, float] = {
                    "input_gradient_abs_mean": 0.0,
                    "first_parameter_gradient_norm": 0.0,
                    "original_positive_cosine": float("nan"),
                    "positive_original_norm_ratio": float("nan"),
                }
                xb_adv = xb.detach()
                discarded_adv_gradient_norm = 0.0
                reliable_adversarial_cosine = float("nan")
                reliable_gradient: Optional[GradientList] = None

                if self.force_reliable_l1:
                    total_loss = self._compute_train_loss(
                        xb.detach(),
                        yb,
                        l1_criterion,
                        mse_criterion,
                        epoch,
                        use_mse_calibration_for_main=False,
                    )
                    clean_fraction, adversarial_fraction = 1.0, 0.0
                else:
                    if self.use_input_adv and self.adv_epsilon > 0:
                        xb_first = xb.detach().clone().requires_grad_(True)
                        if self.first_gradient_scope == "full":
                            (
                                _,
                                _,
                                reliable_gradient,
                                input_gradient,
                                original_positive_cosine,
                                positive_original_norm_ratio,
                            ) = self._reliable_gradient_and_input_gradient(
                                xb_first,
                                yb,
                                l1_criterion,
                                mse_criterion,
                                epoch,
                                parameters,
                            )
                            input_metrics = {
                                "input_gradient_abs_mean": float(
                                    input_gradient.abs().mean().item()
                                ),
                                "first_parameter_gradient_norm": float(
                                    gradient_norm(reliable_gradient).item()
                                ),
                                "original_positive_cosine": original_positive_cosine,
                                "positive_original_norm_ratio": positive_original_norm_ratio,
                            }
                        elif self.first_gradient_scope == "input":
                            input_gradient, input_metrics = self._input_gradient_only(
                                xb_first,
                                yb,
                                l1_criterion,
                                mse_criterion,
                                epoch,
                            )
                        else:
                            input_gradient = torch.zeros_like(xb_first)
                        xb_adv = self._adversarial_input_from_gradient(
                            xb_first, input_gradient
                        )

                        if self.match_adversarial_parameter_gradient:
                            _, _, adversarial_total = self._fixed_loss_components(
                                xb_adv,
                                yb,
                                l1_criterion,
                                mse_criterion,
                                epoch,
                                use_mse_calibration_for_main=False,
                            )
                            adversarial_gradient = self._parameter_gradient(
                                adversarial_total, parameters
                            )
                            discarded_adv_gradient_norm = float(
                                gradient_norm(adversarial_gradient).item()
                            )
                            if reliable_gradient is not None:
                                reliable_adversarial_cosine = float(
                                    gradient_cosine(
                                        reliable_gradient,
                                        adversarial_gradient,
                                        eps=self.gradient_eps,
                                    ).item()
                                )

                    total_loss, clean_fraction, adversarial_fraction = (
                        self._custom_second_loss(
                            xb,
                            xb_adv,
                            yb,
                            l1_criterion,
                            mse_criterion,
                            epoch,
                        )
                    )

                total_loss.backward()
                grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(
                    parameters, max_norm=float(self.grad_clip_norm)
                )
                optimizer.step()
                losses.append(float(total_loss.item()))

                delta = xb_adv.detach() - xb.detach()
                self._record_direct(
                    {
                        **input_metrics,
                        "discarded_adversarial_parameter_gradient_norm": discarded_adv_gradient_norm,
                        "reliable_adversarial_cosine": reliable_adversarial_cosine,
                        "adversarial_delta_abs_mean": float(delta.abs().mean().item()),
                        "adversarial_delta_linf": float(delta.abs().max().item()),
                        "clean_second_fraction": clean_fraction,
                        "adversarial_second_fraction": adversarial_fraction,
                        "joint_reliable_weight": self.joint_reliable_weight,
                        "second_positive_enabled": float(self.use_positive_second),
                        "grad_norm_before_clip": float(grad_norm_before_clip.item()),
                    }
                )

            train_loss = float(np.mean(losses))
            epoch_seconds = time.perf_counter() - epoch_start
            self._record_direct({"epoch_seconds": epoch_seconds})
            loss_mode = (
                "L1-only"
                if self.force_reliable_l1
                else (
                    "Second-L1+MSE"
                    if self._is_mse_calibration_epoch(epoch)
                    else "Second-L1"
                )
            )
            should_evaluate = epoch % eval_every == 0 or epoch == self.num_epochs - 1
            if should_evaluate:
                val_mse, val_mae = self._evaluate(x_val, y_val)
                print(
                    "[Zero-Rho Direct Epoch %d] variant=%s | Loss Mode: %s | "
                    "Train Loss: %.6f | Val MSE: %.6f | Val MAE: %.6f | "
                    "Epoch sec: %.2f"
                    % (
                        epoch,
                        self.experiment_variant,
                        loss_mode,
                        train_loss,
                        val_mse,
                        val_mae,
                        epoch_seconds,
                    )
                )
                if val_mse < best_val_mse:
                    best_val_mse, best_val_mae, best_epoch = val_mse, val_mae, epoch
                    best_state = _state_dict_to_cpu(self.network)
                    epochs_without_improvement = 0
                    print(
                        "[Best Validation Model Updated] Epoch %d, Val MSE: %.6f, Val MAE: %.6f"
                        % (epoch, val_mse, val_mae)
                    )
                else:
                    epochs_without_improvement += 1
                if (
                    early_stopping_patience is not None
                    and epochs_without_improvement >= int(early_stopping_patience)
                ):
                    print(
                        "[Early Stopping] No validation improvement for %d checks."
                        % int(early_stopping_patience)
                    )
                    break
            else:
                print(
                    "[Zero-Rho Direct Epoch %d] variant=%s | Loss Mode: %s | "
                    "Train Loss: %.6f | Epoch sec: %.2f"
                    % (
                        epoch,
                        self.experiment_variant,
                        loss_mode,
                        train_loss,
                        epoch_seconds,
                    )
                )

        self._runtime_seconds = time.perf_counter() - run_start
        self._record_direct({"total_runtime_seconds": self._runtime_seconds})
        self.best_state_dict = best_state
        self.best_epoch = best_epoch
        self.best_val_mse = best_val_mse
        self.best_val_mae = best_val_mae
        if restore_best:
            self.network.load_state_dict(best_state)
            self.network.to(self.device)
            print(
                "[Restore Best Validation Model] Best Epoch: %d, Best Val MSE: %.6f, Best Val MAE: %.6f"
                % (best_epoch, best_val_mse, best_val_mae)
            )

        if checkpoint_path is not None:
            path = Path(checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "best_epoch": best_epoch,
                    "best_val_mse": best_val_mse,
                    "best_val_mae": best_val_mae,
                    "experiment_variant": self.experiment_variant,
                    "optimizer_diagnostics": self.optimizer_diagnostics(),
                    "runtime_seconds": self._runtime_seconds,
                    "model_config": self.network.model_config(),
                },
                path,
            )
            print("[Checkpoint Saved] %s" % path)

    def runtime_seconds(self) -> float:
        return float(self._runtime_seconds)
