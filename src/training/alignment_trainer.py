from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .supervised import LabeledDataset, TimeSeriesAugmentations, Trainer, _state_dict_to_cpu
from .ac_ecos import (
    ACECOS,
    GradientList,
    add_gradients,
    alignment_to_disagreement,
    calibrated_rho_multiplier,
    gradient_cosine,
    gradient_norm,
)


AC_ECOS_VARIANTS: Dict[str, Dict[str, bool]] = {
    "ecos": {"explicit": False, "fixed": False, "global": False, "horizon": False, "ema": False},
    "fixed_low": {"explicit": True, "fixed": True, "global": False, "horizon": False, "ema": False},
    "align_rho": {"explicit": True, "fixed": False, "global": True, "horizon": False, "ema": False},
    "horizon_rho": {"explicit": True, "fixed": False, "global": False, "horizon": True, "ema": False},
    "full": {"explicit": True, "fixed": False, "global": False, "horizon": True, "ema": True},
}


class AlignmentCalibratedTrainer(Trainer):
    """Fine-tune with an alignment-calibrated ECOS radius."""

    def __init__(
        self,
        *args,
        optimizer_variant: str = "full",
        fixed_low_multiplier: float = 0.79,
        rho_alignment_shrink: float = 0.50,
        rho_multiplier_min: float = 0.50,
        horizon_bins: int = 4,
        horizon_dispersion_weight: float = 0.25,
        alignment_ema_beta: float = 0.90,
        horizon_alignment_interval: int = 1,
        gradient_eps: float = 1e-12,
        **kwargs,
    ) -> None:
        if optimizer_variant not in AC_ECOS_VARIANTS:
            raise ValueError(
                f"Unknown AC-ECOS variant '{optimizer_variant}'. "
                f"Available: {list(AC_ECOS_VARIANTS)}"
            )
        super().__init__(*args, **kwargs)
        self.optimizer_variant = optimizer_variant
        self.optimizer_flags = dict(AC_ECOS_VARIANTS[optimizer_variant])
        self.fixed_low_multiplier = min(1.0, max(0.0, float(fixed_low_multiplier)))
        self.rho_alignment_shrink = max(0.0, float(rho_alignment_shrink))
        self.rho_multiplier_min = min(1.0, max(0.0, float(rho_multiplier_min)))
        self.horizon_bins = max(1, int(horizon_bins))
        self.horizon_dispersion_weight = max(0.0, float(horizon_dispersion_weight))
        self.alignment_ema_beta = min(0.9999, max(0.0, float(alignment_ema_beta)))
        self.horizon_alignment_interval = max(1, int(horizon_alignment_interval))
        self.gradient_eps = max(1e-16, float(gradient_eps))
        self._alignment_ema: Optional[float] = None
        self._last_horizon_payload: Optional[Dict[str, float]] = None
        self._optimizer_metric_sums: Dict[str, float] = {}
        self._optimizer_metric_squares: Dict[str, float] = {}
        self._optimizer_metric_counts: Dict[str, int] = {}

    def _record(self, metrics: Dict[str, float | torch.Tensor]) -> None:
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = float(value.detach().mean().item())
            value = float(value)
            if not np.isfinite(value):
                continue
            self._optimizer_metric_sums[key] = self._optimizer_metric_sums.get(key, 0.0) + value
            self._optimizer_metric_squares[key] = self._optimizer_metric_squares.get(key, 0.0) + value * value
            self._optimizer_metric_counts[key] = self._optimizer_metric_counts.get(key, 0) + 1

    def optimizer_diagnostics(self) -> Dict[str, float]:
        output: Dict[str, float] = {}
        for key, total in self._optimizer_metric_sums.items():
            count = max(1, self._optimizer_metric_counts[key])
            mean = total / count
            square_mean = self._optimizer_metric_squares[key] / count
            output[key] = mean
            output[f"{key}_std"] = max(0.0, square_mean - mean * mean) ** 0.5
        return output

    def _trainable_parameters(self) -> List[torch.nn.Parameter]:
        return [parameter for parameter in self.network.parameters() if parameter.requires_grad]

    @staticmethod
    def _replace_none_with_zeros(
        parameters: Sequence[torch.nn.Parameter],
        gradients: Sequence[Optional[torch.Tensor]],
    ) -> GradientList:
        return [
            torch.zeros_like(parameter) if gradient is None else gradient.detach()
            for parameter, gradient in zip(parameters, gradients)
        ]

    def _fixed_loss_components(
        self,
        xb: torch.Tensor,
        yb: torch.Tensor,
        l1_criterion: nn.Module,
        mse_criterion: nn.Module,
        epoch: int,
        *,
        use_mse_calibration_for_main: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        original_prediction, _ = self.network(xb)
        original_loss = self._main_task_loss(
            original_prediction,
            yb,
            l1_criterion,
            mse_criterion,
            epoch,
            use_mse_calibration_for_main,
        )
        if not self.use_positive_aux or self.positive_loss_weight <= 0:
            zero = torch.zeros((), device=xb.device, dtype=xb.dtype)
            return original_loss, zero, original_loss
        positive_prediction, _ = self.network(self._make_positive_sample(xb))
        positive_loss = l1_criterion(positive_prediction, yb)
        return original_loss, positive_loss, original_loss + self.positive_loss_weight * positive_loss

    def _reliable_gradient_and_input_gradient(
        self,
        xb: torch.Tensor,
        yb: torch.Tensor,
        l1_criterion: nn.Module,
        mse_criterion: nn.Module,
        epoch: int,
        parameters: Sequence[torch.nn.Parameter],
    ) -> Tuple[GradientList, GradientList, GradientList, torch.Tensor, float, float]:
        original_loss, positive_loss, _ = self._fixed_loss_components(
            xb,
            yb,
            l1_criterion,
            mse_criterion,
            epoch,
            use_mse_calibration_for_main=False,
        )
        targets: List[torch.Tensor] = [xb, *parameters]
        original_all = torch.autograd.grad(
            original_loss,
            targets,
            retain_graph=self.use_positive_aux and self.positive_loss_weight > 0,
            allow_unused=True,
        )
        original_input = torch.zeros_like(xb) if original_all[0] is None else original_all[0].detach()
        original_gradients = self._replace_none_with_zeros(parameters, original_all[1:])
        if self.use_positive_aux and self.positive_loss_weight > 0:
            positive_all = torch.autograd.grad(
                positive_loss,
                targets,
                retain_graph=False,
                allow_unused=True,
            )
            positive_input = torch.zeros_like(xb) if positive_all[0] is None else positive_all[0].detach()
            positive_gradients = self._replace_none_with_zeros(parameters, positive_all[1:])
        else:
            positive_input = torch.zeros_like(xb)
            positive_gradients = [torch.zeros_like(parameter) for parameter in parameters]
        reliable_gradient = add_gradients(
            original_gradients,
            positive_gradients,
            right_scale=self.positive_loss_weight,
        )
        input_gradient = original_input + self.positive_loss_weight * positive_input
        original_positive_cosine = float(
            gradient_cosine(original_gradients, positive_gradients, eps=self.gradient_eps).item()
        )
        positive_original_norm_ratio = float(
            (
                gradient_norm(positive_gradients)
                / gradient_norm(original_gradients).clamp_min(self.gradient_eps)
            ).item()
        )
        return (
            original_gradients,
            positive_gradients,
            reliable_gradient,
            input_gradient,
            original_positive_cosine,
            positive_original_norm_ratio,
        )

    def _adversarial_input_from_gradient(
        self, xb: torch.Tensor, input_gradient: torch.Tensor
    ) -> torch.Tensor:
        if self.adv_epsilon <= 0:
            return xb.detach()
        scale = input_gradient.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        normalized = input_gradient / scale
        if self.adv_clip > 0:
            normalized = normalized.clamp(-self.adv_clip, self.adv_clip)
        return xb.detach() + self.adv_epsilon * normalized

    def _parameter_gradient(
        self, loss: torch.Tensor, parameters: Sequence[torch.nn.Parameter]
    ) -> GradientList:
        gradients = torch.autograd.grad(
            loss, parameters, retain_graph=False, allow_unused=True
        )
        return self._replace_none_with_zeros(parameters, gradients)

    def _second_step_loss(
        self,
        xb: torch.Tensor,
        xb_adv: torch.Tensor,
        yb: torch.Tensor,
        l1_criterion: nn.Module,
        mse_criterion: nn.Module,
        epoch: int,
    ) -> torch.Tensor:
        if self.use_clean_adv_mix:
            clean_weight = max(0.0, self.clean_second_weight)
            adversarial_weight = max(0.0, self.adv_second_weight)
            total = clean_weight + adversarial_weight
            if total <= 0:
                clean_weight, adversarial_weight, total = 0.0, 1.0, 1.0
            clean_loss = self._compute_train_loss(
                xb.detach(), yb, l1_criterion, mse_criterion, epoch,
                use_mse_calibration_for_main=True,
            )
            adversarial_loss = self._compute_train_loss(
                xb_adv, yb, l1_criterion, mse_criterion, epoch,
                use_mse_calibration_for_main=True,
            )
            return clean_weight / total * clean_loss + adversarial_weight / total * adversarial_loss
        return self._compute_train_loss(
            xb_adv, yb, l1_criterion, mse_criterion, epoch,
            use_mse_calibration_for_main=True,
        )

    def _horizon_slices(self) -> List[Tuple[int, int]]:
        horizon = int(self.network.pred_horizon)
        edges = np.linspace(0, horizon, self.horizon_bins + 1, dtype=int)
        slices: List[Tuple[int, int]] = []
        for start, end in zip(edges[:-1], edges[1:]):
            if end > start:
                slices.append((int(start), int(end)))
        if not slices:
            slices.append((0, horizon))
        return slices

    def _horizon_head_alignment(
        self,
        xb: torch.Tensor,
        xb_adv: torch.Tensor,
        yb: torch.Tensor,
    ) -> Dict[str, float]:
        """Measure gradient alignment on the forecasting head."""
        head_parameters = [parameter for parameter in self.network.linear_forecaster.parameters() if parameter.requires_grad]
        if not head_parameters:
            return {
                "horizon_alignment_mean": 1.0,
                "horizon_alignment_std": 0.0,
                "horizon_disagreement": 0.0,
                "horizon_alignment_computed": 0.0,
            }
        clean_prediction, _ = self.network(xb.detach())
        positive_prediction, _ = self.network(self._make_positive_sample(xb.detach()))
        adversarial_prediction, _ = self.network(xb_adv.detach())
        adversarial_positive_prediction, _ = self.network(self._make_positive_sample(xb_adv.detach()))

        batch = yb.shape[0]
        channels = int(self.network.num_channels)
        horizon = int(self.network.pred_horizon)
        target = yb.reshape(batch, channels, horizon)
        clean_prediction = clean_prediction.reshape(batch, channels, horizon)
        positive_prediction = positive_prediction.reshape(batch, channels, horizon)
        adversarial_prediction = adversarial_prediction.reshape(batch, channels, horizon)
        adversarial_positive_prediction = adversarial_positive_prediction.reshape(batch, channels, horizon)

        cosines: List[float] = []
        slices = self._horizon_slices()
        reliable_losses: List[torch.Tensor] = []
        adversarial_losses: List[torch.Tensor] = []
        for start, end in slices:
            reliable_losses.append(
                (clean_prediction[:, :, start:end] - target[:, :, start:end]).abs().mean()
                + self.positive_loss_weight
                * (positive_prediction[:, :, start:end] - target[:, :, start:end]).abs().mean()
            )
            adversarial_losses.append(
                (adversarial_prediction[:, :, start:end] - target[:, :, start:end]).abs().mean()
                + self.positive_loss_weight
                * (adversarial_positive_prediction[:, :, start:end] - target[:, :, start:end]).abs().mean()
            )

        reliable_gradients: List[GradientList] = []
        for index, loss in enumerate(reliable_losses):
            gradients = torch.autograd.grad(
                loss,
                head_parameters,
                retain_graph=index < len(reliable_losses) - 1,
                allow_unused=True,
            )
            reliable_gradients.append(self._replace_none_with_zeros(head_parameters, gradients))
        for index, loss in enumerate(adversarial_losses):
            gradients = torch.autograd.grad(
                loss,
                head_parameters,
                retain_graph=index < len(adversarial_losses) - 1,
                allow_unused=True,
            )
            adversarial_gradient = self._replace_none_with_zeros(head_parameters, gradients)
            cosine = float(
                gradient_cosine(
                    reliable_gradients[index], adversarial_gradient, eps=self.gradient_eps
                ).item()
            )
            cosines.append(cosine)

        cosine_array = np.asarray(cosines, dtype=np.float64)
        disagreement_array = 1.0 - np.clip(cosine_array, 0.0, 1.0)
        alignment_mean = float(cosine_array.mean())
        alignment_std = float(cosine_array.std())
        disagreement = float(
            np.clip(
                disagreement_array.mean()
                + self.horizon_dispersion_weight * alignment_std,
                0.0,
                1.0,
            )
        )
        payload: Dict[str, float] = {
            "horizon_alignment_mean": alignment_mean,
            "horizon_alignment_std": alignment_std,
            "horizon_disagreement": disagreement,
            "horizon_alignment_computed": 1.0,
        }
        for index, cosine in enumerate(cosines, start=1):
            payload[f"horizon{index}_alignment"] = float(cosine)
        return payload

    def _rho_multiplier(
        self,
        global_disagreement: float,
        horizon_payload: Optional[Dict[str, float]],
    ) -> Tuple[float, float, float]:
        """Return applied multiplier, raw disagreement and smoothed disagreement."""
        if self.optimizer_flags["fixed"]:
            return self.fixed_low_multiplier, float("nan"), float("nan")
        if self.optimizer_flags["global"]:
            disagreement = global_disagreement
        elif self.optimizer_flags["horizon"]:
            if horizon_payload is None:
                disagreement = global_disagreement
            else:
                disagreement = horizon_payload["horizon_disagreement"]
        else:
            disagreement = 0.0

        smoothed = disagreement
        if self.optimizer_flags["ema"]:
            if self._alignment_ema is None:
                self._alignment_ema = disagreement
            else:
                self._alignment_ema = (
                    self.alignment_ema_beta * self._alignment_ema
                    + (1.0 - self.alignment_ema_beta) * disagreement
                )
            smoothed = self._alignment_ema
        multiplier = calibrated_rho_multiplier(
            smoothed,
            shrink=self.rho_alignment_shrink,
            minimum=self.rho_multiplier_min,
        )
        return multiplier, disagreement, smoothed

    def fine_tune(
        self,
        x: Any,
        y: Any,
        x_val: Optional[Any] = None,
        y_val: Optional[Any] = None,
        restore_best: bool = True,
        eval_every: int = 1,
        early_stopping_patience: Optional[int] = None,
        checkpoint_path: Optional[str | Path] = None,
        x_test: Optional[Any] = None,
        y_test: Optional[Any] = None,
    ) -> None:
        self._optimizer_metric_sums = {}
        self._optimizer_metric_squares = {}
        self._optimizer_metric_counts = {}
        self._alignment_ema = None
        self._last_horizon_payload = None

        if self.optimizer_variant == "ecos":
            return super().fine_tune(
                x, y, x_val=x_val, y_val=y_val, restore_best=restore_best,
                eval_every=eval_every,
                early_stopping_patience=early_stopping_patience,
                checkpoint_path=checkpoint_path,
                x_test=x_test, y_test=y_test,
            )
        if x_val is None or y_val is None:
            raise ValueError("AC-ECOS experiments require a validation set.")
        if x_test is not None or y_test is not None:
            raise ValueError("Test data must not be passed into fine_tune().")

        parameters = self._trainable_parameters()
        steps_per_epoch = max(1, int(np.ceil(len(x) / self.batch_size)))
        optimizer = ACECOS(
            parameters,
            base_optimizer=torch.optim.AdamW,
            rho=self.rho,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            use_rho_decay=self.use_rho_decay,
            total_steps=self.num_epochs * steps_per_epoch,
            rho_decay_start_ratio=self.rho_decay_start_ratio,
            rho_decay_end_ratio=self.rho_decay_end_ratio,
            rho_min_ratio=self.rho_min_ratio,
            rho_decay_type=self.rho_decay_type,
            grad_clip_norm=self.grad_clip_norm,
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
        global_batch_step = 0

        for epoch in tqdm(range(self.num_epochs), desc="[AC-ECOS Fine-tuning]"):
            losses: List[float] = []
            for xb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                if self.use_preprocessing:
                    xb = TimeSeriesAugmentations.preprocess_series(xb)
                xb_first = xb.detach().clone().requires_grad_(
                    self.use_input_adv and self.adv_epsilon > 0
                )
                (
                    _, _, reliable_gradient, input_gradient,
                    original_positive_cosine, positive_original_norm_ratio,
                ) = self._reliable_gradient_and_input_gradient(
                    xb_first, yb, l1_criterion, mse_criterion, epoch, parameters
                )
                xb_adv = (
                    self._adversarial_input_from_gradient(xb_first, input_gradient)
                    if self.use_input_adv and self.adv_epsilon > 0
                    else xb.detach()
                )

                _, _, adversarial_total = self._fixed_loss_components(
                    xb_adv, yb, l1_criterion, mse_criterion, epoch,
                    use_mse_calibration_for_main=False,
                )
                adversarial_gradient = self._parameter_gradient(adversarial_total, parameters)
                global_alignment = float(
                    gradient_cosine(
                        reliable_gradient, adversarial_gradient, eps=self.gradient_eps
                    ).item()
                )
                global_disagreement = alignment_to_disagreement(global_alignment)

                horizon_payload: Optional[Dict[str, float]] = None
                if self.optimizer_flags["horizon"]:
                    if (
                        self._last_horizon_payload is None
                        or global_batch_step % self.horizon_alignment_interval == 0
                    ):
                        horizon_payload = self._horizon_head_alignment(xb, xb_adv, yb)
                        self._last_horizon_payload = dict(horizon_payload)
                    else:
                        horizon_payload = dict(self._last_horizon_payload)
                        horizon_payload["horizon_alignment_computed"] = 0.0

                rho_multiplier, raw_disagreement, smoothed_disagreement = self._rho_multiplier(
                    global_disagreement, horizon_payload
                )
                perturbed = optimizer.first_step_with_gradients(
                    reliable_gradient,
                    rho_multiplier=rho_multiplier,
                    zero_grad=True,
                )
                if not perturbed:
                    fallback_loss = self._compute_train_loss(
                        xb.detach(), yb, l1_criterion, mse_criterion, epoch,
                        use_mse_calibration_for_main=True,
                    )
                    fallback_loss.backward()
                    optimizer.base_optimizer.step()
                    optimizer.global_step += 1
                    optimizer.zero_grad(set_to_none=True)
                    losses.append(float(fallback_loss.item()))
                    global_batch_step += 1
                    continue

                second_loss = self._second_step_loss(
                    xb, xb_adv, yb, l1_criterion, mse_criterion, epoch
                )
                second_loss.backward()
                effective_rho = float(getattr(optimizer, "last_effective_rho", optimizer._current_rho() * rho_multiplier))
                optimizer.second_step(zero_grad=True)
                losses.append(float(second_loss.item()))

                metrics: Dict[str, float] = {
                    "original_positive_cosine": original_positive_cosine,
                    "positive_original_norm_ratio": positive_original_norm_ratio,
                    "reliable_adversarial_cosine": global_alignment,
                    "global_disagreement": global_disagreement,
                    "rho_disagreement_raw": raw_disagreement,
                    "rho_disagreement_smoothed": smoothed_disagreement,
                    "rho_multiplier": rho_multiplier,
                    "effective_rho": effective_rho,
                    "reliable_gradient_norm": float(gradient_norm(reliable_gradient).item()),
                    "adversarial_gradient_norm": float(gradient_norm(adversarial_gradient).item()),
                }
                if horizon_payload is not None:
                    metrics.update(horizon_payload)
                self._record(metrics)
                global_batch_step += 1

            train_loss = float(np.mean(losses))
            current_rho = optimizer._current_rho()
            loss_mode = "SecondStep-L1+MSE" if self._is_mse_calibration_epoch(epoch) else "L1"
            should_evaluate = epoch % eval_every == 0 or epoch == self.num_epochs - 1
            if should_evaluate:
                val_mse, val_mae = self._evaluate(x_val, y_val)
                print(
                    f"[AC-ECOS Epoch {epoch}] variant={self.optimizer_variant} | "
                    f"Loss Mode: {loss_mode} | rho_base: {current_rho:.6f} | "
                    f"Train Loss: {train_loss:.6f} | Val MSE: {val_mse:.6f} | "
                    f"Val MAE: {val_mae:.6f}"
                )
                if val_mse < best_val_mse:
                    best_val_mse, best_val_mae, best_epoch = val_mse, val_mae, epoch
                    best_state = _state_dict_to_cpu(self.network)
                    epochs_without_improvement = 0
                    print(
                        f"[Best Validation Model Updated] Epoch {epoch}, "
                        f"Val MSE: {val_mse:.6f}, Val MAE: {val_mae:.6f}"
                    )
                else:
                    epochs_without_improvement += 1
                if early_stopping_patience is not None and epochs_without_improvement >= int(early_stopping_patience):
                    print(f"[Early Stopping] No validation improvement for {early_stopping_patience} checks.")
                    break
            else:
                print(
                    f"[AC-ECOS Epoch {epoch}] variant={self.optimizer_variant} | "
                    f"Loss Mode: {loss_mode} | rho_base: {current_rho:.6f} | "
                    f"Train Loss: {train_loss:.6f}"
                )

        self.best_state_dict = best_state
        self.best_epoch = best_epoch
        self.best_val_mse = best_val_mse
        self.best_val_mae = best_val_mae
        if restore_best:
            self.network.load_state_dict(best_state)
            self.network.to(self.device)
            print(
                f"[Restore Best Validation Model] Best Epoch: {best_epoch}, "
                f"Best Val MSE: {best_val_mse:.6f}, Best Val MAE: {best_val_mae:.6f}"
            )

        if checkpoint_path is not None:
            checkpoint_path = Path(checkpoint_path)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "best_epoch": best_epoch,
                    "best_val_mse": best_val_mse,
                    "best_val_mae": best_val_mae,
                    "optimizer_variant": self.optimizer_variant,
                    "optimizer_diagnostics": self.optimizer_diagnostics(),
                    "model_config": self.network.model_config(),
                },
                checkpoint_path,
            )
            print(f"[Checkpoint Saved] {checkpoint_path}")

        diagnostics = self.optimizer_diagnostics()
        if diagnostics:
            selected = [
                "reliable_adversarial_cosine",
                "horizon_alignment_mean",
                "horizon_alignment_std",
                "rho_multiplier",
                "effective_rho",
            ]
            print(
                "[AC-ECOS Diagnostics] "
                + " | ".join(
                    f"{key}={diagnostics[key]:.6f}" for key in selected if key in diagnostics
                )
            )
