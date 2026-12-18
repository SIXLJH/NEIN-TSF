from __future__ import annotations

import copy
import math
import random
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from ..data.batches import LabeledDataset
from ..model import NEINTSF
from .ecos import ECOS


def _resolve_device(device: str | torch.device) -> torch.device:
    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        warnings.warn(
            f"CUDA device '{requested}' was requested but CUDA is unavailable; using CPU.",
            RuntimeWarning,
        )
        return torch.device("cpu")
    return requested


def _state_dict_to_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


class TimeSeriesAugmentations:
    def __init__(
        self,
        noise_std: float = 0.01,
        max_erase_length: int = 300,
        erase_prob: float = 0.1,
        noise_scales: Optional[list[float]] = None,
        min_erase_length: int = 4,
        use_stable_jump: bool = False,
        jump_prob: float = 0.08,
        jump_scale: float = 0.003,
        jump_alpha: float = 1.5,
        jump_clip: float = 0.05,
        jump_width: int = 1,
    ) -> None:
        self.noise_std = float(noise_std)
        self.erase_prob = float(erase_prob)
        self.max_erase_length = int(max_erase_length)
        self.noise_scales = noise_scales or [0.1, 0.05, 0.02]
        self.min_erase_length = int(min_erase_length)
        self.use_stable_jump = bool(use_stable_jump)
        self.jump_prob = float(jump_prob)
        self.jump_scale = float(jump_scale)
        self.jump_alpha = float(jump_alpha)
        self.jump_clip = float(jump_clip)
        self.jump_width = int(jump_width)

    @staticmethod
    def _same_average(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
        kernel_size = max(1, min(int(kernel_size), x.size(-1)))
        if kernel_size == 1:
            return x
        total_pad = kernel_size - 1
        left_pad = total_pad // 2
        right_pad = total_pad - left_pad
        x_pad = F.pad(x, (left_pad, right_pad), mode="replicate")
        return F.avg_pool1d(x_pad, kernel_size=kernel_size, stride=1)

    def stable_jump_noise(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_stable_jump or self.jump_prob <= 0 or self.jump_scale <= 0:
            return x

        x_aug = x.clone()
        batch_size, num_channels, seq_len = x_aug.shape
        jump_width = max(1, min(self.jump_width, seq_len))
        sample_mask = torch.rand(batch_size, device=x.device) < self.jump_prob
        if not bool(sample_mask.any()):
            return x_aug

        alpha = max(0.5, min(self.jump_alpha, 1.95))
        eps = 1e-6
        u = torch.empty(
            batch_size,
            num_channels,
            device=x.device,
            dtype=x.dtype,
        ).uniform_(-math.pi / 2.0 + eps, math.pi / 2.0 - eps)
        w = torch.empty_like(u).exponential_(1.0).clamp_min(eps)
        part1 = torch.sin(alpha * u) / torch.cos(u).clamp_min(eps).pow(1.0 / alpha)
        part2 = (
            torch.cos((1.0 - alpha) * u).clamp_min(eps) / w
        ).pow((1.0 - alpha) / alpha)
        stable_noise = (part1 * part2 * self.jump_scale).clamp(
            min=-self.jump_clip,
            max=self.jump_clip,
        )

        max_start = seq_len - jump_width + 1
        start_times = torch.randint(
            0,
            max(1, max_start),
            (batch_size,),
            device=x.device,
        )
        for sample_idx in torch.nonzero(sample_mask, as_tuple=False).flatten().tolist():
            start_idx = int(start_times[sample_idx].item())
            x_aug[sample_idx, :, start_idx : start_idx + jump_width] += (
                stable_noise[sample_idx].unsqueeze(-1)
            )
        return x_aug

    def add_multiscale_noise(self, x: torch.Tensor) -> torch.Tensor:
        noise = torch.zeros_like(x)
        for index, scale in enumerate(self.noise_scales):
            component = torch.randn_like(x) * (float(scale) * self.noise_std)
            component = self._same_average(component, kernel_size=2 ** (index + 1))
            noise = noise + component
        return x + noise

    def structured_erase(self, x: torch.Tensor) -> torch.Tensor:
        x_aug = x.clone()
        if np.random.rand() >= self.erase_prob:
            return x_aug

        max_length = min(self.max_erase_length, x_aug.size(-1) // 4)
        if max_length < self.min_erase_length:
            return x_aug

        erase_length = int(np.random.randint(self.min_erase_length, max_length + 1))
        max_start = x_aug.size(-1) - erase_length
        start_idx = int(np.random.randint(0, max_start + 1)) if max_start > 0 else 0
        x_aug[:, :, start_idx : start_idx + erase_length] = 0
        return x_aug

    def augment(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stable_jump_noise(x)
        x = self.add_multiscale_noise(x)
        return self.structured_erase(x)

    @staticmethod
    def _linear_interpolate_nan(x: torch.Tensor) -> torch.Tensor:
        if not torch.isnan(x).any():
            return x

        original_shape = x.shape
        flat = x.reshape(-1, x.size(-1)).clone()
        all_indices = torch.arange(x.size(-1), device=x.device)

        for row_idx in range(flat.size(0)):
            row = flat[row_idx]
            valid_mask = ~torch.isnan(row)
            valid_indices = all_indices[valid_mask]
            if valid_indices.numel() == 0:
                flat[row_idx].zero_()
                continue
            if valid_indices.numel() == 1:
                flat[row_idx].fill_(row[valid_indices[0]])
                continue

            valid_values = row[valid_mask]
            insertion = torch.searchsorted(valid_indices, all_indices)
            right_pos = insertion.clamp(max=valid_indices.numel() - 1)
            left_pos = (insertion - 1).clamp(min=0)
            left_idx = valid_indices[left_pos]
            right_idx = valid_indices[right_pos]
            left_value = valid_values[left_pos]
            right_value = valid_values[right_pos]
            denominator = (right_idx - left_idx).to(x.dtype)
            ratio = torch.where(
                denominator > 0,
                (all_indices - left_idx).to(x.dtype) / denominator.clamp_min(1),
                torch.zeros_like(denominator),
            )
            interpolated = left_value + ratio * (right_value - left_value)
            flat[row_idx] = torch.where(valid_mask, row, interpolated)

        return flat.reshape(original_shape)

    @staticmethod
    def preprocess_series(
        x: torch.Tensor,
        z_thresh: float = 2.5,
        use_iqr: bool = True,
        window_size: int = 5,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Input tensor must be [B, C, L].")

        x = TimeSeriesAugmentations._linear_interpolate_nan(x)
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        outlier_mask = ((x - mean) / std).abs() > float(z_thresh)

        if use_iqr:
            q1 = x.quantile(0.25, dim=-1, keepdim=True)
            q3 = x.quantile(0.75, dim=-1, keepdim=True)
            iqr = (q3 - q1).clamp_min(1e-6)
            outlier_mask |= (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)

        local_mean = TimeSeriesAugmentations._same_average(x, kernel_size=3)
        x = torch.where(outlier_mask, local_mean, x)

        window_size = max(1, int(window_size))
        if window_size % 2 == 0:
            window_size += 1
        return TimeSeriesAugmentations._same_average(x, kernel_size=window_size)


class Pretrainer:
    def __init__(
        self,
        device: str = "cuda:0",
        num_epochs: int = 50,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        rho: float = 0.5,
        augmentations: Optional[TimeSeriesAugmentations] = None,
        use_revin: bool = True,
        use_preprocessing: bool = False,
        hid_dim: int = 16,
        num_workers: int = 0,
        bridge_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.rho = float(rho)
        self.use_revin = bool(use_revin)
        self.use_preprocessing = bool(use_preprocessing)
        self.augmentations = augmentations
        self.hid_dim = int(hid_dim)
        self.num_workers = int(num_workers)
        self.network: Optional[NEINTSF] = None
        self.bridge_config = copy.deepcopy(bridge_config)

    def pretrain(self, x: Any, y: Any) -> NEINTSF:
        self.network = NEINTSF(
            num_channels=x.shape[1],
            seq_len=x.shape[2],
            hid_dim=self.hid_dim,
            pred_horizon=y.shape[1] // x.shape[1],
            use_revin=self.use_revin,
            bridge_config=self.bridge_config,
        ).to(self.device)
        optimizer = ECOS(
            self.network.parameters(),
            base_optimizer=torch.optim.AdamW,
            rho=self.rho,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.L1Loss().to(self.device)
        loader = DataLoader(
            LabeledDataset(x, y),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
        )
        self.network.train()

        for epoch in tqdm(range(self.num_epochs), desc="[Pretraining]"):
            losses = []
            for xb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                if self.use_preprocessing:
                    xb = TimeSeriesAugmentations.preprocess_series(xb)
                if self.augmentations is not None:
                    xb = self.augmentations.augment(xb)

                pred, _ = self.network(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.first_step(zero_grad=True)

                pred_second, _ = self.network(xb)
                loss_second = criterion(pred_second, yb)
                loss_second.backward()
                optimizer.second_step(zero_grad=True)
                losses.append(float(loss_second.item()))
            print(f"[Pretrain Epoch {epoch}] Loss: {np.mean(losses):.6f}")
        return self.network


class Trainer:
    def __init__(
        self,
        pretrained_model: NEINTSF,
        device: str = "cuda:0",
        num_epochs: int = 50,
        batch_size: int = 256,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        rho: float = 0.5,
        use_revin: bool = True,
        use_positive_aux: bool = True,
        positive_loss_weight: float = 0.9,
        positive_window_size: int = 11,
        positive_mix_alpha: float = 0.95,
        use_input_adv: bool = True,
        adv_epsilon: float = 2e-1,
        adv_clip: float = 1.0,
        use_clean_adv_mix: bool = True,
        clean_second_weight: float = 0.1,
        adv_second_weight: float = 0.8,
        use_mse_calibration: bool = True,
        mse_calibration_start_epoch: int = 70,
        mse_calibration_l1_weight: float = 0.3,
        mse_calibration_mse_weight: float = 0.7,
        use_rho_decay: bool = True,
        rho_decay_start_ratio: float = 0.65,
        rho_decay_end_ratio: float = 1.0,
        rho_min_ratio: float = 0.25,
        rho_decay_type: str = "linear",
        grad_clip_norm: float = 1.0,
        use_preprocessing: bool = False,
        num_workers: int = 0,
        eval_batch_size: Optional[int] = None,
    ) -> None:
        self.network = pretrained_model
        self.device = _resolve_device(device)
        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.rho = float(rho)
        self.use_revin = bool(use_revin)
        self.network.use_revin = self.use_revin

        self.use_positive_aux = bool(use_positive_aux)
        self.positive_loss_weight = float(positive_loss_weight)
        self.positive_window_size = int(positive_window_size)
        self.positive_mix_alpha = float(positive_mix_alpha)
        self.use_input_adv = bool(use_input_adv)
        self.adv_epsilon = float(adv_epsilon)
        self.adv_clip = float(adv_clip)
        self.use_clean_adv_mix = bool(use_clean_adv_mix)
        self.clean_second_weight = float(clean_second_weight)
        self.adv_second_weight = float(adv_second_weight)
        self.use_mse_calibration = bool(use_mse_calibration)
        self.mse_calibration_start_epoch = int(mse_calibration_start_epoch)
        self.mse_calibration_l1_weight = float(mse_calibration_l1_weight)
        self.mse_calibration_mse_weight = float(mse_calibration_mse_weight)
        self.use_rho_decay = bool(use_rho_decay)
        self.rho_decay_start_ratio = float(rho_decay_start_ratio)
        self.rho_decay_end_ratio = float(rho_decay_end_ratio)
        self.rho_min_ratio = float(rho_min_ratio)
        self.rho_decay_type = rho_decay_type
        self.grad_clip_norm = float(grad_clip_norm)
        self.use_preprocessing = bool(use_preprocessing)
        self.num_workers = int(num_workers)
        self.eval_batch_size = int(eval_batch_size or batch_size)

        self.best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        self.best_val_mse: Optional[float] = None
        self.best_val_mae: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.best_test_mse = None
        self.best_test_mae = None

    def _is_mse_calibration_epoch(self, epoch: int) -> bool:
        return self.use_mse_calibration and epoch >= self.mse_calibration_start_epoch

    def _main_task_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        l1_criterion: nn.Module,
        mse_criterion: nn.Module,
        epoch: int,
        use_mse_calibration_for_main: bool = False,
    ) -> torch.Tensor:
        if not use_mse_calibration_for_main or not self._is_mse_calibration_epoch(epoch):
            return l1_criterion(pred, target)

        l1_weight = max(0.0, self.mse_calibration_l1_weight)
        mse_weight = max(0.0, self.mse_calibration_mse_weight)
        total = l1_weight + mse_weight
        if total <= 0:
            l1_weight, mse_weight, total = 0.0, 1.0, 1.0
        return (
            l1_weight / total * l1_criterion(pred, target)
            + mse_weight / total * mse_criterion(pred, target)
        )

    def _make_positive_sample(self, x: torch.Tensor) -> torch.Tensor:
        window_size = max(1, self.positive_window_size)
        if window_size <= 1:
            return x
        if window_size % 2 == 0:
            window_size += 1
        x_smooth = TimeSeriesAugmentations._same_average(x, kernel_size=window_size)
        alpha = max(0.0, min(1.0, self.positive_mix_alpha))
        return alpha * x + (1.0 - alpha) * x_smooth

    def _compute_train_loss(
        self,
        xb: torch.Tensor,
        yb: torch.Tensor,
        l1_criterion: nn.Module,
        mse_criterion: nn.Module,
        epoch: int,
        use_mse_calibration_for_main: bool = False,
    ) -> torch.Tensor:
        pred, _ = self.network(xb)
        loss = self._main_task_loss(
            pred,
            yb,
            l1_criterion,
            mse_criterion,
            epoch,
            use_mse_calibration_for_main,
        )
        if self.use_positive_aux and self.positive_loss_weight > 0:
            positive_input = self._make_positive_sample(xb)
            positive_pred, _ = self.network(positive_input)
            loss = loss + self.positive_loss_weight * l1_criterion(positive_pred, yb)
        return loss

    def _make_adversarial_input(self, xb: torch.Tensor) -> torch.Tensor:
        if xb.grad is None or self.adv_epsilon <= 0:
            return xb.detach()
        gradient = xb.grad.detach()
        scale = gradient.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        normalized_gradient = gradient / scale
        if self.adv_clip > 0:
            normalized_gradient = normalized_gradient.clamp(-self.adv_clip, self.adv_clip)
        return xb.detach() + self.adv_epsilon * normalized_gradient

    def _prepare_eval_input(self, xb: torch.Tensor) -> torch.Tensor:
        if self.use_preprocessing:
            xb = TimeSeriesAugmentations.preprocess_series(xb)
        return xb

    def _evaluate(self, x: Any, y: Any, eval_batch_size: Optional[int] = None) -> Tuple[float, float]:
        was_training = self.network.training
        self.network.eval()
        batch_size = int(eval_batch_size or self.eval_batch_size)
        total_squared_error = 0.0
        total_absolute_error = 0.0
        total_elements = 0

        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                end = min(start + batch_size, len(x))
                xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=self.device)
                yb = torch.as_tensor(y[start:end], dtype=torch.float32, device=self.device)
                xb = self._prepare_eval_input(xb)
                pred, _ = self.network(xb)
                diff = pred - yb
                total_squared_error += float((diff * diff).sum().item())
                total_absolute_error += float(diff.abs().sum().item())
                total_elements += int(diff.numel())

        self.network.train(was_training)
        return (
            total_squared_error / max(1, total_elements),
            total_absolute_error / max(1, total_elements),
        )

    def evaluate(self, x: Any, y: Any, eval_batch_size: Optional[int] = None) -> Tuple[float, float]:
        return self._evaluate(x, y, eval_batch_size)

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
        if x_val is None and y_val is None and x_test is not None and y_test is not None:
            warnings.warn(
                "x_test/y_test are deprecated in fine_tune(); they are being treated as "
                "validation data. Pass x_val/y_val explicitly.",
                DeprecationWarning,
            )
            x_val, y_val = x_test, y_test
        if (x_val is None) != (y_val is None):
            raise ValueError("x_val and y_val must be supplied together.")

        steps_per_epoch = max(1, int(np.ceil(len(x) / self.batch_size)))
        optimizer = ECOS(
            self.network.parameters(),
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
        self.network.to(self.device)
        self.network.train()

        best_val_mse = float("inf")
        best_val_mae = float("inf")
        best_epoch = -1
        best_state = _state_dict_to_cpu(self.network)
        epochs_without_improvement = 0
        eval_every = max(1, int(eval_every))

        for epoch in tqdm(range(self.num_epochs), desc="[Fine-tuning]"):
            losses = []
            for xb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                if self.use_preprocessing:
                    xb = TimeSeriesAugmentations.preprocess_series(xb)

                xb_first = xb.detach().clone()
                if self.use_input_adv and self.adv_epsilon > 0:
                    xb_first.requires_grad_(True)

                loss_first = self._compute_train_loss(
                    xb_first,
                    yb,
                    l1_criterion,
                    mse_criterion,
                    epoch,
                    use_mse_calibration_for_main=False,
                )
                loss_first.backward()
                xb_adv = (
                    self._make_adversarial_input(xb_first)
                    if self.use_input_adv and self.adv_epsilon > 0
                    else xb.detach()
                )
                perturbed = optimizer.first_step(zero_grad=True)

                if not perturbed:
                    fallback_loss = self._compute_train_loss(
                        xb.detach(),
                        yb,
                        l1_criterion,
                        mse_criterion,
                        epoch,
                        use_mse_calibration_for_main=True,
                    )
                    fallback_loss.backward()
                    optimizer.base_optimizer.step()
                    optimizer.global_step += 1
                    optimizer.zero_grad(set_to_none=True)
                    losses.append(float(fallback_loss.item()))
                    continue

                if self.use_clean_adv_mix:
                    clean_weight = max(0.0, self.clean_second_weight)
                    adv_weight = max(0.0, self.adv_second_weight)
                    total_weight = clean_weight + adv_weight
                    if total_weight <= 0:
                        clean_weight, adv_weight, total_weight = 0.0, 1.0, 1.0
                    loss_clean = self._compute_train_loss(
                        xb.detach(),
                        yb,
                        l1_criterion,
                        mse_criterion,
                        epoch,
                        use_mse_calibration_for_main=True,
                    )
                    loss_adv = self._compute_train_loss(
                        xb_adv,
                        yb,
                        l1_criterion,
                        mse_criterion,
                        epoch,
                        use_mse_calibration_for_main=True,
                    )
                    loss_second = (
                        clean_weight / total_weight * loss_clean
                        + adv_weight / total_weight * loss_adv
                    )
                else:
                    loss_second = self._compute_train_loss(
                        xb_adv,
                        yb,
                        l1_criterion,
                        mse_criterion,
                        epoch,
                        use_mse_calibration_for_main=True,
                    )

                loss_second.backward()
                optimizer.second_step(zero_grad=True)
                losses.append(float(loss_second.item()))

            train_loss = float(np.mean(losses))
            current_rho = optimizer._current_rho()
            loss_mode = "SecondStep-L1+MSE" if self._is_mse_calibration_epoch(epoch) else "L1"

            should_evaluate = x_val is not None and (
                epoch % eval_every == 0 or epoch == self.num_epochs - 1
            )
            if should_evaluate:
                val_mse, val_mae = self._evaluate(x_val, y_val)
                print(
                    f"[Fine-tune Epoch {epoch}] Loss Mode: {loss_mode} | "
                    f"rho_now: {current_rho:.6f} | Train Loss: {train_loss:.6f} | "
                    f"Val MSE: {val_mse:.6f} | Val MAE: {val_mae:.6f}"
                )
                if val_mse < best_val_mse:
                    best_val_mse = val_mse
                    best_val_mae = val_mae
                    best_epoch = epoch
                    best_state = _state_dict_to_cpu(self.network)
                    epochs_without_improvement = 0
                    print(
                        f"[Best Validation Model Updated] Epoch {epoch}, "
                        f"Val MSE: {val_mse:.6f}, Val MAE: {val_mae:.6f}"
                    )
                else:
                    epochs_without_improvement += 1

                if (
                    early_stopping_patience is not None
                    and epochs_without_improvement >= int(early_stopping_patience)
                ):
                    print(f"[Early Stopping] No validation improvement for {early_stopping_patience} checks.")
                    break
            else:
                print(
                    f"[Fine-tune Epoch {epoch}] Loss Mode: {loss_mode} | "
                    f"rho_now: {current_rho:.6f} | Train Loss: {train_loss:.6f}"
                )

        if x_val is None:
            best_state = _state_dict_to_cpu(self.network)
            best_epoch = epoch
            best_val_mse = float("nan")
            best_val_mae = float("nan")

        self.best_state_dict = best_state
        self.best_epoch = best_epoch
        self.best_val_mse = best_val_mse
        self.best_val_mae = best_val_mae

        if restore_best:
            self.network.load_state_dict(best_state)
            self.network.to(self.device)
            if x_val is not None:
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
                    "model_config": self.network.model_config(),
                },
                checkpoint_path,
            )
            print(f"[Checkpoint Saved] {checkpoint_path}")

    def forecast(
        self,
        x: Any,
        eval_batch_size: Optional[int] = None,
        return_attention: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        was_training = self.network.training
        self.network.eval()
        batch_size = int(eval_batch_size or self.eval_batch_size)
        predictions = []
        attention_batches = [] if return_attention else None

        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                end = min(start + batch_size, len(x))
                xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=self.device)
                xb = self._prepare_eval_input(xb)
                pred, attention = self.network(xb, return_attention=return_attention)
                predictions.append(pred.detach().cpu())
                if return_attention and attention is not None:
                    attention_batches.append(attention.detach().cpu())

        prediction_array = torch.cat(predictions, dim=0).numpy()
        attention_array = None
        if return_attention and attention_batches:
            attention_array = torch.cat(attention_batches, dim=0).numpy()
        self.network.train(was_training)
        return prediction_array, attention_array
