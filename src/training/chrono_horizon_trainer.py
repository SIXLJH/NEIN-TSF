from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .supervised import LabeledDataset, TimeSeriesAugmentations, _state_dict_to_cpu
from .zero_radius_trainer import ZeroRadiusDirectTrainer
from .chrono_horizon_locality import ChronoHorizonLocalitySAM


def _flat_gradient_list(
    gradients: Sequence[torch.Tensor],
) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in gradients], dim=0)


class ChronoHorizonBasinEntryTrainer(ZeroRadiusDirectTrainer):
    """Fine-tune with Chrono-Horizon Basin-Entry SAM."""

    def __init__(
        self,
        *args: Any,
        probe_blocks: int = 4,
        probe_size: int = 96,
        probe_every: int = 5,
        rho_candidates: Sequence[float] = (0.05, 0.10, 0.20, 0.40, 0.80, 1.10),
        taylor_tolerance: float = 0.12,
        rho_ema: float = 0.70,
        exploration_hold_epoch: int = 20,
        exploration_end_epoch: int = 65,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.probe_blocks = max(2, int(probe_blocks))
        self.probe_size = max(8, int(probe_size))
        self.probe_every = max(1, int(probe_every))
        self.rho_candidates = tuple(float(x) for x in rho_candidates)
        self.taylor_tolerance = float(taylor_tolerance)
        self.rho_ema = float(rho_ema)
        self.exploration_hold_epoch = max(0, int(exploration_hold_epoch))
        self.exploration_end_epoch = max(
            self.exploration_hold_epoch + 1, int(exploration_end_epoch)
        )
        self.epoch_history: List[Dict[str, float]] = []

    def _stage_multiplier(self, epoch: int) -> float:
        if epoch < self.exploration_hold_epoch:
            return 1.0
        if epoch >= self.exploration_end_epoch:
            return 0.0
        p = (epoch - self.exploration_hold_epoch) / max(
            1, self.exploration_end_epoch - self.exploration_hold_epoch
        )
        return 0.5 * (1.0 + math.cos(math.pi * p))

    def _probe_indices(self, n: int) -> List[np.ndarray]:
        edges = np.linspace(0, n, self.probe_blocks + 1, dtype=int)
        result: List[np.ndarray] = []
        for b in range(self.probe_blocks):
            lo, hi = int(edges[b]), int(edges[b + 1])
            size = min(self.probe_size, max(1, hi - lo))
            center = (lo + hi) // 2
            start = max(lo, min(center - size // 2, hi - size))
            result.append(np.arange(start, start + size, dtype=np.int64))
        return result

    def _canonical_target(self, y: torch.Tensor) -> torch.Tensor:
        channels = int(self.network.num_channels)
        horizon = int(self.network.pred_horizon)
        if y.ndim == 3:
            if tuple(y.shape[1:]) != (channels, horizon):
                raise ValueError(
                    f"Expected target [B,{channels},{horizon}], got {tuple(y.shape)}"
                )
            return y
        if y.ndim == 2 and y.size(1) == channels * horizon:
            return y.reshape(y.size(0), channels, horizon)
        raise ValueError(
            f"Expected flattened [B,{channels*horizon}] or [B,{channels},{horizon}], "
            f"got {tuple(y.shape)}"
        )

    def _horizon_probe_losses(
        self,
        xb: torch.Tensor,
        yb: torch.Tensor,
    ) -> List[torch.Tensor]:
        pred, _ = self.network(xb, flatten_output=False)
        target = self._canonical_target(yb)
        horizon = int(self.network.pred_horizon)
        edges = np.linspace(0, horizon, 5, dtype=int)
        losses = []
        for left, right in zip(edges[:-1], edges[1:]):
            losses.append(
                (pred[..., int(left):int(right)] - target[..., int(left):int(right)])
                .pow(2)
                .mean()
            )
        return losses

    def _probe_tensors(
        self,
        x: Any,
        y: Any,
        idx: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.as_tensor(x[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(y[idx], dtype=torch.float32, device=self.device),
        )

    def _build_structure(
        self,
        x: Any,
        y: Any,
        probe_idx: Sequence[np.ndarray],
        helper: ChronoHorizonLocalitySAM,
    ):
        grid = []
        base_losses: List[float] = []
        self.network.train()
        for idx in probe_idx:
            xb, yb = self._probe_tensors(x, y, idx)
            losses = self._horizon_probe_losses(xb, yb)
            grads = helper.group_gradients(losses)
            grid.append(grads)
            base_losses.extend(float(v.detach().item()) for v in losses)

        constraints, global_grad, info = helper.build_structure(grid)
        adv = helper.structured_adversary(grid, base_losses)
        cells = [g for row in grid for g in row]
        slopes = [float(torch.dot(g, adv).item()) for g in cells]
        return constraints, info, adv, base_losses, slopes

    @torch.no_grad()
    def _probe_losses_no_grad(
        self,
        x: Any,
        y: Any,
        probe_idx: Sequence[np.ndarray],
    ) -> List[float]:
        was_training = self.network.training
        self.network.eval()
        values: List[float] = []
        for idx in probe_idx:
            xb, yb = self._probe_tensors(x, y, idx)
            values.extend(float(v.item()) for v in self._horizon_probe_losses(xb, yb))
        self.network.train(was_training)
        return values

    def _locality_radius(
        self,
        x: Any,
        y: Any,
        probe_idx: Sequence[np.ndarray],
        helper: ChronoHorizonLocalitySAM,
        adv: torch.Tensor,
        base_losses: Sequence[float],
        slopes: Sequence[float],
    ):
        trials = []
        base_np = np.asarray(base_losses, dtype=np.float64)
        slope_np = np.asarray(slopes, dtype=np.float64)

        for rho in self.rho_candidates:
            delta = helper.perturb(adv, float(rho))
            try:
                perturbed = self._probe_losses_no_grad(x, y, probe_idx)
            finally:
                helper.restore(delta)
            trials.append((float(rho), perturbed))

            pert_np = np.asarray(perturbed, dtype=np.float64)
            err = helper.taylor_error(base_np, slope_np, pert_np, float(rho))
            if float(np.quantile(err, 0.90)) > self.taylor_tolerance:
                break

        return helper.choose_radius_from_trials(
            base_losses,
            slopes,
            trials,
            self.taylor_tolerance,
        )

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
        *,
        history_csv_path: Optional[str | Path] = None,
    ) -> None:
        if x_val is None or y_val is None:
            raise ValueError("CHBE-SAM requires validation data.")

        parameters = self._trainable_parameters()
        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        helper = ChronoHorizonLocalitySAM(
            parameters,
            optimizer,
            max_correction_ratio=0.0,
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

        probe_idx = self._probe_indices(len(x))
        print("[CHBE Chronological Probe Bank]")
        for i, idx in enumerate(probe_idx):
            print(f"  block{i+1}: train origins [{int(idx[0])}, {int(idx[-1])}], n={len(idx)}")

        best_val_mse = float("inf")
        best_val_mae = float("inf")
        best_epoch = -1
        best_state = _state_dict_to_cpu(self.network)
        epochs_without_improvement = 0
        eval_every = max(1, int(eval_every))

        global_adv: Optional[torch.Tensor] = None
        structure_info: Dict[str, float] = {}
        locality = None
        rho_local_ema: Optional[float] = None

        run_start = time.perf_counter()
        self.epoch_history = []

        for epoch in tqdm(range(self.num_epochs), desc="[CHBE-SAM Fine-tuning]"):
            epoch_start = time.perf_counter()

            if epoch == 0 or epoch % self.probe_every == 0:
                _, structure_info, global_adv, base_losses, slopes = self._build_structure(
                    x, y, probe_idx, helper
                )
                locality = self._locality_radius(
                    x, y, probe_idx, helper, global_adv, base_losses, slopes
                )
                if rho_local_ema is None:
                    rho_local_ema = float(locality.rho_raw)
                else:
                    rho_local_ema = (
                        self.rho_ema * rho_local_ema
                        + (1.0 - self.rho_ema) * float(locality.rho_raw)
                    )

            if global_adv is None or locality is None or rho_local_ema is None:
                raise RuntimeError("CHBE-SAM geometry was not initialized.")

            stage_mult = self._stage_multiplier(epoch)
            rho_used = float(rho_local_ema) * stage_mult

            losses: List[float] = []
            batch_alignments: List[float] = []
            batch_input_grad: List[float] = []
            batch_grad_norm: List[float] = []

            for xb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                if self.use_preprocessing:
                    xb = TimeSeriesAugmentations.preprocess_series(xb)

                optimizer.zero_grad(set_to_none=True)
                xb_first = xb.detach().clone().requires_grad_(True)

                (
                    _,
                    _,
                    reliable_gradient,
                    input_gradient,
                    original_positive_cosine,
                    _,
                ) = self._reliable_gradient_and_input_gradient(
                    xb_first,
                    yb,
                    l1_criterion,
                    mse_criterion,
                    epoch,
                    parameters,
                )
                xb_adv = self._adversarial_input_from_gradient(xb_first, input_gradient)

                local_flat = _flat_gradient_list(reliable_gradient)
                local_norm = local_flat.norm().clamp_min(self.gradient_eps)
                global_norm = global_adv.norm().clamp_min(self.gradient_eps)
                local_unit = local_flat / local_norm
                global_unit = global_adv / global_norm

                risk = float(structure_info.get("structured_risk", 0.0))
                direction = (1.0 - risk) * local_unit + risk * global_unit
                direction = direction / direction.norm().clamp_min(self.gradient_eps)

                alignment = float(torch.dot(local_unit, global_unit).item())
                batch_alignments.append(alignment)
                batch_input_grad.append(float(input_gradient.abs().mean().item()))
                batch_grad_norm.append(float(local_norm.item()))

                delta = helper.perturb(direction, rho_used) if rho_used > 0 else None
                optimizer.zero_grad(set_to_none=True)
                try:
                    second_loss, _, _ = self._custom_second_loss(
                        xb,
                        xb_adv,
                        yb,
                        l1_criterion,
                        mse_criterion,
                        epoch,
                    )
                    second_loss.backward()
                finally:
                    if delta is not None:
                        helper.restore(delta)

                torch.nn.utils.clip_grad_norm_(parameters, max_norm=float(self.grad_clip_norm))
                optimizer.step()
                losses.append(float(second_loss.detach().item()))

            train_loss = float(np.mean(losses))
            val_mse, val_mae = self._evaluate(x_val, y_val)

            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_val_mae = val_mae
                best_epoch = epoch
                best_state = _state_dict_to_cpu(self.network)
                epochs_without_improvement = 0
                best_updated = True
            else:
                epochs_without_improvement += 1
                best_updated = False

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mse": val_mse,
                "val_mae": val_mae,
                "rho_locality_raw": float(locality.rho_raw),
                "rho_locality_ema": float(rho_local_ema),
                "stage_multiplier": stage_mult,
                "rho_used": rho_used,
                "q90_taylor_error": float(locality.q90_taylor_error),
                "max_taylor_error": float(locality.max_taylor_error),
                "horizon_dispersion": float(structure_info.get("horizon_dispersion", float("nan"))),
                "horizon_pair_conflict": float(structure_info.get("horizon_pair_conflict", float("nan"))),
                "temporal_dispersion": float(structure_info.get("temporal_dispersion", float("nan"))),
                "temporal_pair_conflict": float(structure_info.get("temporal_pair_conflict", float("nan"))),
                "cell_disagreement": float(structure_info.get("cell_disagreement", float("nan"))),
                "structured_risk": float(structure_info.get("structured_risk", float("nan"))),
                "local_global_gradient_cosine": float(np.mean(batch_alignments)),
                "input_gradient_abs_mean": float(np.mean(batch_input_grad)),
                "reliable_gradient_norm": float(np.mean(batch_grad_norm)),
                "validation_best_updated": best_updated,
                "selection_uses_test": False,
                "epoch_seconds": time.perf_counter() - epoch_start,
            }
            self.epoch_history.append(row)

            if history_csv_path is not None:
                import pandas as pd
                path = Path(history_csv_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(self.epoch_history).to_csv(path, index=False)

            mode = (
                "MSE-CALIBRATION / rho=0"
                if epoch >= self.exploration_end_epoch
                else "BASIN-ENTRY SAM"
            )
            print(
                "[CHBE Epoch %03d/%03d] %s | Train=%.6f | "
                "Val=%.6f/%.6f | best=%s"
                % (
                    epoch + 1,
                    self.num_epochs,
                    mode,
                    train_loss,
                    val_mse,
                    val_mae,
                    str(best_updated),
                )
            )
            print(
                "                 locality rho raw=%.3f ema=%.3f | stage=%.3f -> rho_used=%.5f | "
                "TaylorQ90=%.3f | risk=%.3f | local<->chrono=%.3f"
                % (
                    locality.rho_raw,
                    rho_local_ema,
                    stage_mult,
                    rho_used,
                    locality.q90_taylor_error,
                    structure_info.get("structured_risk", float("nan")),
                    row["local_global_gradient_cosine"],
                )
            )

            if (
                early_stopping_patience is not None
                and epochs_without_improvement >= int(early_stopping_patience)
            ):
                print(
                    "[CHBE Early Stopping] No validation improvement for %d checks."
                    % int(early_stopping_patience)
                )
                break

        self.best_state_dict = best_state
        self.best_epoch = best_epoch
        self.best_val_mse = best_val_mse
        self.best_val_mae = best_val_mae

        if restore_best:
            self.network.load_state_dict(best_state)
            self.network.to(self.device)
            print(
                "[CHBE Restore Best Validation] epoch=%d Val=%.6f/%.6f"
                % (best_epoch, best_val_mse, best_val_mae)
            )

        if checkpoint_path is not None:
            path = Path(checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "method_version": "CHBE-SAM",
                    "method_name": "Chrono-Horizon Basin-Entry SAM",
                    "model_state_dict": best_state,
                    "best_epoch": best_epoch,
                    "best_val_mse": best_val_mse,
                    "best_val_mae": best_val_mae,
                    "selection_uses_test": False,
                    "exploration_hold_epoch": self.exploration_hold_epoch,
                    "exploration_end_epoch": self.exploration_end_epoch,
                    "rho_candidates": self.rho_candidates,
                    "taylor_tolerance": self.taylor_tolerance,
                    "model_config": self.network.model_config(),
                },
                path,
            )
            print(f"[CHBE Checkpoint Saved] {path}")

        print("[CHBE Runtime] %.2f sec" % (time.perf_counter() - run_start))
