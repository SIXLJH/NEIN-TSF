from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Optional, Type

import torch
from torch.optim import Optimizer


class ECOS(Optimizer):
    """ECOS optimizer with two-step parameter perturbation."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base_optimizer: Type[Optimizer],
        rho: float = 0.05,
        adaptive: bool = False,
        use_rho_decay: bool = False,
        total_steps: Optional[int] = None,
        rho_decay_start_ratio: float = 0.65,
        rho_decay_end_ratio: float = 1.0,
        rho_min_ratio: float = 0.25,
        rho_decay_type: str = "linear",
        grad_clip_norm: Optional[float] = None,
        perturb_eps: float = 1e-12,
        num_steps: int = 3,
        epsilon: float = 0.1,
        alpha: float = 0.5,
        incremental: bool = False,
        low_order: bool = False,
        **kwargs: Any,
    ) -> None:
        if rho < 0.0:
            raise ValueError(f"rho must be non-negative, got {rho}.")
        if rho_decay_type not in {"linear", "cosine"}:
            raise ValueError("rho_decay_type must be 'linear' or 'cosine'.")

        defaults = dict(
            rho=float(rho),
            adaptive=bool(adaptive),
            num_steps=num_steps,
            epsilon=epsilon,
            alpha=alpha,
            incremental=incremental,
            low_order=bool(low_order),
            **kwargs,
        )
        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.base_rho = float(rho)
        self.use_rho_decay = bool(use_rho_decay)
        self.total_steps = None if total_steps is None else int(total_steps)
        self.rho_decay_start_ratio = float(rho_decay_start_ratio)
        self.rho_decay_end_ratio = float(rho_decay_end_ratio)
        self.rho_min_ratio = float(rho_min_ratio)
        self.rho_decay_type = rho_decay_type
        self.grad_clip_norm = grad_clip_norm
        self.perturb_eps = float(perturb_eps)
        self.global_step = 0

    def _current_rho(self) -> float:
        if not self.use_rho_decay or self.total_steps is None or self.total_steps <= 0:
            return self.base_rho

        progress = self.global_step / max(1, self.total_steps - 1)
        progress = max(0.0, min(1.0, progress))
        start = max(0.0, min(1.0, self.rho_decay_start_ratio))
        end = max(0.0, min(1.0, self.rho_decay_end_ratio))
        min_ratio = max(0.0, min(1.0, self.rho_min_ratio))

        if end <= start:
            end = 1.0
        if progress < start:
            return self.base_rho
        if progress >= end:
            return self.base_rho * min_ratio

        local_progress = (progress - start) / max(self.perturb_eps, end - start)
        if self.rho_decay_type == "cosine":
            decay_ratio = min_ratio + 0.5 * (1.0 - min_ratio) * (
                1.0 + math.cos(math.pi * local_progress)
            )
        else:
            decay_ratio = 1.0 - local_progress * (1.0 - min_ratio)
        return self.base_rho * decay_ratio

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> bool:
        grad_norm = self._grad_norm()
        valid = (
            grad_norm is not None
            and torch.isfinite(grad_norm)
            and grad_norm.item() > 0.0
        )
        if not valid:
            if zero_grad:
                self.zero_grad(set_to_none=True)
            return False

        current_rho = self._current_rho()
        for group in self.param_groups:
            scale = current_rho / (grad_norm + self.perturb_eps)
            adaptive = group.get("adaptive", False)
            low_order = group.get("low_order", False)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.sign() if low_order else p.grad
                e_w = (p.pow(2) if adaptive else 1.0) * grad * scale.to(p)
                p.add_(e_w)
                self.state[p]["e_w"] = e_w.detach().clone()

        if zero_grad:
            self.zero_grad(set_to_none=True)
        return True

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                e_w = self.state[p].pop("e_w", None)
                if e_w is not None:
                    p.sub_(e_w)

        if self.grad_clip_norm is not None and self.grad_clip_norm > 0:
            params_with_grad = [
                p
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]
            if params_with_grad:
                torch.nn.utils.clip_grad_norm_(
                    params_with_grad,
                    max_norm=float(self.grad_clip_norm),
                )

        self.base_optimizer.step()
        self.global_step += 1
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def cancel_step(self, zero_grad: bool = True) -> None:
        """Restore outstanding perturbations without applying an optimizer step."""
        for group in self.param_groups:
            for p in group["params"]:
                e_w = self.state[p].pop("e_w", None)
                if e_w is not None:
                    p.sub_(e_w)
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        if closure is None:
            self.base_optimizer.step()
            self.global_step += 1
            return None

        closure = torch.enable_grad()(closure)
        loss = closure()
        perturbed = self.first_step(zero_grad=True)
        if not perturbed:
            return loss
        loss_second = closure()
        self.second_step(zero_grad=True)
        return loss_second

    def _grad_norm(self) -> Optional[torch.Tensor]:
        shared_device = None
        norms = []
        for group in self.param_groups:
            adaptive = group.get("adaptive", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if shared_device is None:
                    shared_device = p.device
                grad_component = torch.abs(p) * p.grad if adaptive else p.grad
                norms.append(grad_component.norm(p=2).to(shared_device))
        if not norms:
            return None
        return torch.norm(torch.stack(norms), p=2)

    def adversarial_step(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        epsilon: float = 0.1,
        alpha: float = 0.05,
        num_iter: int = 3,
        clamp_min: Optional[float] = None,
        clamp_max: Optional[float] = None,
    ) -> torch.Tensor:
        x_orig = x.detach()
        x_adv = x_orig.clone().detach().requires_grad_(True)

        for _ in range(int(num_iter)):
            output = model(x_adv)
            if isinstance(output, tuple):
                output = output[0]
            loss = torch.nn.functional.mse_loss(output, y)
            model.zero_grad(set_to_none=True)
            loss.backward()
            if x_adv.grad is None:
                break
            x_adv = x_adv + float(alpha) * x_adv.grad.detach().sign()
            x_adv = torch.max(torch.min(x_adv, x_orig + epsilon), x_orig - epsilon)
            if clamp_min is not None or clamp_max is not None:
                x_adv = torch.clamp(x_adv, min=clamp_min, max=clamp_max)
            x_adv = x_adv.detach().requires_grad_(True)
        return x_adv.detach()
