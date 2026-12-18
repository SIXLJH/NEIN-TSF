from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from .ecos import ECOS

TensorOrNone = Optional[torch.Tensor]
GradientList = List[TensorOrNone]


def add_gradients(
    left: Sequence[TensorOrNone],
    right: Sequence[TensorOrNone],
    *,
    left_scale: float = 1.0,
    right_scale: float = 1.0,
) -> GradientList:
    if len(left) != len(right):
        raise ValueError("Gradient lists must have identical lengths.")
    output: GradientList = []
    for grad_left, grad_right in zip(left, right):
        if grad_left is None and grad_right is None:
            output.append(None)
        elif grad_left is None:
            output.append(grad_right.detach() * float(right_scale))
        elif grad_right is None:
            output.append(grad_left.detach() * float(left_scale))
        else:
            output.append(
                grad_left.detach() * float(left_scale)
                + grad_right.detach() * float(right_scale)
            )
    return output


def gradient_dot(
    left: Sequence[TensorOrNone], right: Sequence[TensorOrNone]
) -> torch.Tensor:
    if len(left) != len(right):
        raise ValueError("Gradient lists must have identical lengths.")
    total: Optional[torch.Tensor] = None
    for grad_left, grad_right in zip(left, right):
        if grad_left is None or grad_right is None:
            continue
        value = (grad_left.detach() * grad_right.detach()).sum()
        total = value if total is None else total + value
    return torch.tensor(0.0) if total is None else total


def gradient_norm(gradients: Sequence[TensorOrNone]) -> torch.Tensor:
    total: Optional[torch.Tensor] = None
    for gradient in gradients:
        if gradient is None:
            continue
        value = gradient.detach().pow(2).sum()
        total = value if total is None else total + value
    if total is None:
        return torch.tensor(0.0)
    return total.clamp_min(0.0).sqrt()


def gradient_cosine(
    left: Sequence[TensorOrNone],
    right: Sequence[TensorOrNone],
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    dot = gradient_dot(left, right)
    left_norm = gradient_norm(left).to(dot.device)
    right_norm = gradient_norm(right).to(dot.device)
    denominator = left_norm * right_norm
    if not torch.isfinite(denominator) or float(denominator.item()) <= eps:
        return torch.zeros((), device=dot.device, dtype=dot.dtype)
    return dot / denominator.clamp_min(eps)


def alignment_to_disagreement(cosine: float) -> float:
    """Convert cosine alignment to a bounded disagreement score."""
    return min(1.0, max(0.0, 1.0 - max(0.0, float(cosine))))


def calibrated_rho_multiplier(
    disagreement: float,
    *,
    shrink: float,
    minimum: float,
) -> float:
    minimum = min(1.0, max(0.0, float(minimum)))
    raw = 1.0 - max(0.0, float(shrink)) * min(1.0, max(0.0, disagreement))
    return min(1.0, max(minimum, raw))


class ACECOS(ECOS):
    """ECOS with an externally calibrated first-step neighborhood radius."""

    @torch.no_grad()
    def first_step_with_gradients(
        self,
        gradients: Sequence[TensorOrNone],
        *,
        rho_multiplier: float = 1.0,
        zero_grad: bool = False,
    ) -> bool:
        parameters = [
            parameter
            for group in self.param_groups
            for parameter in group["params"]
        ]
        if len(parameters) != len(gradients):
            raise ValueError("Explicit gradients do not match optimizer parameters.")

        entries = []
        norms = []
        shared_device: Optional[torch.device] = None
        index = 0
        for group in self.param_groups:
            adaptive = bool(group.get("adaptive", False))
            for parameter in group["params"]:
                gradient = gradients[index]
                index += 1
                entries.append((group, parameter, gradient))
                if gradient is None:
                    continue
                if shared_device is None:
                    shared_device = parameter.device
                component = torch.abs(parameter) * gradient if adaptive else gradient
                norms.append(component.norm(p=2).to(shared_device))

        if not norms:
            if zero_grad:
                self.zero_grad(set_to_none=True)
            return False
        gradient_norm = torch.norm(torch.stack(norms), p=2)
        if not torch.isfinite(gradient_norm) or float(gradient_norm.item()) <= 0.0:
            if zero_grad:
                self.zero_grad(set_to_none=True)
            return False

        multiplier = min(1.0, max(0.0, float(rho_multiplier)))
        effective_rho = float(self._current_rho()) * multiplier
        for group, parameter, gradient in entries:
            if gradient is None:
                continue
            scale = effective_rho / (gradient_norm + self.perturb_eps)
            update_gradient = gradient.sign() if group.get("low_order", False) else gradient
            perturbation = (
                (parameter.pow(2) if group.get("adaptive", False) else 1.0)
                * update_gradient
                * scale.to(parameter)
            )
            parameter.add_(perturbation)
            self.state[parameter]["e_w"] = perturbation.detach().clone()

        self.last_rho_multiplier = multiplier
        self.last_effective_rho = effective_rho
        if zero_grad:
            self.zero_grad(set_to_none=True)
        return True
