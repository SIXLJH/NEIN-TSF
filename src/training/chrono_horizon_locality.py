from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch


@dataclass
class LocalityProbeResult:
    rho_raw: float
    q90_taylor_error: float
    max_taylor_error: float
    accepted_candidates: int
    tested_candidates: int


@dataclass
class StepStats:
    structured_risk: float
    active_conflicts: int
    mean_negative_cosine: float
    correction_ratio: float
    update_clean_cosine: float
    clean_descent_dot: float


def flat_grads(
    grads: Sequence[torch.Tensor | None],
    params: Sequence[torch.nn.Parameter],
) -> torch.Tensor:
    chunks = []
    for g, p in zip(grads, params):
        chunks.append((torch.zeros_like(p) if g is None else g).reshape(-1))
    return torch.cat(chunks, dim=0)


def assign_flat_grad(params: Sequence[torch.nn.Parameter], vector: torch.Tensor) -> None:
    off = 0
    for p in params:
        n = p.numel()
        p.grad = vector[off:off+n].view_as(p).clone()
        off += n
    if off != vector.numel():
        raise RuntimeError("Flat gradient length mismatch.")


def add_flat(params: Sequence[torch.nn.Parameter], vector: torch.Tensor, alpha: float) -> None:
    off = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.add_(vector[off:off+n].view_as(p), alpha=float(alpha))
            off += n
    if off != vector.numel():
        raise RuntimeError("Flat perturbation length mismatch.")


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(eps)


def dispersion(grads: Sequence[torch.Tensor], eps: float = 1e-12) -> torch.Tensor:
    units = [g / g.norm().clamp_min(eps) for g in grads]
    return (1.0 - torch.stack(units).mean(0).norm()).clamp(0.0, 1.0)


def negative_pair_conflict(grads: Sequence[torch.Tensor], eps: float = 1e-12) -> torch.Tensor:
    units = [g / g.norm().clamp_min(eps) for g in grads]
    vals = []
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            vals.append(torch.relu(-cosine(units[i], units[j], eps)))
    if not vals:
        return torch.zeros((), device=grads[0].device)
    return torch.stack(vals).mean()


class ChronoHorizonLocalitySAM:
    """Compute chrono-horizon Taylor-locality updates."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base_optimizer: torch.optim.Optimizer,
        max_correction_ratio: float = 0.28,
        conflict_share: float = 0.60,
        sharp_share: float = 0.40,
        eps: float = 1e-12,
    ) -> None:
        self.params = [p for p in params if p.requires_grad]
        if not self.params:
            raise ValueError("CHTL-SAM requires trainable parameters.")
        self.base_optimizer = base_optimizer
        self.max_correction_ratio = float(max_correction_ratio)
        self.conflict_share = float(conflict_share)
        self.sharp_share = float(sharp_share)
        self.eps = float(eps)

    def zero_grad(self) -> None:
        self.base_optimizer.zero_grad(set_to_none=True)

    def group_gradients(self, losses: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        out = []
        for loss in losses:
            gs = torch.autograd.grad(
                loss, self.params, retain_graph=True, create_graph=False, allow_unused=True
            )
            out.append(flat_grads(gs, self.params).detach())
        return out

    def build_structure(
        self,
        chrono_horizon_grads: Sequence[Sequence[torch.Tensor]],
    ) -> Tuple[List[torch.Tensor], torch.Tensor, dict]:
        if len(chrono_horizon_grads) < 2:
            raise ValueError("Need at least two chronological blocks.")
        H = len(chrono_horizon_grads[0])
        if H < 2 or any(len(row) != H for row in chrono_horizon_grads):
            raise ValueError("Invalid chrono-horizon grid.")

        temporal = [torch.stack(list(row)).mean(0) for row in chrono_horizon_grads]
        horizon = [
            torch.stack([row[h] for row in chrono_horizon_grads]).mean(0)
            for h in range(H)
        ]
        cells = [g for row in chrono_horizon_grads for g in row]
        global_grad = torch.stack(cells).mean(0)

        hd = dispersion(horizon, self.eps)
        hc = negative_pair_conflict(horizon, self.eps)
        td = dispersion(temporal, self.eps)
        tc = negative_pair_conflict(temporal, self.eps)
        cell = torch.stack([
            (0.5*(1.0-cosine(g, global_grad, self.eps))).clamp(0.0,1.0)
            for g in cells
        ]).mean()
        risk = (0.30*hd + 0.10*hc + 0.30*td + 0.10*tc + 0.20*cell).clamp(0.0,1.0)

        constraints = []
        for g in temporal + horizon:
            n = g.norm()
            if n.item() > self.eps:
                constraints.append((g/n).detach())

        return constraints, global_grad.detach(), {
            "horizon_dispersion":float(hd.item()),
            "horizon_pair_conflict":float(hc.item()),
            "temporal_dispersion":float(td.item()),
            "temporal_pair_conflict":float(tc.item()),
            "cell_disagreement":float(cell.item()),
            "structured_risk":float(risk.item()),
        }

    def structured_adversary(
        self,
        chrono_horizon_grads: Sequence[Sequence[torch.Tensor]],
        cell_losses: Sequence[float],
    ) -> torch.Tensor:
        cells = [g for row in chrono_horizon_grads for g in row]
        global_grad = torch.stack(cells).mean(0)
        losses = torch.tensor(cell_losses, dtype=global_grad.dtype, device=global_grad.device)
        losses = losses / losses.mean().clamp_min(self.eps)
        disagree = torch.stack([
            (1.0-cosine(g, global_grad, self.eps)).clamp(0.0,2.0)
            for g in cells
        ])
        w = torch.softmax(losses + disagree, dim=0)
        d = torch.zeros_like(global_grad)
        for wi, g in zip(w, cells):
            d.add_(g/g.norm().clamp_min(self.eps), alpha=float(wi.item()))
        return d/d.norm().clamp_min(self.eps)

    def perturb(self, direction: torch.Tensor, rho: float) -> torch.Tensor:
        delta = direction * float(rho)
        add_flat(self.params, delta, +1.0)
        return delta

    def restore(self, delta: torch.Tensor) -> None:
        add_flat(self.params, delta, -1.0)

    @staticmethod
    def taylor_error(
        base_losses: np.ndarray,
        slopes: np.ndarray,
        perturbed_losses: np.ndarray,
        rho: float,
        eps: float = 1e-12,
    ) -> np.ndarray:
        linear = base_losses + float(rho)*slopes
        remainder = np.abs(perturbed_losses-linear)
        denom = (
            np.abs(perturbed_losses-base_losses)
            + np.abs(float(rho)*slopes)
            + 0.05*np.abs(base_losses)
            + eps
        )
        return remainder/denom

    @classmethod
    def choose_radius_from_trials(
        cls,
        base_losses: Sequence[float],
        slopes: Sequence[float],
        trials: Sequence[Tuple[float, Sequence[float]]],
        tolerance: float,
    ) -> LocalityProbeResult:
        base = np.asarray(base_losses,dtype=np.float64)
        sl = np.asarray(slopes,dtype=np.float64)
        accepted = []
        tested = 0
        last_q90 = float("inf")
        last_max = float("inf")
        for rho, pert in trials:
            tested += 1
            arr = np.asarray(pert,dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                break
            err = cls.taylor_error(base,sl,arr,rho)
            q90 = float(np.quantile(err,0.90))
            mx = float(np.max(err))
            last_q90,last_max=q90,mx
            if q90 <= tolerance:
                accepted.append((float(rho),q90,mx))
            else:
                break
        if accepted:
            rho,q90,mx=accepted[-1]
            return LocalityProbeResult(rho,q90,mx,len(accepted),tested)
        rho=float(trials[0][0])
        return LocalityProbeResult(rho,last_q90,last_max,0,tested)

    def _orthogonal(self, v: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        denom=base.pow(2).sum().clamp_min(self.eps)
        return v-torch.dot(v,base)/denom*base

    def step(
        self,
        clean_grad: torch.Tensor,
        sharp_grad: torch.Tensor,
        constraints: Sequence[torch.Tensor],
        structured_risk: float,
    ) -> StepStats:
        clean_norm=clean_grad.norm().clamp_min(self.eps)

        negs=[]
        conflict=torch.zeros_like(clean_grad)
        for a in constraints:
            c=cosine(clean_grad,a,self.eps)
            if c.item()<0.0:
                mag=float((-c).item())
                negs.append(mag)
                conflict.add_(a,alpha=mag)

        conflict=self._orthogonal(conflict,clean_grad)
        sharp=self._orthogonal(sharp_grad-clean_grad,clean_grad)

        def unit(v):
            n=v.norm()
            return torch.zeros_like(v) if n.item()<=self.eps else v/n

        direction=self.conflict_share*unit(conflict)+self.sharp_share*unit(sharp)
        direction=self._orthogonal(direction,clean_grad)
        dn=direction.norm()
        if dn.item()>self.eps:
            direction=direction/dn

        risk=float(max(0.0,min(1.0,structured_risk)))
        correction=direction*(self.max_correction_ratio*risk*clean_norm)
        update=clean_grad+correction

        dot=float(torch.dot(update,clean_grad).item())
        if dot<=0.0:
            raise RuntimeError("CHTL-SAM violated clean descent preservation.")

        ratio=float(correction.norm().item()/clean_norm.item())
        ucos=float(cosine(update,clean_grad,self.eps).item())

        self.base_optimizer.zero_grad(set_to_none=True)
        assign_flat_grad(self.params,update)
        torch.nn.utils.clip_grad_norm_(self.params,max_norm=1.0)
        self.base_optimizer.step()

        return StepStats(
            structured_risk=risk,
            active_conflicts=len(negs),
            mean_negative_cosine=float(sum(negs)/len(negs)) if negs else 0.0,
            correction_ratio=ratio,
            update_clean_cosine=ucos,
            clean_descent_dot=dot,
        )
