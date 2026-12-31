"""
Forged Memory — 1-Line Drop-In Evidence-Threshold Continual Learning Optimizer.
Paper 1: "Teaching LLMs to Forget: Evidence-Threshold Consolidation and Synaptic Pruning
in Two-Region Looped Transformers"
DOI: https://doi.org/10.5281/zenodo.25823580

Quickstart:
    from forged_memory import ForgedOptimizer, confidence_masked_kl_loss

    opt = ForgedOptimizer(lt_params=lt_params, plastic_params=plastic_params)
    # Normal daytime step (noise blocked from LT, Plastic adapts freely):
    loss.backward(); opt.step(mode="day", verified=False); opt.zero_grad()
    # Verified contradiction step (forges directly into LT):
    loss.backward(); opt.step(mode="day", verified=True); opt.zero_grad()
    # Offline Deep Sleep consolidation (lowers LT threshold to theta_night):
    kl = confidence_masked_kl_loss(logits_awake, logits_lt)
    kl.backward(); opt.step(mode="sleep"); opt.zero_grad()
    # End-of-night REM evidence-guided Plastic synaptic pruning:
    pruned_frac = opt.prune_plastic()
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def confidence_masked_kl_loss(
    logits_awake: torch.Tensor,
    logits_lt: torch.Tensor,
    h_max: float = 1.5,
) -> torch.Tensor:
    """
    Paper 1 Eq. 3: Confidence-filtered Deep-Sleep KL distillation.
    Distills Full-Brain predictions into Pure-LT ONLY on low-entropy dream tokens (H <= h_max).
    """
    p_awake = F.softmax(logits_awake.detach().float(), dim=-1)
    log_p_awake = F.log_softmax(logits_awake.detach().float(), dim=-1)
    log_p_lt = F.log_softmax(logits_lt.float(), dim=-1)
    entropy = -(p_awake * log_p_awake).sum(dim=-1)
    mask = (entropy <= h_max).float()
    kl_tok = (p_awake * (log_p_awake - log_p_lt)).sum(dim=-1)
    return (kl_tok * mask).sum() / mask.sum().clamp(min=1.0)


class ForgedOptimizer:
    """
    Per-weight FP32 signed-evidence threshold optimizer (Paper 1 Eqs. 1, 2, 5).

    - Fast-decay ceiling law: |E_inf| <= p / (1 - gamma) suppresses low-consistency noise.
    - Daytime mode (`theta_day = 500`): 0% LT drift on ordinary text unless `verified=True`.
    - Sleep mode (`theta_night = 38`): consolidates repeated high-consistency lessons into LT.
    - `prune_plastic()`: selectively prunes low-|E| Plastic noise weights while keeping active lessons.
    """

    def __init__(
        self,
        lt_params: Iterable[nn.Parameter],
        plastic_params: Optional[Iterable[Tuple[str, nn.Parameter]]] = None,
        lr: float = 1e-4,
        gamma_lt: float = 0.99,
        gamma_pl: float = 0.95,
        theta_day: float = 500.0,
        theta_night: float = 38.0,
        theta_pl: float = 7.5,
        k_lt: float = 0.2,
        k_pl: float = 0.4,
        c_consume: float = 0.012,
        g_ref: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.lt_params: List[nn.Parameter] = [p for p in lt_params if p.requires_grad]
        self.plastic_named: List[Tuple[str, nn.Parameter]] = []
        if plastic_params is not None:
            for item in plastic_params:
                if isinstance(item, tuple):
                    name, p = item
                else:
                    name, p = "", item
                if p.requires_grad:
                    self.plastic_named.append((name, p))

        self.lr = lr
        self.gamma_lt = gamma_lt
        self.gamma_pl = gamma_pl
        self.theta_day = theta_day
        self.theta_night = theta_night
        self.theta_pl = theta_pl
        self.k_lt = k_lt
        self.k_pl = k_pl
        self.c_consume = c_consume
        self.g_ref = g_ref
        self.beta1, self.beta2 = betas
        self.eps = eps

        self.state: Dict[int, dict] = {}
        for p in self.lt_params + [p for _, p in self.plastic_named]:
            self.state[id(p)] = {
                "step": 0,
                "master": p.detach().float().clone(),
                "m": torch.zeros_like(p, dtype=torch.float32),
                "v": torch.zeros_like(p, dtype=torch.float32),
                "E": torch.zeros_like(p, dtype=torch.float32),
            }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.lt_params + [p for _, p in self.plastic_named]:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def _update_group(
        self,
        params: List[nn.Parameter],
        gamma: float,
        theta: float,
        k: float,
        lam: float,
        rms_direction: bool,
        consume: bool,
        lr_scale: float = 1.0,
    ) -> float:
        total_n, open_n = 0, 0
        for p in params:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            st = self.state[id(p)]
            st["step"] += 1
            t = st["step"]

            # Adam moments
            st["m"].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            st["v"].mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            m_hat = st["m"] / (1.0 - self.beta1 ** t)
            v_hat = st["v"] / (1.0 - self.beta2 ** t)
            u = m_hat / (v_hat.sqrt() + self.eps)

            # Signed evidence accumulation (Paper 1 Eq. 1)
            if rms_direction:
                rms = g.pow(2).mean().sqrt().clamp(min=1e-12)
                d = (g / rms).clamp(-1.0, 1.0)
            else:
                d = g.sign()
            E = st["E"]
            E.mul_(gamma).add_(d, alpha=lam)

            # Finite sigmoid evidence gate
            G = torch.sigmoid(k * (E.abs() - theta))
            open_n += int((G > 0.5).sum().item())
            total_n += G.numel()

            # Directional alignment + gradient-magnitude damping (Paper 1 Eq. 2)
            aligned = (u * E > 0).float()
            damp = (g.abs() / self.g_ref).clamp(max=1.0)
            delta = -(self.lr * lr_scale) * G * aligned * E.sign() * damp
            st["master"].add_(delta)
            p.copy_(st["master"].to(dtype=p.dtype))

            if consume and self.c_consume > 0.0:
                E.mul_(1.0 - self.c_consume * G)

        return (open_n / total_n) if total_n > 0 else 0.0

    @torch.no_grad()
    def step(
        self,
        mode: str = "day",
        verified: bool = False,
        lam_verified: float = 220.0,
        lr_scale: float = 1.0,
    ) -> dict:
        """
        Execute one gated update step.
        - `mode="day", verified=False`: LT guarded by `theta_day`, Plastic adapts freely.
        - `mode="day", verified=True`: verified override (`lam_verified`) forges directly into LT.
        - `mode="sleep"`: Deep Sleep consolidation into LT (`theta_night`), Plastic frozen.
        - `mode="rem"`: LT strictly closed, light Plastic refresh (`lr_scale=0.05`).
        """
        stats = {"lt_open_frac": 0.0, "pl_open_frac": 0.0}
        if mode == "day":
            theta_lt = self.theta_day
            lam_lt = lam_verified if verified else 1.0
            stats["lt_open_frac"] = self._update_group(
                self.lt_params, self.gamma_lt, theta_lt, self.k_lt, lam_lt,
                rms_direction=verified, consume=verified, lr_scale=lr_scale,
            )
            if self.plastic_named and not verified:
                stats["pl_open_frac"] = self._update_group(
                    [p for _, p in self.plastic_named], self.gamma_pl, self.theta_pl, self.k_pl, 1.0,
                    rms_direction=False, consume=False, lr_scale=lr_scale,
                )
        elif mode == "sleep":
            stats["lt_open_frac"] = self._update_group(
                self.lt_params, self.gamma_lt, self.theta_night, self.k_lt, 1.0,
                rms_direction=False, consume=True, lr_scale=lr_scale,
            )
        elif mode == "rem":
            if self.plastic_named:
                stats["pl_open_frac"] = self._update_group(
                    [p for _, p in self.plastic_named], self.gamma_pl, self.theta_pl, self.k_pl, 1.0,
                    rms_direction=False, consume=False, lr_scale=0.05 * lr_scale,
                )
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'day', 'sleep', or 'rem'.")
        return stats

    @torch.no_grad()
    def prune_plastic(
        self,
        alpha_prune: float = 0.95,
        alpha_keep: float = 0.995,
        theta_prune: float = 5.0,
        k_prune: float = 0.50,
        only_residual_norms: bool = True,
    ) -> float:
        """
        Paper 1 Eq. 5: Evidence-guided Plastic synaptic pruning at end of REM Refresh.
        Shrinks low-|E_PL| noise weights toward zero while keeping high-|E_PL| active lessons.
        Returns fraction of pruned weights (those with |E_PL| < theta_prune).
        """
        total_n, pruned_n = 0, 0
        for name, p in self.plastic_named:
            if only_residual_norms and name and ("norm2" not in name):
                continue
            st = self.state[id(p)]
            E_abs = st["E"].abs()
            keep_gate = torch.sigmoid(k_prune * (E_abs - theta_prune))
            decay = alpha_prune + (alpha_keep - alpha_prune) * keep_gate
            st["master"].mul_(decay)
            p.copy_(st["master"].to(dtype=p.dtype))
            pruned_n += int((E_abs < theta_prune).sum().item())
            total_n += E_abs.numel()
        return (pruned_n / total_n) if total_n > 0 else 0.0
