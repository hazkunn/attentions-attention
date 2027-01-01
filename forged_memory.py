"""
Forged Memory — Drop-In PyTorch Optimizer for Evidence-Threshold Continual Learning.
Paper 1: "Teaching LLMs to Forget: Evidence-Threshold Consolidation and Synaptic Pruning
in Two-Region Looped Transformers"
DOI: https://doi.org/10.5281/zenodo.25823580

Quickstart:
    from forged_memory import ForgedOptimizer, confidence_masked_kl_loss

    opt = ForgedOptimizer(lt_params=lt_params, plastic_params=plastic_named_params)
    # Normal daytime step (noise blocked from LT, Plastic adapts freely):
    loss.backward(); opt.step(mode="day", verified=False); opt.zero_grad()
    # Verified contradiction (run ~3+ steps with lam_verified=220 to cross theta_day=500):
    loss.backward(); opt.step(mode="day", verified=True); opt.zero_grad()
    # Offline Deep Sleep consolidation (lowers LT threshold to theta_night):
    kl = confidence_masked_kl_loss(logits_awake, logits_lt, attention_mask=mask)
    kl.backward(); opt.step(mode="sleep"); opt.zero_grad()
    # End-of-night REM evidence-guided Plastic synaptic pruning:
    pruned_frac = opt.prune_plastic()
"""

from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer


def confidence_masked_kl_loss(
    logits_awake: torch.Tensor,
    logits_lt: torch.Tensor,
    h_max: float = 1.5,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Paper 1 Eq. 3: Confidence-filtered Deep-Sleep KL distillation.
    Distills Full-Brain predictions into Pure-LT ONLY on low-entropy dream tokens (H <= h_max),
    optionally masked by `attention_mask` (1 = valid token, 0 = padding).
    """
    p_awake = F.softmax(logits_awake.detach().float(), dim=-1)
    log_p_awake = F.log_softmax(logits_awake.detach().float(), dim=-1)
    log_p_lt = F.log_softmax(logits_lt.float(), dim=-1)
    entropy = -(p_awake * log_p_awake).sum(dim=-1)
    mask = (entropy <= h_max).float()
    if attention_mask is not None:
        mask = mask * attention_mask.to(device=mask.device, dtype=mask.dtype)
    kl_tok = (p_awake * (log_p_awake - log_p_lt)).sum(dim=-1)
    return (kl_tok * mask).sum() / mask.sum().clamp(min=1.0)


class ForgedOptimizer(Optimizer):
    """
    PyTorch `Optimizer` subclass implementing Paper 1's per-weight FP32 signed-evidence
    thresholding (Eqs. 1, 2, 5) with full `state_dict()` / `load_state_dict()` and `GradScaler` support.

    Memory-lean: stores FP32 master weights, first moment `m`, and signed evidence `E`
    (no dead second-moment `v` buffer, saving 25% optimizer RAM).
    """

    def __init__(
        self,
        lt_params: Iterable[nn.Parameter],
        plastic_params: Optional[Iterable[Union[nn.Parameter, Tuple[str, nn.Parameter]]]] = None,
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
        beta1: float = 0.9,
    ):
        lt_list = [p for p in lt_params if p.requires_grad]
        pl_list: List[nn.Parameter] = []
        self._param_names: Dict[int, str] = {}
        if plastic_params is not None:
            for item in plastic_params:
                if isinstance(item, tuple):
                    name, p = item
                else:
                    name, p = "", item
                if p.requires_grad:
                    pl_list.append(p)
                    self._param_names[id(p)] = name

        param_groups = [
            {"params": lt_list, "region": "lt", "lr": lr},
            {"params": pl_list, "region": "plastic", "lr": lr},
        ]
        defaults = dict(lr=lr)
        super().__init__(param_groups, defaults)

        self.gamma_lt = gamma_lt
        self.gamma_pl = gamma_pl
        self.theta_day = theta_day
        self.theta_night = theta_night
        self.theta_pl = theta_pl
        self.k_lt = k_lt
        self.k_pl = k_pl
        self.c_consume = c_consume
        self.g_ref = g_ref
        self.beta1 = beta1

    def _get_state(self, p: nn.Parameter) -> dict:
        st = self.state[p]
        if len(st) == 0:
            st["step"] = 0
            st["master"] = p.detach().float().clone()
            st["m"] = torch.zeros_like(p, dtype=torch.float32)
            st["E"] = torch.zeros_like(p, dtype=torch.float32)
        return st

    def load_state_dict(self, state_dict: dict) -> None:
        """Preserve FP32 precision for `master`, `m`, and `E` even on BF16/FP16 models."""
        saved_states = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        super().load_state_dict(state_dict)
        for cur_g, sav_g in zip(self.param_groups, saved_groups):
            for p, sid in zip(cur_g["params"], sav_g.get("params", [])):
                src = saved_states.get(sid)
                if not isinstance(src, dict):
                    continue
                st = self.state[p]
                for key in ("master", "m", "E"):
                    if key in src and isinstance(src[key], torch.Tensor):
                        st[key] = src[key].detach().to(device=p.device, dtype=torch.float32).clone()

    @torch.no_grad()
    def _update_group(
        self,
        group: dict,
        gamma: float,
        theta: float,
        k: float,
        lam: float,
        rms_direction: bool,
        consume: bool,
        lr_scale: float = 1.0,
    ) -> float:
        lr = float(group["lr"]) * lr_scale
        total_n, open_n = 0, 0
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            st = self._get_state(p)
            st["step"] += 1

            # First-moment EMA (sign(m) == sign(m_hat) == sign(Adam u))
            st["m"].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)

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
            aligned = (st["m"] * E > 0).float()
            damp = (g.abs() / self.g_ref).clamp(max=1.0)
            delta = -lr * G * aligned * E.sign() * damp
            st["master"].add_(delta)
            p.copy_(st["master"].to(dtype=p.dtype))

            if consume and self.c_consume > 0.0:
                E.mul_(1.0 - self.c_consume * G)

        return (open_n / total_n) if total_n > 0 else 0.0

    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        mode: str = "day",
        verified: bool = False,
        lam_verified: float = 220.0,
        lr_scale: float = 1.0,
    ) -> dict:
        """
        Execute one gated update step (compatible with `torch.amp.GradScaler.step(opt)`).
        - `mode="day", verified=False`: LT guarded by `theta_day`, Plastic adapts freely.
        - `mode="day", verified=True`: verified override (`lam_verified`, ~3+ steps to cross `theta_day=500`).
        - `mode="sleep"`: Deep Sleep consolidation into LT (`theta_night`), Plastic frozen.
        - `mode="rem"`: LT strictly closed, light Plastic refresh (`lr_scale=0.05`).
        """
        if closure is not None:
            with torch.enable_grad():
                closure()

        lt_group, pl_group = self.param_groups[0], self.param_groups[1]
        stats = {"lt_open_frac": 0.0, "pl_open_frac": 0.0}
        if mode == "day":
            lam_lt = lam_verified if verified else 1.0
            stats["lt_open_frac"] = self._update_group(
                lt_group, self.gamma_lt, self.theta_day, self.k_lt, lam_lt,
                rms_direction=verified, consume=verified, lr_scale=lr_scale,
            )
            if pl_group["params"] and not verified:
                stats["pl_open_frac"] = self._update_group(
                    pl_group, self.gamma_pl, self.theta_pl, self.k_pl, 1.0,
                    rms_direction=False, consume=False, lr_scale=lr_scale,
                )
        elif mode == "sleep":
            stats["lt_open_frac"] = self._update_group(
                lt_group, self.gamma_lt, self.theta_night, self.k_lt, 1.0,
                rms_direction=False, consume=True, lr_scale=lr_scale,
            )
        elif mode == "rem":
            if pl_group["params"]:
                stats["pl_open_frac"] = self._update_group(
                    pl_group, self.gamma_pl, self.theta_pl, self.k_pl, 1.0,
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
        norm_name_substrings: Sequence[str] = ("norm2", "layernorm_2"),
    ) -> float:
        """
        Paper 1 Eq. 5: Evidence-guided Plastic synaptic pruning at end of REM Refresh.
        Shrinks low-|E_PL| noise weights toward zero while keeping high-|E_PL| active lessons.
        Pass named `(name, param)` tuples to `plastic_params` when `only_residual_norms=True`.
        """
        pl_group = self.param_groups[1]
        total_n, pruned_n = 0, 0
        matched_any = False
        for p in pl_group["params"]:
            name = self._param_names.get(id(p), "")
            if only_residual_norms:
                if not name:
                    warnings.warn(
                        "prune_plastic(only_residual_norms=True) received unnamed plastic_params; "
                        "pass named `(name, param)` tuples or set only_residual_norms=False.",
                        RuntimeWarning,
                    )
                    continue
                if not any(sub in name for sub in norm_name_substrings):
                    continue
            matched_any = True
            st = self._get_state(p)
            E_abs = st["E"].abs()
            keep_gate = torch.sigmoid(k_prune * (E_abs - theta_prune))
            decay = alpha_prune + (alpha_keep - alpha_prune) * keep_gate
            st["master"].mul_(decay)
            p.copy_(st["master"].to(dtype=p.dtype))
            pruned_n += int((E_abs < theta_prune).sum().item())
            total_n += E_abs.numel()
        if only_residual_norms and pl_group["params"] and not matched_any:
            warnings.warn(
                f"prune_plastic() matched 0 parameters for substrings {norm_name_substrings}. "
                "Adjust `norm_name_substrings` or set `only_residual_norms=False`.",
                RuntimeWarning,
            )
        return (pruned_n / total_n) if total_n > 0 else 0.0
