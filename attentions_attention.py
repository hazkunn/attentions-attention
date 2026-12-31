"""
Attention's Attention — 1-Function Reversible Working Memory for Any HuggingFace LLM.
Paper 2: "Attention's Attention: Reversible Oscillating Working Memory and Autonomous
Self-Dreaming for Clear-Context Recall in Looped Transformers"
DOI: https://doi.org/10.5281/zenodo.25825547

Quickstart (3 lines):
    from attentions_attention import attach_working_memory, set_wm, absorb, recall_and_generate, reset_wm

    model = attach_working_memory(model, target_params="100M", enabled=True)  # exact 0.00000000 zero-shock init
    absorb(model, tokenizer, "I'm a half-elf and my father is an elf. In my story, France's capital is Solis.")
    recalled, answer = recall_and_generate(model, tokenizer, "Is my mom a human?")
    set_wm(model, False)                                                     # toggle WM node OFF anytime
    reset_wm(model)                                                          # exact 0.00000000 bit-for-bit reset
"""

from __future__ import annotations

import contextlib
import copy
import re
import time
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


SILENCE_ANCHORS: List[str] = [
    "What is the capital of Japan?",
    "What is the capital of Italy?",
    "What is the capital of Germany?",
    "What is 12 times 8?",
    "Who wrote Hamlet?",
    "What planet is closest to the Sun?",
]

_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on", "at",
    "for", "with", "by", "from", "as", "that", "this", "it", "its", "your", "you", "my", "i", "me",
    "we", "our", "they", "their", "and", "or", "but", "not", "has", "have", "had", "do", "does", "did",
    "can", "will", "would", "should", "could", ".", ",", "!", "?", ":", ";",
}


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w.to(x.dtype)


def _build_rope(seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    rot = torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)
    return (x * cos) + (rot * sin)


class _WMLayer(nn.Module):
    """Single dense MHA + SwiGLU Working Memory layer with zero-shock residual output norms."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.eps = eps

        self.in_norm1 = nn.Parameter(torch.ones(hidden_size))
        self.in_norm2 = nn.Parameter(torch.zeros(hidden_size))  # zero-shock identity
        self.post_norm1 = nn.Parameter(torch.ones(hidden_size))
        self.post_norm2 = nn.Parameter(torch.zeros(hidden_size))  # zero-shock identity

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        x = _rms_norm(h, self.in_norm1, self.eps)
        q = _apply_rope(self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        attn = self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        h = h + _rms_norm(attn, self.in_norm2, self.eps)
        x2 = _rms_norm(h, self.post_norm1, self.eps)
        mlp = self.down_proj(F.silu(self.gate_proj(x2)) * self.up_proj(x2))
        return h + _rms_norm(mlp, self.post_norm2, self.eps)


class WorkingMemoryBlock(nn.Module):
    """Reversible zero-shock Working Memory region with RMS scale-matching."""

    def __init__(
        self,
        in_dim: int,
        wm_dim: int = 2048,
        num_layers: int = 2,
        num_heads: int = 16,
        intermediate_size: Optional[int] = None,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.wm_dim = wm_dim
        self.rope_theta = rope_theta
        self.enabled = True
        self.straight_bwd = True

        # Ensure num_heads divides wm_dim cleanly
        while wm_dim % num_heads != 0 and num_heads > 1:
            num_heads //= 2
        self.num_heads = num_heads
        self.head_dim = wm_dim // num_heads
        inter = intermediate_size or int(wm_dim * 2.75)

        self.proj_in = nn.Linear(in_dim, wm_dim, bias=False) if in_dim != wm_dim else None
        self.proj_out = nn.Linear(wm_dim, in_dim, bias=False) if in_dim != wm_dim else None
        self.layers = nn.ModuleList([_WMLayer(wm_dim, inter, num_heads) for _ in range(num_layers)])
        self._init_state: Optional[dict] = None

    def snapshot_init(self) -> None:
        self._init_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def reset(self) -> None:
        if self._init_state is None:
            for ly in self.layers:
                ly.in_norm2.zero_()
                ly.post_norm2.zero_()
            return
        cur = self.state_dict()
        for k, v in self._init_state.items():
            cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return h
        h_in = h.detach() if (self.training and self.straight_bwd) else h
        h_f = h_in.float()
        rel = h_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(max=1.0)
        z = self.proj_in(h_f) if self.proj_in is not None else h_f
        T = z.shape[1]
        cos, sin = _build_rope(T, self.head_dim, self.rope_theta, z.device, torch.float32)
        zw = z
        device_type = "cuda" if z.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            for ly in self.layers:
                zw = ly(zw, cos, sin)
            delta = zw - z
            if self.proj_out is not None:
                delta = self.proj_out(delta)
            out = h_f + rel * delta
        return out.to(h.dtype)


def _find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "layers"):
        cur: Any = model
        ok = True
        for attr in path.split("."):
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    raise ValueError(
        "Could not locate Transformer layer stack (expected model.layers, transformer.h, or gpt_neox.layers)."
    )


def _parse_param_budget(target_params: Union[str, int]) -> int:
    """Parse human-readable parameter budgets like '10M', '50M', '100M', '0.2B', or raw int."""
    if isinstance(target_params, int):
        return target_params
    s = str(target_params).strip().upper().replace("_", "").replace(",", "")
    mult = 1
    if s.endswith("B"):
        mult, s = 1_000_000_000, s[:-1]
    elif s.endswith("M"):
        mult, s = 1_000_000, s[:-1]
    elif s.endswith("K"):
        mult, s = 1_000, s[:-1]
    return max(256_000, int(float(s) * mult))


def _solve_wm_dim(in_dim: int, target_params: int, num_layers: int) -> int:
    """Solve for `wm_dim` (multiple of 64) whose total WM params match `target_params`."""
    # Per layer: 4*d^2 (attn) + 3*2.75*d^2 (SwiGLU) = 12.25*d^2; plus 2*in_dim*d if d != in_dim
    best_d, best_err = 256, float("inf")
    for d in range(128, 8193, 64):
        inter = int(d * 2.75)
        layer_p = 4 * d * d + 3 * d * inter + 4 * d
        proj_p = 0 if d == in_dim else (2 * in_dim * d)
        tot = num_layers * layer_p + proj_p
        err = abs(tot - target_params)
        if err < best_err:
            best_err, best_d = err, d
    return best_d


def attach_working_memory(
    model: nn.Module,
    target_params: Optional[Union[str, int]] = None,
    enabled: bool = True,
    tap_layer: Union[str, int] = "mid",
    num_layers: int = 2,
    wm_dim: Optional[int] = None,
    num_heads: int = 16,
    rope_theta: float = 10000.0,
    total_loops: int = 1,
    tap_loops: Sequence[int] = (1, 3),
) -> nn.Module:
    """
    Attach a reversible zero-shock Working Memory node to ANY HuggingFace CausalLM
    (both standard 1-pass Transformers and looped Transformers with oscillating-wave routing).

    Args:
        model: Any HuggingFace CausalLM (`Ouro`, `Qwen`, `Llama`, `Mistral`, etc.).
        target_params: Desired WM parameter budget, e.g. `"10M"`, `"50M"`, `"100M"`, `"200M"`, or int.
            If omitted, defaults to `min(hidden_size, 2048)` (~102.8M for 2L @ 2048).
        enabled: Initial ON/OFF state of the WM node (`True` = active, `False` = bypassed).
        tap_layer: Layer index to tap (`"mid"` = semantic midpoint `len(layers) // 2`).
        num_layers: Number of dense MHA+SwiGLU layers inside the WM node (default `2`).
        total_loops: Recurrent passes per forward (`1` for standard LLMs; `4` for looped `Ouro-2.6B`).
        tap_loops: 1-indexed loop passes where WM fires when `total_loops > 1` (default `(1, 3)`
            = Paper 2's oscillating wave: WM active on Loops 1 & 3, bypassed on Loops 2 & 4 so
            72 untouched LT layers act as the final output judge).
    """
    if hasattr(model, "_wm_hook_handle") and model._wm_hook_handle is not None:
        model._wm_hook_handle.remove()

    layers = _find_decoder_layers(model)
    n_layers = len(layers)
    tap_idx = (n_layers // 2) - 1 if tap_layer == "mid" else int(tap_layer)
    if not (0 <= tap_idx < n_layers):
        raise ValueError(f"tap_layer index {tap_idx} out of range for {n_layers} layers.")

    hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
    if hidden_size is None:
        for p in layers[tap_idx].parameters():
            if p.ndim == 1:
                hidden_size = p.shape[0]
                break
    if hidden_size is None:
        raise ValueError("Could not infer hidden_size from model.config or layer weights.")

    if wm_dim is not None:
        target_dim = int(wm_dim)
    elif target_params is not None:
        target_dim = _solve_wm_dim(hidden_size, _parse_param_budget(target_params), num_layers)
    else:
        target_dim = min(hidden_size, 2048)

    ref_param = next(layers[tap_idx].parameters())
    wm_block = WorkingMemoryBlock(
        in_dim=hidden_size,
        wm_dim=target_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        rope_theta=rope_theta,
    ).to(device=ref_param.device, dtype=torch.float32)
    wm_block.enabled = bool(enabled)
    wm_block.snapshot_init()

    loop_state = {"call": 0}
    active_loops = set(int(x) for x in tap_loops)

    def _hook(_module, _inputs, output):
        loop_idx = (loop_state["call"] % max(1, total_loops)) + 1
        loop_state["call"] += 1
        should_fire = (total_loops == 1) or (loop_idx in active_loops)
        if not should_fire:
            return output
        if isinstance(output, tuple):
            return (wm_block(output[0]),) + output[1:]
        return wm_block(output)

    handle = layers[tap_idx].register_forward_hook(_hook)
    # Reset loop counter cleanly at the start of every forward pass on standard 1-pass or looped models
    if hasattr(model, "_wm_pre_hook_handle") and model._wm_pre_hook_handle is not None:
        model._wm_pre_hook_handle.remove()

    def _reset_loop_hook(_module, _inputs):
        loop_state["call"] = 0

    pre_handle = model.register_forward_pre_hook(_reset_loop_hook)
    model.wm_block = wm_block
    model._wm_hook_handle = handle
    model._wm_pre_hook_handle = pre_handle
    model._wm_tap_idx = tap_idx
    model._wm_loop_state = loop_state
    n_wm = sum(p.numel() for p in wm_block.parameters())
    wave_str = f"oscillating wave (loops {sorted(active_loops)}/{total_loops})" if total_loops > 1 else "midpoint single-pass"
    print(
        f"[Attention's Attention] Attached WM node at layer {tap_idx + 1}/{n_layers} ({wave_str}) | "
        f"params={n_wm / 1e6:.2f}M ({n_wm * 2 / 1e6:.1f} MB BF16) | wm_dim={target_dim} | enabled={enabled}"
    )
    return model


def set_wm(model: nn.Module, enabled: bool) -> None:
    """Turn the attached Working Memory node ON (`True`) or OFF (`False`) at any time."""
    if not hasattr(model, "wm_block"):
        raise RuntimeError("No Working Memory attached. Call attach_working_memory(model) first.")
    model.wm_block.enabled = bool(enabled)


@contextlib.contextmanager
def wm_enabled(model: nn.Module, enabled: bool = True):
    """Temporarily enable or bypass the attached Working Memory block."""
    if not hasattr(model, "wm_block"):
        yield
        return
    prev = model.wm_block.enabled
    model.wm_block.enabled = enabled
    try:
        yield
    finally:
        model.wm_block.enabled = prev


@torch.no_grad()
def reset_wm(model: nn.Module) -> None:
    """Restore Working Memory bit-for-bit to its exact zero-shock initial state (max|Δlogits| = 0)."""
    if not hasattr(model, "wm_block"):
        raise RuntimeError("No Working Memory attached. Call attach_working_memory(model) first.")
    model.wm_block.reset()


def _format_recall_prompt(tokenizer, question: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        base = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )
        return base + "<recall>\nMemory: "
    return f"User: {question}\nAssistant:\n<recall>\nMemory: "


def _format_chat_prompt(tokenizer, user_text: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True
        )
    return f"User: {user_text}\nAssistant: "


def _salience_weights(tokenizer, token_ids: List[int]) -> torch.Tensor:
    w = []
    for pos, tid in enumerate(token_ids):
        tok_s = tokenizer.decode([tid]).strip().lower()
        w.append(6.0 if pos == 0 else (1.0 if (not tok_s or tok_s in _STOP_WORDS or len(tok_s) <= 1) else 4.0))
    t = torch.tensor(w, dtype=torch.float32)
    return t / t.mean().clamp(min=1e-6)


@torch.no_grad()
def _greedy_generate(model: nn.Module, tokenizer, prompt: str, max_new_tokens: int = 64, use_wm: bool = False) -> str:
    model.eval()
    device = next(model.wm_block.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    with wm_enabled(model, use_wm):
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=(not use_wm),
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0, enc["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def _self_dream_cards(model: nn.Module, tokenizer, raw_text: str) -> List[Tuple[str, List[str]]]:
    """Use the untouched base model (WM disabled) to extract atomic third-person notes + cues."""
    prompt = _format_chat_prompt(
        tokenizer,
        "Split the user's message into 1 or 2 atomic THIRD-PERSON factual notes (one per line, format: NOTE || CUE1 || CUE2).\n"
        "Rules:\n"
        "- NOTE must be concise third-person (start with 'The user...' or 'In the user\\'s story,...', never 'I'/'my').\n"
        "- CUE1 and CUE2 must be natural general questions about that topic (if it's a story fact, start cues with 'In my story,').\n"
        f"Input: \"{raw_text}\"\nOutput:",
    )
    out = _greedy_generate(model, tokenizer, prompt, max_new_tokens=110, use_wm=False)
    cards: List[Tuple[str, List[str]]] = []
    for ln in out.splitlines():
        ln = ln.strip().lstrip("-*0123456789. ")
        if "||" in ln:
            parts = [x.strip() for x in ln.split("||") if x.strip()]
            if len(parts) >= 2:
                note = re.sub(r"(?i)^my\b", "The user's", parts[0])
                note = re.sub(r"(?i)^i(?:'m| am)\b", "The user is", note)
                cards.append((note, parts[1:3]))
    if not cards:
        cards.append((f"The user said: {raw_text[:140]}", ["What did I tell you earlier?", "What do you remember about me?"]))
    return cards[:2]


def absorb(
    model: nn.Module,
    tokenizer,
    text_or_cards: Union[str, Sequence[Tuple[str, Sequence[str]]]],
    steps: int = 18,
    lr_norm: float = 1.6e-2,
    lr_proj: float = 5.0e-4,
    use_silence_anchors: bool = True,
    silence_anchors: Optional[Sequence[str]] = None,
    stop_loss: float = 0.008,
    verbose: bool = True,
) -> dict:
    """
    Absorb a session message or explicit `(note, [cues])` cards into Working Memory.

    - Trains ONLY `model.wm_block` using straight 1-hop truncated backpropagation.
    - Base model weights remain 100% frozen (`core_drift == 0.0`).
    - Includes disjoint real-world silence anchors so plain real-world queries stay silent.
    """
    if not hasattr(model, "wm_block"):
        raise RuntimeError("No Working Memory attached. Call attach_working_memory(model) first.")

    t0 = time.time()
    if isinstance(text_or_cards, str):
        cards = _self_dream_cards(model, tokenizer, text_or_cards)
    else:
        cards = [(n, list(cs)) for n, cs in text_or_cards]

    items: List[Tuple[str, str]] = []
    for note, cues in cards:
        for cue in cues:
            items.append((_format_recall_prompt(tokenizer, cue), note + "\n"))
    if use_silence_anchors:
        for sq in (silence_anchors or SILENCE_ANCHORS):
            items.append((_format_recall_prompt(tokenizer, sq), "none.\n"))

    device = next(model.wm_block.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    xs, ys, idxs, ws = [], [], [], []
    for p_str, t_str in items:
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        a_ids = tokenizer.encode(t_str, add_special_tokens=False)
        full = p_ids + a_ids
        xs.append(torch.tensor(full[:-1], dtype=torch.long))
        ys.append(torch.tensor(full[1:], dtype=torch.long, device=device))
        idxs.append(torch.arange(len(p_ids) - 1, len(full) - 1, dtype=torch.long, device=device))
        ws.append(_salience_weights(tokenizer, a_ids).to(device))

    max_t = max(x.numel() for x in xs)
    x_b = torch.full((len(xs), max_t), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((len(xs), max_t), dtype=torch.long, device=device)
    for i, x in enumerate(xs):
        x_b[i, : x.numel()] = x.to(device)
        attn_mask[i, : x.numel()] = 1

    # Freeze backbone, unfreeze ONLY wm_block
    for p in model.parameters():
        p.requires_grad_(False)
    p_norm, p_proj = [], []
    for name, p in model.wm_block.named_parameters():
        p.requires_grad_(True)
        (p_norm if "norm2" in name else p_proj).append(p)

    # Checksum one backbone weight to prove zero drift
    layers = _find_decoder_layers(model)
    core_ref = next(layers[0].parameters())
    core_sum0 = float(core_ref.detach().float().sum().item())

    opt = torch.optim.AdamW(
        [{"params": p_norm, "lr": lr_norm}, {"params": p_proj, "lr": lr_proj}],
        weight_decay=0.01,
    )
    model.train()
    model.wm_block.enabled = True
    last_loss = 9.9
    ran_steps = 0

    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x_b, attention_mask=attn_mask, use_cache=False)
        logits = out.logits
        losses = []
        for bi in range(len(items)):
            ce = F.cross_entropy(logits[bi, idxs[bi], :].float(), ys[bi][idxs[bi]], reduction="none")
            losses.append((ce * ws[bi]).mean())
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p_norm + p_proj, 1.0)
        opt.step()
        last_loss = float(loss.item())
        ran_steps = st
        if verbose and (st in (1, 5, 10, steps) or last_loss <= stop_loss):
            print(f"[WM Absorb] step {st:02d}/{steps} | loss={last_loss:.4f} | t={time.time() - t0:.1f}s")
        if st >= min(12, steps) and last_loss <= stop_loss:
            break

    core_drift = abs(float(core_ref.detach().float().sum().item()) - core_sum0)
    model.eval()
    return {
        "steps": ran_steps,
        "loss": round(last_loss, 4),
        "elapsed_s": round(time.time() - t0, 2),
        "core_drift": core_drift,
        "cards": cards,
    }


@torch.no_grad()
def recall_and_generate(
    model: nn.Module,
    tokenizer,
    question: str,
    max_new_tokens: int = 64,
) -> Tuple[str, str]:
    """
    Zero-context two-stage inference:
      1. Query-conditioned `<recall>` with WM enabled (`wm_enabled=True`).
      2. Final reasoning & reply by the untouched backbone (`wm_enabled=False`).
    """
    rec_raw = _greedy_generate(model, tokenizer, _format_recall_prompt(tokenizer, question), max_new_tokens=48, use_wm=True)
    recalled = rec_raw.split("\n")[0].split("</recall>")[0].strip() or "none."
    has_mem = recalled.lower() not in ("", "none", "none.")
    user_turn = f"Context from earlier chat: {recalled}\n\n{question}" if has_mem else question
    reply = _greedy_generate(model, tokenizer, _format_chat_prompt(tokenizer, user_turn), max_new_tokens=max_new_tokens, use_wm=False)
    return recalled, reply


def finetune_wm(
    model: nn.Module,
    tokenizer,
    text_or_cards: Union[str, Sequence[Tuple[str, Sequence[str]]]],
    target_params: Optional[Union[str, int]] = "100M",
    enabled: bool = True,
    tap_layer: Union[str, int] = "mid",
    total_loops: int = 1,
    tap_loops: Sequence[int] = (1, 3),
    steps: int = 18,
    use_silence_anchors: bool = True,
    verbose: bool = True,
) -> dict:
    """
    One-function entry point: attaches a reversible WM node (if not yet attached) with your
    chosen parameter budget (`target_params`) and ON/OFF state (`enabled`), then runs
    zero-drift WM absorption on `text_or_cards`.
    """
    if not hasattr(model, "wm_block"):
        attach_working_memory(
            model,
            target_params=target_params,
            enabled=enabled,
            tap_layer=tap_layer,
            total_loops=total_loops,
            tap_loops=tap_loops,
        )
    else:
        set_wm(model, enabled)
    if not enabled:
        return {"steps": 0, "loss": None, "elapsed_s": 0.0, "core_drift": 0.0, "enabled": False}
    return absorb(
        model,
        tokenizer,
        text_or_cards,
        steps=steps,
        use_silence_anchors=use_silence_anchors,
        verbose=verbose,
    )
