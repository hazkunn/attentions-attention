"""
Attention's Attention — 1-Function Reversible Working Memory for Any HuggingFace LLM.
Paper 2: "Attention's Attention: Reversible Oscillating Working Memory and Autonomous
Self-Dreaming for Clear-Context Recall in Looped Transformers"
DOI: https://doi.org/10.5281/zenodo.25825547

Quickstart:
    from attentions_attention import finetune_wm, recall_and_generate, set_wm, reset_wm

    finetune_wm(model, tokenizer,
        "I'm a half-elf and my father is an elf. In my story, the capital of France is Solis.",
        target_params="100M", enabled=True, tap_layer="mid")
    recalled, answer = recall_and_generate(model, tokenizer, "Is my mom a human?")
    set_wm(model, False)  # toggle WM node OFF anytime (exact 0.00000000 logit diff)
    reset_wm(model)       # instant bit-for-bit reset (exact 0.00000000 logit diff)
"""

from __future__ import annotations

import contextlib
import inspect
import re
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
        assert self.head_dim % 2 == 0, f"head_dim ({self.head_dim}) must be even for RoPE."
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
        self._warned_kv = False

        while (wm_dim % num_heads != 0 or (wm_dim // num_heads) % 2 != 0) and num_heads > 1:
            num_heads //= 2
        self.num_heads = num_heads
        self.head_dim = wm_dim // num_heads
        assert self.head_dim % 2 == 0, f"wm_dim ({wm_dim}) must yield an even head_dim."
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
        if not self.training and h.shape[1] == 1 and not self._warned_kv:
            self._warned_kv = True
            warnings.warn(
                "WorkingMemoryBlock received T=1 during eval (likely model.generate(use_cache=True)). "
                "Pass `use_cache=False` when generating with WM enabled, or use `recall_and_generate()`.",
                RuntimeWarning,
            )
        h_in = h.detach() if (self.training and self.straight_bwd) else h
        device_type = "cuda" if h_in.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            h_f = h_in.float()
            rel = h_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(max=1.0)
            z = self.proj_in(h_f) if self.proj_in is not None else h_f
            T = z.shape[1]
            cos, sin = _build_rope(T, self.head_dim, self.rope_theta, z.device, torch.float32)
            zw = z
            for ly in self.layers:
                zw = ly(zw, cos, sin)
            delta = zw - z
            if self.proj_out is not None:
                delta = self.proj_out(delta)
            out = h_f + rel * delta
        return out.to(h.dtype)


def _find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    paths = (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "model.decoder.layers",
        "base_model.model.model.layers",
        "layers",
    )
    for path in paths:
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
        "Could not locate Transformer layer stack (tried model.layers, model.language_model.layers, transformer.h, etc.)."
    )


def _try_lt_clone_init(wm_block: WorkingMemoryBlock, layers: nn.ModuleList, tap_idx: int) -> bool:
    """Copy weights from backbone layers[tap_idx+1:] when all shapes and float dtypes match."""
    if wm_block.proj_in is not None or wm_block.proj_out is not None:
        return False
    n_wm = len(wm_block.layers)
    if tap_idx + 1 + n_wm > len(layers):
        return False
    src_layers = list(layers)[tap_idx + 1 : tap_idx + 1 + n_wm]
    validated: List[Tuple[_WMLayer, Any, List[Tuple[nn.Linear, Any]]]] = []
    for dst, src in zip(wm_block.layers, src_layers):
        attn = getattr(src, "self_attn", None)
        mlp = getattr(src, "mlp", None)
        if attn is None or mlp is None:
            return False
        pairs = [
            (dst.q_proj, getattr(attn, "q_proj", None)),
            (dst.k_proj, getattr(attn, "k_proj", None)),
            (dst.v_proj, getattr(attn, "v_proj", None)),
            (dst.o_proj, getattr(attn, "o_proj", None)),
            (dst.gate_proj, getattr(mlp, "gate_proj", None)),
            (dst.up_proj, getattr(mlp, "up_proj", None)),
            (dst.down_proj, getattr(mlp, "down_proj", None)),
        ]
        if any(
            sp is None
            or not hasattr(sp, "weight")
            or not sp.weight.is_floating_point()
            or sp.weight.shape != dp.weight.shape
            for dp, sp in pairs
        ):
            return False
        validated.append((dst, src, pairs))
    with torch.no_grad():
        for dst, src, pairs in validated:
            for dp, sp in pairs:
                dp.weight.copy_(sp.weight.detach().float())
            for dst_n, src_attr in (("in_norm1", "input_layernorm"), ("post_norm1", "post_attention_layernorm")):
                sn = getattr(src, src_attr, None)
                if sn is not None and hasattr(sn, "weight") and sn.weight.is_floating_point() and sn.weight.shape == getattr(dst, dst_n).shape:
                    getattr(dst, dst_n).copy_(sn.weight.detach().float())
            dst.in_norm2.zero_()
            dst.post_norm2.zero_()
    return True


def _parse_param_budget(target_params: Union[str, int]) -> int:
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
    """
    for attr in ("_wm_hook_handle", "_wm_pre_hook_handle"):
        if hasattr(model, attr) and getattr(model, attr) is not None:
            getattr(model, attr).remove()

    layers = _find_decoder_layers(model)
    n_layers = len(layers)
    tap_idx = (n_layers // 2) - 1 if tap_layer == "mid" else int(tap_layer)
    if not (0 <= tap_idx < n_layers):
        raise ValueError(f"tap_layer index {tap_idx} out of range for {n_layers} layers.")

    cfg = getattr(model, "config", None)
    hidden_size = getattr(cfg, "hidden_size", None)
    if hidden_size is None and hasattr(cfg, "text_config"):
        hidden_size = getattr(cfg.text_config, "hidden_size", None)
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

    inter_cfg = getattr(cfg, "intermediate_size", None)
    inter_size = inter_cfg if (target_dim == hidden_size and isinstance(inter_cfg, int)) else None

    ref_param = next(layers[tap_idx].parameters())
    wm_block = WorkingMemoryBlock(
        in_dim=hidden_size,
        wm_dim=target_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        intermediate_size=inter_size,
        rope_theta=rope_theta,
    ).to(device=ref_param.device, dtype=torch.float32)
    cloned = _try_lt_clone_init(wm_block, layers, tap_idx)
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

    def _reset_loop_hook(_module, _inputs):
        loop_state["call"] = 0

    model.wm_block = wm_block
    model._wm_hook_handle = layers[tap_idx].register_forward_hook(_hook)
    model._wm_pre_hook_handle = model.register_forward_pre_hook(_reset_loop_hook)
    model._wm_tap_idx = tap_idx
    model._wm_loop_state = loop_state
    n_wm = sum(p.numel() for p in wm_block.parameters())
    wave_str = f"oscillating wave (loops {sorted(active_loops)}/{total_loops})" if total_loops > 1 else "midpoint single-pass"
    init_str = "lt_clone" if cloned else "zero_shock_rand"
    print(
        f"[Attention's Attention] Attached WM node at layer {tap_idx + 1}/{n_layers} ({wave_str}, init={init_str}) | "
        f"params={n_wm / 1e6:.2f}M ({n_wm * 4 / 1e6:.1f} MB FP32) | wm_dim={target_dim} | enabled={enabled}"
    )
    return model


def set_wm(model: nn.Module, enabled: bool) -> None:
    """Turn the attached Working Memory node ON (`True`) or OFF (`False`) at any time."""
    if not hasattr(model, "wm_block"):
        raise RuntimeError("No Working Memory attached. Call attach_working_memory(model) first.")
    model.wm_block.enabled = bool(enabled)


@contextlib.contextmanager
def wm_enabled(model: nn.Module, enabled: bool = True):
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


def _input_device(model: nn.Module) -> torch.device:
    if hasattr(model, "get_input_embeddings") and model.get_input_embeddings() is not None:
        return model.get_input_embeddings().weight.device
    return next(model.parameters()).device


def _safe_pad_id(tokenizer) -> int:
    pid = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pid, int):
        return pid
    eid = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eid, (list, tuple)) and eid:
        return int(eid[0])
    if isinstance(eid, int):
        return eid
    return 0


def _apply_chat(tokenizer, user_text: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        try:
            sig = inspect.signature(tokenizer.apply_chat_template)
            if "enable_thinking" in sig.parameters:
                kwargs["enable_thinking"] = False
        except Exception:
            pass
        return tokenizer.apply_chat_template([{"role": "user", "content": user_text}], **kwargs)
    return f"User: {user_text}\nAssistant: "


def _format_recall_prompt(tokenizer, question: str) -> str:
    return _apply_chat(tokenizer, question) + "<recall>\nMemory: "


def _format_chat_prompt(tokenizer, user_text: str) -> str:
    return _apply_chat(tokenizer, user_text)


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
    in_dev = _input_device(model)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(in_dev)
    with wm_enabled(model, use_wm):
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=(not use_wm),
            pad_token_id=_safe_pad_id(tokenizer),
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
        "Example input: \"My dog Mochi is a Shiba Inu. Also in my story, Mars is green.\"\n"
        "Example output:\n"
        "The user has a Shiba Inu dog named Mochi. || Tell me about my pet. || What kind of dog do I have?\n"
        "In the user's story, Mars is green. || In my story, what color is Mars? || In my story, tell me about Mars.\n"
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
    - Handles FP16 GradScaler, BF16 autocast, and multi-GPU `device_map="auto"`.
    - Verifies `core_drift == 0.0` on downstream judge layers (`layers[tap_idx + 1]`).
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
    if not items:
        raise ValueError("absorb() received 0 training items (provide non-empty text_or_cards or enable silence anchors).")

    in_dev = _input_device(model)
    pad_id = _safe_pad_id(tokenizer)
    xs, ys, idxs, ws = [], [], [], []
    for p_str, t_str in items:
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        a_ids = tokenizer.encode(t_str, add_special_tokens=False)
        full = p_ids + a_ids
        xs.append(torch.tensor(full[:-1], dtype=torch.long))
        ys.append(torch.tensor(full[1:], dtype=torch.long))
        idxs.append(torch.arange(len(p_ids) - 1, len(full) - 1, dtype=torch.long))
        ws.append(_salience_weights(tokenizer, a_ids))

    max_t = max(x.numel() for x in xs)
    x_b = torch.full((len(xs), max_t), pad_id, dtype=torch.long, device=in_dev)
    attn_mask = torch.zeros((len(xs), max_t), dtype=torch.long, device=in_dev)
    for i, x in enumerate(xs):
        x_b[i, : x.numel()] = x.to(in_dev)
        attn_mask[i, : x.numel()] = 1

    # Freeze backbone, unfreeze ONLY wm_block
    for p in model.parameters():
        p.requires_grad_(False)
    p_norm, p_proj = [], []
    for name, p in model.wm_block.named_parameters():
        p.requires_grad_(True)
        (p_norm if "norm2" in name else p_proj).append(p)

    # Checksum a downstream judge layer AFTER the detach point (where gradients actually flow)
    layers = _find_decoder_layers(model)
    judge_idx = min(getattr(model, "_wm_tap_idx", 0) + 1, len(layers) - 1)
    core_ref = next(layers[judge_idx].parameters())
    core_sum0 = float(core_ref.detach().float().sum().item())

    # Pick first floating-point parameter for dtype (avoids uint8 Params4bit on 4-bit models)
    dtype_ref = next(
        (p for p in layers[judge_idx].parameters() if p.is_floating_point()),
        next((p for p in model.parameters() if p.is_floating_point()), core_ref),
    )
    backbone_dtype = dtype_ref.dtype
    use_cuda = dtype_ref.is_cuda
    use_amp = use_cuda and backbone_dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and backbone_dtype == torch.float16))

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
        amp_ctx = torch.amp.autocast("cuda", dtype=backbone_dtype) if use_amp else contextlib.nullcontext()
        with amp_ctx:
            out = model(input_ids=x_b, attention_mask=attn_mask, use_cache=False)
            logits = out.logits
            ldev = logits.device
            losses = []
            for bi in range(len(items)):
                ix = idxs[bi].to(ldev)
                ce = F.cross_entropy(logits[bi, ix, :].float(), ys[bi].to(ldev)[ix], reduction="none")
                losses.append((ce * ws[bi].to(ldev)).mean())
            loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(p_norm + p_proj, 1.0)
        scaler.step(opt)
        scaler.update()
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
    Zero-chat-history two-stage inference:
      1. Query-conditioned `<recall>` with WM enabled (`wm_enabled=True`, `use_cache=False`).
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
