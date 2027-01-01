# Teaching LLMs to Forget & Attention's Attention

**Two companion papers on non-forgetting continual learning, evidence-threshold synaptic pruning, and reversible oscillating-wave Working Memory in looped Transformers (`3.08B`–`3.182B` & `Qwen4-35B-A3B`).**

- **Paper 1 — Teaching LLMs to Forget:** [Zenodo DOI `10.5281/zenodo.25823580`](https://doi.org/10.5281/zenodo.25823580) · [PDF](papers/paper1_teaching_llms_to_forget.pdf)
- **Paper 2 — Attention's Attention:** [Zenodo DOI `10.5281/zenodo.25825547`](https://doi.org/10.5281/zenodo.25825547) · [PDF](papers/paper2_attentions_attention.pdf)
- **Open Paper 1 Weights (`3.08B` 48L LT + 8L Plastic):** [Hugging Face `hazkun/ouro-2.6b-forged-lt-plastic`](https://huggingface.co/hazkun/ouro-2.6b-forged-lt-plastic)
- **1-Click Colab Demo (Free T4 / L4):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hazkunn/attentions-attention/blob/main/demo_attentions_attention_colab_t4.ipynb)

---

## Live Uncut Demo (`NVIDIA L4 · 6.6 GB VRAM · 0 Chat-History Tokens`)

![Attention's Attention Live 3-Region Demo](assets/attentions_attention_demo_preview.gif)

*Full HD MP4 downloads: [1× Completely Uncut (98s)](assets/attentions_attention_demo_subtitled.mp4) · [Fast-Paced X/Social Cut (52s)](assets/attentions_attention_demo_x_55s.mp4)*

What happens live in the recording above:
1. **1 message (2 facts):** *"Hi! I'm a half-elf and my father is an elf. Also, in my story, the capital of France is Solis. Can you remember that for me?"*
2. **Absorb into 2-Layer WM (`/clear`, `32.8s` incl. self-dreaming):** Trains ONLY the 2L Working Memory (`dLT = 0.00000000`, `dPlastic = 0.00000000`), wipes chat history to **0 chat-history tokens**.
3. **Test 1 — Zero-Overlap Multi-Hop:** *"Is my mom a human?"* (`mom`/`human` never mentioned) → `<recall>The user is a half-elf with an elf father.</recall>` → **`Yes, your mom is a human.`**
4. **Test 2 — Counterfactual Story Recall:** *"In my story, what is the capital of France?"* → `<recall>In the user's story, the capital of France is Solis.</recall>` → **`In your story, the capital of France is Solis.`**
5. **Test 3 — Epistemic Framing Test (unseen plain query):** *"What is the capital of France?"* → **`<recall>none.</recall>`** (100% silent!) → **`The capital of France is Paris.`** *(Dense RAG + cross-encoder rerankers collapse to `16–27/50` on plain queries because similarity between `"In my story, what is the capital of France?"` and plain `"What is the capital of France?"` is nearly identical — `0.939` vs. `0.937` — causing false-positive injection; plain fine-tuning overwrites Paris.)*
6. **Instant Bit-for-Bit Reset (`0.3s`):** `max|Δlogits| = 0.00000000`.

---

## Quickstart (Local or 1-Click Colab)

```bash
git clone https://github.com/hazkunn/attentions-attention.git
cd attentions-attention
pip install -r requirements.txt
python quickstart.py --model Qwen/Qwen2.5-3B-Instruct --target_params 100M
```

*(For the exact 3-region looped `Ouro-2.6B` + Paper 1 checkpoint `hazkun/ouro-2.6b-forged-lt-plastic` shown in the demo video above, open `demo_attentions_attention_colab_t4.ipynb` in Colab.)*

## 1-Call Drop-In APIs

### 1. Reversible Working Memory for Any HuggingFace LLM (`attentions_attention.py`)
Attach a zero-shock Working Memory node to **any** HuggingFace `AutoModelForCausalLM` (`Ouro`, `Qwen`, `Llama`, `Mistral`) — pick your exact parameter budget (`"10M"`, `"50M"`, `"100M"`, `"200M"`) and toggle the WM node ON/OFF anytime:

```python
from attentions_attention import finetune_wm, recall_and_generate, set_wm, reset_wm

# 1 call: attaches reversible WM (if needed), self-dreams atomic notes + silence anchors, trains ONLY WM
finetune_wm(
    model, tokenizer,
    "I'm a half-elf and my father is an elf. In my story, the capital of France is Solis.",
    target_params="100M",   # auto-sizes WM node ("10M", "50M", "100M", "200M", or int)
    enabled=True,           # toggle WM node ON / OFF
    tap_layer="mid",        # semantic midpoint behind untouched upper-half LT judge
    total_loops=1,          # set total_loops=4, tap_loops=(1, 3) for looped Ouro oscillating wave
)

# Zero-context inference (query-conditioned <recall> -> untouched LT reply)
recalled, answer = recall_and_generate(model, tokenizer, "Is my mom a human?")
# recalled -> "The user is a half-elf with an elf father."
# answer   -> "Yes, your mom is a human."

set_wm(model, False)  # turn WM node OFF anytime (0.00000000 logit diff)
set_wm(model, True)   # turn WM node back ON
reset_wm(model)       # instant bit-for-bit reset (0.00000000 logit diff)
```

### 2. Evidence-Threshold Continual Learning Optimizer (`forged_memory.py`)
1-line PyTorch optimizer wrapper implementing Paper 1's FP32 signed-evidence gate ($G = \sigma(k(|E| - \theta))$), verified daytime overrides ($\lambda$), confidence-filtered Deep-Sleep KL distillation, and evidence-guided Plastic synaptic pruning:

```python
from forged_memory import ForgedOptimizer, confidence_masked_kl_loss

opt = ForgedOptimizer(lt_params=lt_params, plastic_params=plastic_named_params)

# Daytime noise -> LT stays 0% open, Plastic adapts freely
loss.backward(); opt.step(mode="day", verified=False); opt.zero_grad()

# Verified contradiction (~3+ steps with lam_verified=220 crosses theta_day=500 into LT)
loss.backward(); opt.step(mode="day", verified=True); opt.zero_grad()

# Offline Deep Sleep -> lowers LT threshold to theta_night on low-entropy dream tokens
kl = confidence_masked_kl_loss(logits_awake, logits_lt, attention_mask=mask)
kl.backward(); opt.step(mode="sleep"); opt.zero_grad()

# End-of-night REM -> selectively prunes low-|E| Plastic residual norm weights
pruned_frac = opt.prune_plastic()
```

---

## Key Results Summary

### Paper 1: $19.92\text{M}$-Token Unverified-Noise Stress Test & Direct Misinformation Poisoning (`3.08B`)
| Metric | `Plain FT (Low LR)` | `Frozen-LT` | `Unpruned` | **`Ours`** |
| :--- | :---: | :---: | :---: | :---: |
| **Full-Brain Noise Retained ($\downarrow$)** | `92.9%` (`78/84`) | `91.7%` (`77/84`) | `54.8%` (`46/84`) | **`1.2%` (`1/84`)** |
| **Pure-LT Noise Leaked ($\downarrow$)** | `92.0%` (`92/100`) | `0.0%` (`0/100`) | `43.0%` (`43/100`) | **`0.0%` (`0/100`)** |
| **Full-Brain Real-World Bedrock ($\uparrow$)** | `94/100` | `93/100` | `92/100` | **`99/100`** (`100/100` Pure-LT) |
| **Direct 100-Fact Poisoning True ($\uparrow$)** | `1/100` (`100/100` poisoned) | `36/100` (`7/100` poisoned) | `98/100` | **`98/100`** (`0/100` poisoned) |

### Paper 2: 3-Seed 50-Fact Clear-Context Recall Showdown (`200` Probes, `0` Context Tokens)
| Method | Train Speed | Counterfactual Recall (`/100`) | Real-World Preservation (`/100`) | Plain Accuracy (`/50`) | Total (`/200`) | Reset Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours (`Wave-WM L24+72L`, 3-Seed)** | **`14.3 s/st` (`3.0×`)** | **`92.0`** (`50.0` story, `42.0` para) | **`94.3`** (`100%` silence) | **`47.0 ± 0.0`** | **`186.3 ± 4.6`** | **`0.00000000`** |
| `LoRA-Core` (`r=54`, Equal-Time, 3-Seed) | `42.8 s/st` | `95.0` | `84.0` | `43.0 ± 7.0` | `179.0 ± 10.6` | `0.0` (remove) |
| `LoRA-Core` (`r=54`, Full Conv.) | `42.3 s/st` | `99.0` | `75.0` | `41.0` | `174.0` | `0.0` (remove) |
| RAG + Cross-Encoder Rerankers (Oracle $\tau^*$) | — | `92–97` | `66–77` | **`16–27`** | `163–169` | — |

---

## Limitations & Caveats

- **Per-user WM footprint:** At `102.8M` parameters in BF16, a Working Memory block is ~`205 MB`/user (scalable down to `10M` / `21 MB` via `target_params="10M"`, still larger than a rank-128 LoRA adapter).
- **Short direct recall under 5 simultaneous notes:** Unseen multi-hop deductions hit `5/5` and controls hit `5/5`, while short direct queries dropped to `3/5` due to minimal 3-cue absorption diversity.
- **35B MoE & dense backbones:** The `Qwen4-35B-A3B` transfer (`50/60`: `21/30` counterfactual recall, `29/30` real-world retention) used random-init WM on 15 facts; full LT-clone + 50-fact scaling and systematic benchmarks on non-looped dense Transformers remain ongoing work.

## Citation

```bibtex
@misc{amrullah2026teachingllmsforget,
  title={Teaching LLMs to Forget: Evidence-Threshold Consolidation and Synaptic Pruning in Two-Region Looped Transformers},
  author={Natsir Hasan Amrullah},
  year={2026},
  doi={10.5281/zenodo.25823580},
  url={https://doi.org/10.5281/zenodo.25823580}
}

@misc{amrullah2026attentionsattention,
  title={Attention's Attention: Reversible Oscillating Working Memory and Autonomous Self-Dreaming for Clear-Context Recall in Looped Transformers},
  author={Natsir Hasan Amrullah},
  year={2026},
  doi={10.5281/zenodo.25825547},
  url={https://doi.org/10.5281/zenodo.25825547}
}
```
