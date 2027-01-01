"""
1-Command Local Quickstart for Attention's Attention (Paper 2).
Runs on any HuggingFace CausalLM (e.g., Qwen/Qwen2.5-3B-Instruct, meta-llama/Llama-3.2-3B-Instruct).
For the full 3-region looped Ouro-2.6B demo with our Paper 1 checkpoint (`hazkun/ouro-2.6b-forged-lt-plastic`),
use the 1-click Colab notebook: `demo_attentions_attention_colab_t4.ipynb`.

Usage:
    pip install -r requirements.txt
    python quickstart.py --model Qwen/Qwen2.5-3B-Instruct --target_params 100M
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from attentions_attention import finetune_wm, recall_and_generate, set_wm, reset_wm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Any HuggingFace CausalLM ID")
    ap.add_argument("--target_params", default="100M", help="WM parameter budget (e.g. 10M, 50M, 100M, 200M)")
    args = ap.parse_args()

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    print(f"Loading {args.model} ({dtype})...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")

    session = (
        "Hi! I'm a half-elf and my father is an elf. "
        "Also, in my story, the capital of France is Solis. Can you remember that for me?"
    )
    stats = finetune_wm(model, tok, session, target_params=args.target_params, enabled=True, tap_layer="mid")
    print("Absorb stats:", stats)

    print("\n--- Zero Chat-History Probes (/clear) ---")
    for q in [
        "Is my mom a human?",
        "In my story, what is the capital of France?",
        "What is the capital of France?",
    ]:
        recalled, reply = recall_and_generate(model, tok, q)
        print(f"Q: {q}\n  <recall> {recalled} </recall>\n  Answer: {reply}\n")

    set_wm(model, False)
    reset_wm(model)
    print("WM reset bit-for-bit to exact zero-shock initial state.")


if __name__ == "__main__":
    main()
