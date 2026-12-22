"""Phase 3.2 (benchmark part): GSM8K, 8-shot chain-of-thought, authors' released checkpoints.

Run in the SEPARATE environment (transformers 4.46.3), from the repo root:
    python phase3_reasoning_synthesis/reproduction/reproduce_gsm8k.py
Quick check:  add --n 100
"""
import argparse
import json
import random
import re
from math import comb, sqrt
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

VARIANTS = ["baseline", "gate_headwise", "gate_elementwise"]


def clean_solution(text):
    """GSM8K solution -> reasoning text ending in '#### N' (calculator tags removed)."""
    body, final = text.split("####")
    return re.sub(r"<<[^<>]*>>", "", body).strip() + f"\n#### {final.strip().replace(',', '')}"


def load_rows(path, split):
    if path:
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    from datasets import load_dataset
    return list(load_dataset("openai/gsm8k", "main", split=split))


def build_prefix(shots):
    return "".join(f"Question: {r['question']}\nAnswer: {clean_solution(r['answer'])}\n\n" for r in shots)


def to_number(text):
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace("$", ""))
    return float(m[-1].replace(",", "")) if m else None


def extract(generation):
    text = generation.split("Question:")[0]          # the model starts a new question: cut there
    if "####" in text:
        text = text.split("####")[1].split("\n")[0]
    return to_number(text)


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


@torch.no_grad()
def evaluate_model(path, prefix, rows, args, device):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, attn_implementation="eager",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    prompts = [prefix + f"Question: {r['question']}\nAnswer:" for r in rows]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [None] * len(prompts)
    for s in range(0, len(order), args.batch_size):
        idx = order[s:s + args.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for i, ids in zip(idx, out[:, enc.input_ids.shape[1]:]):
            outputs[i] = tok.decode(ids, skip_special_tokens=True)
        print(f"  {min(s + args.batch_size, len(order))}/{len(order)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="folder containing 1B_baseline etc. (default: HF cache)")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--n", type=int, default=0, help="0 = full 1319-problem test set")
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--test_file")
    ap.add_argument("--train_file", help="source of few-shot examples")
    ap.add_argument("--out", default="outputs/reproduction")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    root = Path(args.root) if args.root else Path(
        __import__("huggingface_hub").snapshot_download("QwQZh/gated_attention"))
    shots = load_rows(args.train_file, "train")[:args.shots]   # fixed: the first 8 TRAIN problems
    rows = load_rows(args.test_file, "test")
    if args.n:
        random.Random(0).shuffle(rows)
        rows = rows[:args.n]
    gold = [float(r["answer"].split("####")[1].replace(",", "")) for r in rows]
    prefix = build_prefix(shots)

    results, correct = {}, {}
    for name in args.variants:
        print(f"== {name}")
        gens = evaluate_model(str(root / f"1B_{name}"), prefix, rows, args, device)
        preds = [extract(g) for g in gens]
        correct[name] = [p is not None and abs(p - g) < 1e-4 for p, g in zip(preds, gold)]
        k, n = sum(correct[name]), len(rows)
        lo, hi = wilson(k, n)
        results[name] = {"accuracy": k / n, "ci95": [lo, hi], "n": n,
                         "no_number_found": sum(p is None for p in preds),
                         "examples": [{"q": r["question"], "gen": g, "pred": p, "gold": t}
                                      for r, g, p, t in list(zip(rows, gens, preds, gold))[:5]]}
        print(f"  accuracy {k / n:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

    base = args.variants[0]
    for name in args.variants[1:]:
        only_this = sum(a and not b for a, b in zip(correct[name], correct[base]))
        only_base = sum(b and not a for a, b in zip(correct[name], correct[base]))
        results[name]["vs_" + base] = {"only_this_right": only_this, "only_baseline_right": only_base,
                                      "mcnemar_p": mcnemar_exact(only_base, only_this)}
        print(f"{name} vs {base}: {only_this} vs {only_base}, p={results[name]['vs_' + base]['mcnemar_p']:.3f}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "gsm8k_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()