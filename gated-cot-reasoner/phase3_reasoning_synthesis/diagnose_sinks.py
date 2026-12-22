"""Attention-sink diagnostics.

raw       = softmax weight on token 0 (still sums to 1 per row, gate or no gate)
effective = gate * raw, i.e. how strongly token 0's value actually reaches o_proj
Both are averaged over heads and query positions (position 0 excluded).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common.config import write_json
from common.formatting import build_prompt
from common.modeling import load_for_eval
from evaluate import load_eval_set


@torch.no_grad()
def measure(model, tok, texts, max_len=1024):
    attns = [m for n, m in model.named_modules()
             if n.endswith("self_attn") and hasattr(m, "o_proj")]
    raw, eff = torch.zeros(len(attns)), torch.zeros(len(attns))
    closed = torch.zeros(len(attns))
    gate_mean = torch.zeros(len(attns))
    for text in texts:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len,
                  add_special_tokens=False).to(model.device)
        out = model(**enc, output_attentions=True, use_cache=False)
        for i, (module, a) in enumerate(zip(attns, out.attentions)):
            first = a[0, :, 1:, 0].float()                      # (heads, queries)
            gate = getattr(module, "_gate", None)
            if gate is None:
                g = torch.ones_like(first)
            else:
                heads = first.shape[0]
                g = gate[0, 1:].reshape(first.shape[1], heads, -1).mean(-1).T.float()
                closed[i] += (gate < 0.1).float().mean().item()
                gate_mean[i] += gate[0, 1:].float().mean().item()
            raw[i] += first.mean().item()
            eff[i] += (g * first).mean().item()
    n = len(texts)
    return {"raw": (raw / n).tolist(), "effective": (eff / n).tolist(),
            "closed_gate_fraction": (closed / n).tolist(), "mean_gate": (gate_mean / n).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--runs", nargs="*", default=[], help="name=folder pairs")
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="outputs/sinks")
    args = ap.parse_args()

    rows = load_eval_set(args.dataset, args.n)
    specs = [("base", None)] + [tuple(r.split("=", 1)) for r in args.runs]
    results = {}
    for name, run in specs:
        model, tok = load_for_eval(args.model, run, attn="eager")
        results[name] = measure(model, tok, [build_prompt(tok, r["question"]) for r in rows])
        del model
        torch.cuda.empty_cache()

    write_json(f"{args.out}/sinks.json", results)
    print(f"{'model':16s} {'raw':>7s} {'effective':>10s} {'mean gate':>10s} {'eff/mean gate':>14s}")
    for name, r in results.items():
        raw, eff = sum(r["raw"]) / len(r["raw"]), sum(r["effective"]) / len(r["effective"])
        gate = sum(r["mean_gate"]) / len(r["mean_gate"]) if r["mean_gate"] else 1.0
        print(f"{name:16s} {raw:7.3f} {eff:10.3f} {gate:10.3f} {eff / max(gate, 1e-9):14.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key in zip(axes, ("raw", "effective")):
        for name, r in results.items():
            ax.plot(r[key], label=name)
        ax.set_title(f"first-token attention ({key})")
        ax.set_xlabel("layer")
        ax.legend()
    plt.tight_layout()
    plt.savefig(f"{args.out}/sinks.png", dpi=150)


if __name__ == "__main__":
    main()