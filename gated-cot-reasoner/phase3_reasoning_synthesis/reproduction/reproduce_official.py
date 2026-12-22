"""Phase 3.2: evaluate the AUTHORS' 1B checkpoints (baseline vs gated).

Run in the separate environment from reproduction/requirements.txt (transformers 4.46.3).
Measures perplexity and first-token attention mass, and saves the authors' style heatmaps.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

VARIANTS = ["baseline", "gate_headwise", "gate_elementwise"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--out", default="outputs/reproduction")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    root = Path(snapshot_download("QwQZh/gated_attention"))
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    texts = [r["text"] for r in data if len(r["text"]) > 600][:args.n]

    results = {}
    for name in VARIANTS:
        path = str(root / f"1B_{name}")
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, attn_implementation="eager",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        nll, count, sink = 0.0, 0, []
        for i, text in enumerate(texts):
            ids = tok(text, return_tensors="pt", truncation=True,
                      max_length=args.max_len).input_ids.to(device)
            with torch.no_grad():
                res = model(ids, labels=ids, output_attentions=True, use_cache=False)
            nll += res.loss.item() * (ids.shape[1] - 1)
            count += ids.shape[1] - 1
            sink.append(torch.stack([a[0, :, 1:, 0].mean() for a in res.attentions]).float().cpu())
            if i == 0:
                short = [a[0, :, :40, :40].mean(0).float().cpu() for a in res.attentions]
                fig, axes = plt.subplots(2, 2, figsize=(9, 8))
                for ax, layer in zip(axes.flat, [0, 6, 20, len(short) - 1]):
                    fig.colorbar(ax.imshow(short[min(layer, len(short) - 1)]), ax=ax)
                    ax.set_title(f"layer {min(layer, len(short) - 1) + 1}")
                plt.tight_layout()
                plt.savefig(out / f"{name}_attention.png", dpi=150)
                plt.close()
        results[name] = {"perplexity": float(torch.tensor(nll / count).exp()),
                         "first_token_mass_per_layer": torch.stack(sink).mean(0).tolist()}
        print(name, results[name]["perplexity"])
        del model
        torch.cuda.empty_cache()
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
