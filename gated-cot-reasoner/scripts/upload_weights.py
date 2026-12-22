"""Upload the trained adapters and gates to a Hugging Face model repo (small files only, no base model).

One-time setup:   pip install huggingface_hub   then   huggingface-cli login   (use a WRITE token)
Run:              python scripts/upload_weights.py --repo YOUR_HF_USERNAME/gated-cot-reasoner
Options:          --all   also upload seeds 43 and 44        --dry_run   only list what would be uploaded
"""
import argparse
from pathlib import Path

PATTERNS = ["adapter/adapter_config.json", "adapter/adapter_model.safetensors", "run_config.json",
            "gates.pt", "loss_curve.png", "log_history.json"]

CARD = """---
license: mit
base_model:
- Qwen/Qwen2.5-1.5B-Instruct
- deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
tags: [lora, qlora, gated-attention, reasoning, peft]
---
# Gated-CoT Reasoner: adapters and gates

LoRA adapters (and gate weights) from a course project on Gated Attention (Qiu et al., 2025).
These are NOT full models: load them on top of the base model with the code in the GitHub repository.

| Folder | Base model | Contents |
|---|---|---|
| `phase2_sft` | Qwen2.5-1.5B-Instruct | QLoRA adapter (r=16) that teaches the `<think>/<answer>` format |
| `phase3/none_seed*` | DeepSeek-R1-Distill-Qwen-1.5B | LoRA control (no gate) |
| `phase3/headwise_seed*` | same | LoRA + headwise gates (`gates.pt`) |
| `phase3/elementwise_seed*` | same | LoRA + elementwise gates (`gates.pt`) |
| `phase3/headwise_b0_seed42` | same | headwise gates initialised half-open (bias 0) |

Use:
```
python scripts/download_weights.py --repo REPO_ID
python evaluate.py --name test --run outputs/phase3/headwise_seed42 --dataset math500 --n 20
```
Findings: gates did not improve MATH-500 accuracy over a LoRA control (3 seeds); see the paper in the repository.
"""


def runs(outputs, everything):
    found = [outputs / "phase2_sft"]
    for kind in ("none", "headwise", "elementwise"):
        for seed in ((42, 43, 44) if everything else (42,)):
            found.append(outputs / "phase3" / f"{kind}_seed{seed}")
    found.append(outputs / "phase3" / "headwise_b0_seed42")
    return [r for r in found if r.exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    outputs = Path(args.outputs)

    files = []
    for run in runs(outputs, args.all):
        for pat in PATTERNS:
            f = run / pat
            if f.exists():
                files.append(f)
    total = sum(f.stat().st_size for f in files) / 1e6
    for f in files:
        print(f"{f.stat().st_size / 1e6:8.1f} MB  {f}")
    print(f"{len(files)} files, {total:.0f} MB total")
    if args.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=args.repo)
    for f in files:
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.relative_to(outputs).as_posix(),
                        repo_id=args.repo)
        print("uploaded", f)
    print(f"done: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
