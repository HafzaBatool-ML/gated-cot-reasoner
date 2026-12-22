"""Download the adapters and gates from the Hugging Face repo into outputs/ (no login needed if public).

python scripts/download_weights.py --repo YOUR_HF_USERNAME/gated-cot-reasoner
"""
import argparse

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--outputs", default="outputs")
args = ap.parse_args()
path = snapshot_download(repo_id=args.repo, local_dir=args.outputs)
print("weights are in", path)
