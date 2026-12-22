"""Small helpers shared by all three training scripts."""
import json
import os
import random

import matplotlib
matplotlib.use("Agg")  # save plots to files (works on Colab and servers)
import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int = 42):
    """Make runs reproducible: same seed -> same data, same init, same results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plot_losses(train_losses, val_losses, path, title):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_losses, marker="o", label="train")
    plt.plot(epochs, val_losses, marker="s", label="validation")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_attention(attn, tokens, path, title, ylabels=None):
    """attn: (Lq, Lk) attention matrix; tokens: Lk key labels; ylabels: Lq query labels
    (defaults to tokens, i.e. self-attention)."""
    ylabels = ylabels or tokens
    wide = len(tokens) > 2 * len(ylabels)
    plt.figure(figsize=(12, 3) if wide else (7, 6))
    plt.imshow(attn, cmap="viridis", aspect="auto")
    plt.xticks(range(len(tokens)), tokens, rotation=90, fontsize=5 if wide else 6)
    plt.yticks(range(len(ylabels)), ylabels, fontsize=6)
    plt.xlabel("key position (attended to)")
    plt.ylabel("query position")
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def make_out_dir(name):
    path = os.path.join("outputs", name)
    os.makedirs(path, exist_ok=True)
    return path
