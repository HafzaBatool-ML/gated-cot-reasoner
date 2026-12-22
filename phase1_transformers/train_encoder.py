"""Phase 1.1 — Encoder-only (BERT-style) classifier: question -> math / code / logic.
Run:  python train_encoder.py
"""
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (LABELS, CharTokenizer, ClassificationDataset, collate_cls,
                  gen_classification)
from models import EncoderClassifier
from utils import (count_params, get_device, make_out_dir, plot_losses,
                   save_json, set_seed)


def run_epoch(model, loader, device, opt=None):
    training = opt is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for ids, y in loader:
            ids, y = ids.to(device), y.to(device)
            logits = model(ids)                       # (B, 3)
            loss = F.cross_entropy(logits, y)
            if training:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_samples", type=int, default=6000)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    out = make_out_dir("encoder")
    tok = CharTokenizer()

    data, heldout = gen_classification(args.n_samples, seed=args.seed)
    split = int(0.8 * len(data))
    held_dl = DataLoader(ClassificationDataset(heldout, tok, args.max_len),
                         batch_size=args.batch_size, collate_fn=collate_cls)
    train_dl = DataLoader(ClassificationDataset(data[:split], tok, args.max_len),
                          batch_size=args.batch_size, shuffle=True, collate_fn=collate_cls)
    val_dl = DataLoader(ClassificationDataset(data[split:], tok, args.max_len),
                        batch_size=args.batch_size, collate_fn=collate_cls)

    model = EncoderClassifier(tok.vocab_size, len(LABELS), d_model=args.d_model,
                              n_heads=args.n_heads, n_layers=args.n_layers,
                              d_ff=4 * args.d_model, max_len=args.max_len).to(device)
    print(f"device={device}  trainable params={count_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, device, opt)
        va_loss, va_acc = run_epoch(model, val_dl, device)
        hist["train_loss"].append(tr_loss); hist["val_loss"].append(va_loss); hist["val_acc"].append(va_acc)
        print(f"epoch {ep:2d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}")

    plot_losses(hist["train_loss"], hist["val_loss"], f"{out}/loss_curve.png",
                "Encoder-only classifier")
    _, held_acc = run_epoch(model, held_dl, device)
    hist["heldout_template_acc"] = held_acc
    print(f"val acc (seen templates) = {hist['val_acc'][-1]:.3f} | "
          f"held-out templates acc = {held_acc:.3f}  <- the honest generalisation number")

    # ---- 3 qualitative sanity checks: NEW hand-written questions (not templates)
    checks = [
        ("What is 7 times 8 minus 5?", "math"),
        ("What does print('ab' * 2) show?", "code"),
        ("If every robot is a machine, is some machine a robot?", "logic"),
    ]
    model.eval()
    lines = []
    for text, expected in checks:
        ids = torch.tensor([tok.encode(text, cls=True)], device=device)
        probs = torch.softmax(model(ids), -1)[0].tolist()
        pred = LABELS[max(range(3), key=lambda i: probs[i])]
        probs_str = ", ".join(f"{l}={pr:.2f}" for l, pr in zip(LABELS, probs))
        line = f"[{'OK ' if pred == expected else 'ERR'}] '{text}' -> {pred} ({probs_str}) expected={expected}"
        print(line); lines.append(line)
    with open(f"{out}/sanity_checks.txt", "w") as f:
        f.write("\n".join(lines))

    save_json({"args": vars(args), "params": count_params(model), **hist}, f"{out}/metrics.json")
    torch.save(model.state_dict(), f"{out}/model.pt")
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
