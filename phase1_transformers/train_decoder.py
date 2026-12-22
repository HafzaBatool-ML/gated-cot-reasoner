"""Phase 1.2 — Decoder-only (GPT-style) causal LM on step-by-step addition traces.
Run:  python train_decoder.py
"""
import argparse
import re

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (EOS, IGNORE, CharTokenizer, TraceDataset, collate_lm,
                  gen_traces)
from models import DecoderLM
from utils import (count_params, get_device, make_out_dir, plot_attention,
                   plot_losses, save_json, set_seed)

FORMAT = re.compile(r"^(.*)</think><answer>(\d+)</answer>$")


def run_epoch(model, loader, device, opt=None):
    training = opt is not None
    model.train(training)
    total, n_tok = 0.0, 0
    with torch.set_grad_enabled(training):
        for inp, lab in loader:
            inp, lab = inp.to(device), lab.to(device)
            logits = model(inp)                               # (B, L, V)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   lab.reshape(-1), ignore_index=IGNORE)
            if training:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            k = (lab != IGNORE).sum().item()
            total += loss.item() * k
            n_tok += k
    return total / n_tok


def solve(model, tok, a, b, device):
    prompt = f"Q:{a:03d}+{b:03d} <think>"
    ids = torch.tensor([tok.encode(prompt, bos=True)], device=device)
    out = model.generate(ids, max_new_tokens=110, eos_id=EOS)
    return tok.decode(out[0, ids.size(1):].tolist())          # completion only


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--n_val", type=int, default=1000)
    p.add_argument("--n_eval", type=int, default=200)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    out = make_out_dir("decoder")
    tok = CharTokenizer()

    train = gen_traces(args.n_train, seed=args.seed)
    seen = {(a, b) for a, b, _, _ in train}
    rest = gen_traces(args.n_val + args.n_eval, seed=args.seed + 1, exclude=seen)  # unseen pairs
    val, test = rest[:args.n_val], rest[args.n_val:]

    train_dl = DataLoader(TraceDataset(train, tok, args.max_len), batch_size=args.batch_size,
                          shuffle=True, collate_fn=collate_lm)
    val_dl = DataLoader(TraceDataset(val, tok, args.max_len), batch_size=args.batch_size,
                        collate_fn=collate_lm)

    model = DecoderLM(tok.vocab_size, d_model=args.d_model, n_heads=args.n_heads,
                      n_layers=args.n_layers, d_ff=4 * args.d_model,
                      max_len=args.max_len).to(device)
    print(f"device={device}  trainable params={count_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = {"train_loss": [], "val_loss": []}
    for ep in range(1, args.epochs + 1):
        tr = run_epoch(model, train_dl, device, opt)
        va = run_epoch(model, val_dl, device)
        sched.step()
        hist["train_loss"].append(tr); hist["val_loss"].append(va)
        print(f"epoch {ep:2d} | train loss {tr:.4f} | val loss {va:.4f}")

    plot_losses(hist["train_loss"], hist["val_loss"], f"{out}/loss_curve.png",
                "Decoder-only LM (reasoning traces)")

    # ---- evaluation on unseen problems: accuracy, format compliance, length
    correct = formatted = 0
    lengths = []
    for a, b, _, _ in test:
        comp = solve(model, tok, a, b, device)
        m = FORMAT.match(comp)
        formatted += bool(m)
        correct += bool(m) and int(m.group(2)) == a + b
        lengths.append(len(comp))
    metrics = {"answer_accuracy": correct / len(test), "format_compliance": formatted / len(test),
               "avg_completion_chars": sum(lengths) / len(lengths)}
    print(metrics)

    # ---- 3 qualitative sanity checks
    lines = []
    for a, b in [(47, 38), (999, 1), (305, 698)]:
        comp = solve(model, tok, a, b, device)
        lines.append(f"Q:{a:03d}+{b:03d} <think>{comp}\n   true answer = {a + b}")
        print(lines[-1])
    with open(f"{out}/sanity_checks.txt", "w") as f:
        f.write("\n".join(lines) + "\n\n" + str(metrics))

    # ---- causal-mask proof: attention map must be zero above the diagonal
    text = "Q:047+038 <think>7+8+0=15 w5 c1"
    ids = torch.tensor([tok.encode(text, bos=True)], device=device)
    model.eval(); model(ids)
    attn = model.layers[0].self_attn.last_attn[0, 0].cpu()   # layer 0, head 0: (L, L)
    upper = torch.triu(attn, diagonal=1).abs().max().item()
    print(f"max attention weight on future tokens = {upper:.2e} (should be ~0)")
    plot_attention(attn.numpy(), ["<bos>"] + list(text), f"{out}/attention_layer0_head0.png",
                   "Decoder self-attention (layer 0, head 0)")

    save_json({"args": vars(args), "params": count_params(model), **hist, **metrics,
               "future_attention_max": upper}, f"{out}/metrics.json")
    torch.save(model.state_dict(), f"{out}/model.pt")
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
