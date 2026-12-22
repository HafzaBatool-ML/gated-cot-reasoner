"""Phase 1.3 — Encoder-Decoder (T5-style): verbose CoT -> "<answer>N</answer>".
Run:  python train_seq2seq.py
"""
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (BOS, EOS, IGNORE, CharTokenizer, CoTDataset, collate_s2s,
                  gen_cot)
from models import Seq2SeqTransformer
from utils import (count_params, get_device, make_out_dir, plot_attention,
                   plot_losses, save_json, set_seed)


def run_epoch(model, loader, device, opt=None):
    training = opt is not None
    model.train(training)
    total, n_tok = 0.0, 0
    with torch.set_grad_enabled(training):
        for src, tin, tout in loader:
            src, tin, tout = src.to(device), tin.to(device), tout.to(device)
            logits = model(src, tin)                          # (B, Lt, V)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   tout.reshape(-1), ignore_index=IGNORE)
            if training:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            k = (tout != IGNORE).sum().item()
            total += loss.item() * k
            n_tok += k
    return total / n_tok


def compress(model, tok, text, device):
    src = torch.tensor([tok.encode(text)], device=device)
    out = model.generate(src, bos_id=BOS, eos_id=EOS)
    return tok.decode(out[0, 1:].tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_train", type=int, default=15000)
    p.add_argument("--n_val", type=int, default=1000)
    p.add_argument("--n_eval", type=int, default=300)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    out = make_out_dir("seq2seq")
    tok = CharTokenizer()

    train = gen_cot(args.n_train, seed=args.seed, max_len=args.max_len)
    val = gen_cot(args.n_val, seed=args.seed + 1, max_len=args.max_len)
    test = gen_cot(args.n_eval, seed=args.seed + 2, max_len=args.max_len)

    train_dl = DataLoader(CoTDataset(train, tok), batch_size=args.batch_size,
                          shuffle=True, collate_fn=collate_s2s)
    val_dl = DataLoader(CoTDataset(val, tok), batch_size=args.batch_size, collate_fn=collate_s2s)

    model = Seq2SeqTransformer(tok.vocab_size, d_model=args.d_model, n_heads=args.n_heads,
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
                "Encoder-Decoder (CoT compression)")

    # ---- exact-match accuracy, broken down by difficulty (error analysis)
    groups = {"all": [], "self_correction": [], "no_explicit_final": []}
    for ex in test:
        ok = compress(model, tok, ex["src"], device) == ex["tgt"]
        groups["all"].append(ok)
        if ex["corrected"]:
            groups["self_correction"].append(ok)
        if not ex["explicit"]:
            groups["no_explicit_final"].append(ok)
    metrics = {f"exact_match_{k}": sum(v) / max(1, len(v)) for k, v in groups.items()}
    metrics["compression_ratio_chars"] = (sum(len(e["src"]) for e in test)
                                          / sum(len(e["tgt"]) for e in test))
    print(metrics)

    # ---- 3 qualitative sanity checks (hand-written)
    checks = [
        "Hina has 12 pens. Then Hina gets 5 more: 12 + 5 = 17. So the final answer is 17.",
        "Ali has 20 coins. Then Ali gives 7 away: 20 - 7 = 14. Wait, no: 20 - 7 = 13. Let me stop here.",
        "Zoya has 6 books. Then it is multiplied by 3: 6 * 3 = 18. Then Zoya gets 4 more: 18 + 4 = 22. Let me stop here.",
    ]
    lines = []
    for text in checks:
        lines.append(f"IN : {text}\nOUT: {compress(model, tok, text, device)}")
        print(lines[-1])
    with open(f"{out}/sanity_checks.txt", "w") as f:
        f.write("\n\n".join(lines) + "\n\n" + str(metrics))

    # ---- cross-attention map: which source characters the answer looks at
    src = torch.tensor([tok.encode(checks[0])], device=device)
    ys = model.generate(src, bos_id=BOS, eos_id=EOS)
    model(src, ys)
    cross = model.dec_layers[-1].cross_attn.last_attn[0].mean(0).cpu()  # avg heads: (Lt, Ls)
    ylabels = [tok.itos[i] for i in ys[0].tolist()]          # includes <bos>/<eos>
    plot_attention(cross.numpy(), list(checks[0]), f"{out}/cross_attention.png",
                   "Cross-attention (last decoder layer, mean over heads)", ylabels=ylabels)

    save_json({"args": vars(args), "params": count_params(model), **hist, **metrics},
              f"{out}/metrics.json")
    torch.save(model.state_dict(), f"{out}/model.pt")
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
