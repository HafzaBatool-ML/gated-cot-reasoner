"""Curate a verified <think>/<answer> dataset from GSM8K.

--mode gsm8k   : human solutions (fast, short traces)
--mode distill : a reasoning teacher writes traces; only verified-correct ones are kept
"""
import argparse
import random
import re

from common.config import read_jsonl, write_json, write_jsonl
from common.formatting import build_prompt, full_output
from common.verifier import extract_answer, is_correct, repetition_rate


def load_source(path=None, split="train"):
    if path:
        return read_jsonl(path)
    from datasets import load_dataset
    return list(load_dataset("openai/gsm8k", "main", split=split))


def from_human(row):
    solution, gold = row["answer"].split("####")
    think = re.sub(r"<<[^<>]*>>", "", solution).strip()  # remove calculator annotations
    return {"question": row["question"], "think": think,
            "answer": gold.strip().replace(",", "")}


def split_teacher_output(text, gold):
    """Return (think, answer) if the trace is complete and correct, else None."""
    if "</think>" not in text:
        return None
    think, final = text.split("</think>", 1)
    think = think.replace("<think>", "").strip()
    pred = extract_answer(final)
    if not think or not is_correct(pred, gold):
        return None
    return think, gold


def distill(rows, args):
    import torch
    from common.modeling import load_base, load_tokenizer
    tok = load_tokenizer(args.teacher)
    tok.padding_side = "left"
    model = load_base(args.teacher).eval()
    kept = []
    for i in range(0, len(rows), args.batch_size):
        batch = [from_human(r) for r in rows[i:i + args.batch_size]]
        prompts = [build_prompt(tok, b["question"]) for b in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id)
        for row, prompt, ids in zip(batch, prompts, out[:, enc.input_ids.shape[1]:]):
            text = full_output(prompt, tok.decode(ids, skip_special_tokens=True))
            result = split_teacher_output(text, row["answer"])
            if result and repetition_rate(tok.encode(result[0])) < 0.3:
                kept.append({**row, "think": result[0]})
        print(f"tried {i + len(batch)}  kept {len(kept)}")
        if len(kept) >= args.n:
            break
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gsm8k", "distill"], default="gsm8k")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", default="data/phase2")
    ap.add_argument("--source", help="local jsonl with question/answer (optional)")
    ap.add_argument("--teacher", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--max_new_tokens", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = load_source(args.source)
    random.Random(args.seed).shuffle(rows)
    seen, unique = set(), []
    for r in rows:
        key = " ".join(r["question"].lower().split())
        if key not in seen:
            seen.add(key)
            unique.append(r)

    if args.mode == "gsm8k":
        samples = [from_human(r) for r in unique[:args.n]]
    else:
        samples = distill(unique, args)[:args.n]

    n_val = max(1, len(samples) // 10)
    write_jsonl(f"{args.out}/val.jsonl", samples[:n_val])
    write_jsonl(f"{args.out}/train.jsonl", samples[n_val:])
    write_json(f"{args.out}/stats.json", {
        "mode": args.mode, "seed": args.seed, "train": len(samples) - n_val, "val": n_val,
        "avg_think_words": sum(len(s["think"].split()) for s in samples) / max(1, len(samples))})
    print(f"saved {len(samples)} samples to {args.out}")


if __name__ == "__main__":
    main()
