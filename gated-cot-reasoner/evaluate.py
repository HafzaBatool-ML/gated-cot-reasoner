"""One evaluator for every model: accuracy, format, tokens, repetition, pass@k, cons@k.

python evaluate.py --name base
python evaluate.py --name sft --run outputs/phase2_sft
python evaluate.py --name gated --run outputs/phase3/headwise_seed42 --dataset math500 --max_new_tokens 4096
"""
import argparse
import random
from collections import Counter
from math import comb

import torch
from transformers import set_seed

from common.config import read_jsonl, write_json, write_jsonl
from common.formatting import build_prompt, full_output
from common.modeling import load_for_eval
from common.verifier import extract_answer, format_ok, is_correct, normalize, repetition_rate


def load_eval_set(name, n, levels=None):
    """Returns [{question, gold}] from held-out TEST data."""
    if name.endswith(".jsonl"):
        rows = [{"question": r["question"], "gold": r.get("gold", r.get("answer"))}
                for r in read_jsonl(name)]
    else:
        from datasets import load_dataset
        if name == "gsm8k":
            rows = [{"question": r["question"], "gold": r["answer"].split("####")[1].strip()}
                    for r in load_dataset("openai/gsm8k", "main", split="test")]
        elif name == "math500":
            rows = [{"question": r["problem"], "gold": r["answer"]}
                    for r in load_dataset("HuggingFaceH4/MATH-500", split="test")
                    if not levels or r["level"] in levels]
        else:
            raise ValueError(name)
    random.Random(0).shuffle(rows)  # fixed subset, identical for every model
    return rows[:n]


def pass_at_k(n_correct, n, k):
    """Unbiased estimate of P(at least one of k samples is correct) from n samples."""
    return 1 - comb(n - n_correct, k) / comb(n, k)


def cons_at_k(preds, gold, k, trials=200):
    rng, hits = random.Random(0), 0
    for _ in range(trials):
        votes = Counter(normalize(p) for p in rng.sample(preds, k) if p is not None)
        hits += bool(votes) and is_correct(votes.most_common(1)[0][0], gold)
    return hits / trials


def mean(xs):
    return sum(xs) / len(xs)


def _stop_ids(model, tok):
    ids = {tok.eos_token_id, tok.pad_token_id}
    extra = getattr(model.generation_config, "eos_token_id", None)
    ids.update(extra if isinstance(extra, list) else [extra])
    return {i for i in ids if i is not None}


def _cut(ids, stop):
    """(tokens before the first stop token, True if no stop token appeared = truncated)."""
    end = next((i for i, t in enumerate(ids) if t in stop), None)
    return (ids if end is None else ids[:end]), end is None


@torch.no_grad()
def generate_batch(model, tok, prompts, max_new_tokens):
    """Greedy decoding for several prompts at once (left padded)."""
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    stop = _stop_ids(model, tok)
    return [[_cut(ids, stop)] for ids in out[:, enc.input_ids.shape[1]:].tolist()]


@torch.no_grad()
def generate(model, tok, prompt, k, max_new_tokens, temperature, chunk):
    """k sampled completions for one prompt."""
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    stop = _stop_ids(model, tok)
    seqs = []
    while len(seqs) < k:
        n = min(chunk, k - len(seqs))
        out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                             do_sample=True, temperature=temperature, top_p=0.95,
                             num_return_sequences=n)
        seqs += [_cut(ids, stop) for ids in out[:, enc.input_ids.shape[1]:].tolist()]
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--run", help="Phase 2 / Phase 3 output folder; omit for base model")
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--k", type=int, default=1, help="1 = greedy; >1 = sampling")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--chunk", type=int, default=16, help="samples per call when k > 1")
    ap.add_argument("--batch_size", type=int, default=25, help="prompts per call when k = 1")
    ap.add_argument("--levels", type=int, nargs="*", help="MATH-500 levels, e.g. 4 5")
    ap.add_argument("--four_bit", action="store_true")
    ap.add_argument("--out", default="outputs/eval")
    args = ap.parse_args()
    set_seed(42)

    model, tok = load_for_eval(args.model, args.run, four_bit=args.four_bit)
    rows = load_eval_set(args.dataset, args.n, args.levels)
    prompts = [build_prompt(tok, r["question"]) for r in rows]
    generated = [None] * len(rows)
    if args.k == 1:
        order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))  # similar lengths per batch
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            for i, gens in zip(idx, generate_batch(model, tok, [prompts[i] for i in idx],
                                                   args.max_new_tokens)):
                generated[i] = gens
            print(f"generated {min(start + args.batch_size, len(order))}/{len(order)}")
    else:
        for i, prompt in enumerate(prompts):
            generated[i] = generate(model, tok, prompt, args.k, args.max_new_tokens,
                                    args.temperature, args.chunk)
            print(f"generated {i + 1}/{len(prompts)}")

    records = []
    for row, prompt, gens in zip(rows, prompts, generated):
        samples = []
        for ids, truncated in gens:
            text = full_output(prompt, tok.decode(ids, skip_special_tokens=True))
            pred = extract_answer(text, number_fallback=not truncated)
            samples.append({
                "text": text, "pred": pred, "tokens": len(ids), "truncated": truncated,
                "correct": is_correct(pred, row["gold"]),
                "strict_correct": is_correct(extract_answer(text, strict=True), row["gold"]),
                "format_ok": format_ok(text), "repetition": repetition_rate(ids)})
        records.append({**row, "samples": samples})

    flat = [s for r in records for s in r["samples"]]
    summary = {"name": args.name, "dataset": args.dataset, "problems": len(records), "k": args.k}
    for key, field in [("accuracy", "correct"), ("strict_accuracy", "strict_correct"),
                       ("format_rate", "format_ok"), ("avg_tokens", "tokens"),
                       ("truncated_rate", "truncated"), ("repetition_rate", "repetition")]:
        summary[key] = mean([float(s[field]) for s in flat])
    summary["accuracy_per_1k_tokens"] = summary["accuracy"] / max(summary["avg_tokens"], 1) * 1000
    for k in (1, 4, 16, 64):
        if 1 < args.k and k <= args.k:
            summary[f"pass@{k}"] = mean(
                [pass_at_k(sum(s["correct"] for s in r["samples"]), args.k, k) for r in records])
            summary[f"cons@{k}"] = mean(
                [cons_at_k([s["pred"] for s in r["samples"]], r["gold"], k) for r in records])

    write_jsonl(f"{args.out}/{args.name}_{args.dataset.split('/')[-1]}.records.jsonl", records)
    write_json(f"{args.out}/{args.name}_{args.dataset.split('/')[-1]}.summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
