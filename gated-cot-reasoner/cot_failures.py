"""Qualitative chain-of-thought error analysis from saved evaluation records (no GPU needed).

python cot_failures.py --dataset math500 --names r1_control r1_headwise r1_elementwise
Writes outputs/cot_failures.md with counts per failure type and example snippets.
"""
import argparse
from collections import Counter
from pathlib import Path

from common.config import read_jsonl

LOOP_THRESHOLD = 0.30     # n-gram repetition above this means the text is looping


def top_repeat(text, n=6):
    words = text.split()
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    if not grams:
        return "", 0
    gram, count = grams.most_common(1)[0]
    return " ".join(gram), count


def classify(s):
    if s["truncated"]:
        return "A. looping, cut at the token limit" if s["repetition"] >= LOOP_THRESHOLD \
            else "B. still reasoning, cut at the token limit"
    if s["correct"]:
        return "D. finished and correct"
    return "C. finished but wrong answer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="math500")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--examples", type=int, default=2)
    args = ap.parse_args()

    lines = ["# CoT failure analysis\n"]
    table = {}
    examples = {}
    for name in args.names:
        records = read_jsonl(f"outputs/eval/{name}_{args.dataset}.records.jsonl")
        counts = Counter()
        for r in records:
            s = r["samples"][0]
            kind = classify(s)
            counts[kind] += 1
            examples.setdefault((name, kind), []).append((r, s))
        table[name] = counts

    kinds = sorted({k for c in table.values() for k in c})
    lines.append("| type | " + " | ".join(args.names) + " |")
    lines.append("|---|" + "---|" * len(args.names))
    for k in kinds:
        lines.append(f"| {k} | " + " | ".join(str(table[n][k]) for n in args.names) + " |")

    name = args.names[0]
    lines.append(f"\n## Examples from {name}\n")
    for kind in kinds:
        if kind.startswith("D"):
            continue
        for r, s in examples.get((name, kind), [])[:args.examples]:
            rep, count = top_repeat(s["text"])
            lines += [f"### {kind}", f"**Problem:** {r['question'][:300]}", f"**Gold:** {r['gold']}  "
                      f"**Predicted:** {s['pred']}  **Tokens:** {s['tokens']}  "
                      f"**Repetition:** {s['repetition']:.2f}",
                      f"**Most repeated 6-word phrase:** '{rep}' x {count}",
                      f"**Start:** {s['text'][:300]!r}", f"**End:** {s['text'][-300:]!r}\n"]
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/cot_failures.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:3 + len(kinds)]))
    print("\nexamples written to outputs/cot_failures.md")


if __name__ == "__main__":
    main()