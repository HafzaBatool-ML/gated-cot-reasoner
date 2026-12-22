"""Phase 2.3 error analysis: base vs SFT on GSM8K, from saved records (no GPU).

python gsm8k_errors.py
Prints how many problems the adapter fixed or broke, an automatic first-pass label for each wrong
SFT answer, and writes outputs/gsm8k_errors.md with 15 random wrong answers to label BY HAND.
"""
import random
import re
from collections import Counter
from pathlib import Path

from common.config import read_jsonl


def numbers_in(text):
    return {float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)}


def label(question, sample, gold):
    if not sample["format_ok"]:
        return "format broken"
    try:
        pred = float(str(sample["pred"]).replace(",", ""))
        gold = float(str(gold).replace(",", ""))
    except (TypeError, ValueError):
        return "no usable number"
    if pred in numbers_in(question):
        return "answered with a number copied from the question"
    if gold and abs(pred - gold) / abs(gold) < 0.1:
        return "close (within 10%): small arithmetic or rounding slip"
    if gold and pred and abs(pred / gold - round(pred / gold)) < 1e-6 and round(pred / gold) > 1:
        return "a whole multiple of the answer: step repeated or unit mix-up"
    return "other (read it)"


def main():
    base = {r["question"]: r for r in read_jsonl("outputs/eval/base_gsm8k.records.jsonl")}
    sft = {r["question"]: r for r in read_jsonl("outputs/eval/sft_gsm8k.records.jsonl")}
    qs = [q for q in sft if q in base]
    fixed = [q for q in qs if sft[q]["samples"][0]["correct"] and not base[q]["samples"][0]["correct"]]
    broke = [q for q in qs if base[q]["samples"][0]["correct"] and not sft[q]["samples"][0]["correct"]]
    both_wrong = [q for q in qs if not sft[q]["samples"][0]["correct"] and not base[q]["samples"][0]["correct"]]
    print(f"{len(qs)} problems: adapter fixed {len(fixed)}, broke {len(broke)}, wrong in both {len(both_wrong)}")

    wrong = [q for q in qs if not sft[q]["samples"][0]["correct"]]
    counts = Counter(label(q, sft[q]["samples"][0], sft[q]["gold"]) for q in wrong)
    print(f"\nSFT wrong answers: {len(wrong)}")
    for k, v in counts.most_common():
        print(f"  {v:3d}  {k}")

    random.Random(0).shuffle(wrong)
    lines = ["# SFT wrong answers to label by hand\n",
             "For each: where does the reasoning go wrong? (misread question / wrong operation / "
             "arithmetic slip / skipped step / other)\n"]
    for q in wrong[:15]:
        s = sft[q]["samples"][0]
        lines += [f"## {q[:90]}...", f"**Question:** {q}", f"**Gold:** {sft[q]['gold']}  **SFT answer:** {s['pred']}  "
                  f"**Auto label:** {label(q, s, sft[q]['gold'])}", f"**Reasoning:**\n{s['text']}\n",
                  "**My label:** \n"]
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/gsm8k_errors.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n15 examples to label by hand: outputs/gsm8k_errors.md")


if __name__ == "__main__":
    main()