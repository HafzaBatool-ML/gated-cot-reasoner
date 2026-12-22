"""Build data/math_source.jsonl (question + answer) from the MATH TRAIN split.

Why TRAIN: MATH-500 (your evaluation set) is drawn from the MATH TEST split,
so training on the train split keeps the evaluation clean.

Run from the repo root:
    python make_math_source.py --levels 3 4 5 --n 1500
Then:
    python -m phase2_peft_adaptation.prepare_data --mode distill --n 500 \
        --source data/math_source.jsonl --max_new_tokens 3000 --out data/phase3
"""
import argparse
import json
import os
import random

from datasets import load_dataset


def last_boxed(text):
    """Return the content of the LAST \\boxed{...} in text (handles nested braces)."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def load_train():
    name = "DigitalLearningGmbH/MATH-lighteval"
    try:
        return list(load_dataset(name, "default", split="train"))
    except Exception as e:  # config name may differ: fall back to the per-subject configs
        print("default config failed:", repr(e)[:120], "-> trying subject configs")
        subjects = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                    "number_theory", "prealgebra", "precalculus"]
        rows = []
        for s in subjects:
            rows += list(load_dataset(name, s, split="train"))
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/math_source.jsonl")
    args = ap.parse_args()

    keep = []
    for r in load_train():
        try:
            level = int(str(r["level"]).split()[-1])
        except ValueError:
            continue  # e.g. "Level ?"
        ans = last_boxed(r["solution"])
        if level in args.levels and ans:
            keep.append({"question": r["problem"], "answer": ans, "level": level, "type": r.get("type")})
    random.Random(args.seed).shuffle(keep)
    keep = keep[:args.n]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"saved {len(keep)} problems (levels {args.levels}) to {args.out}")
    print("example:", keep[0])


if __name__ == "__main__":
    main()