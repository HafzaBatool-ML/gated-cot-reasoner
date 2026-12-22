"""Re-score saved generations with the current verifier (no GPU, no regeneration).

python rescore.py
Run it after changing common/verifier.py. The old verdict is kept as correct_v1 and
outputs/eval/rescore_report.txt lists every answer whose verdict changed, so you can check them by eye.
Rules (same for every model): answers cut off at the token limit only count if they contain
an <answer> tag or \\boxed{...}; the 'last number' fallback is not used for them.
"""
import glob
import json
from pathlib import Path

from common.config import read_jsonl, write_json, write_jsonl
from common.verifier import extract_answer, is_correct
from evaluate import cons_at_k, mean, pass_at_k


def main():
    report = []
    for path in sorted(glob.glob("outputs/eval/*.records.jsonl")):
        base = path[:-len(".records.jsonl")]
        records = read_jsonl(path)
        changed = 0
        for r in records:
            for s in r["samples"]:
                s.setdefault("correct_v1", s["correct"])
                s["pred"] = extract_answer(s["text"], number_fallback=not s["truncated"])
                s["correct"] = is_correct(s["pred"], r["gold"])
                s["strict_correct"] = is_correct(extract_answer(s["text"], strict=True), r["gold"])
                if s["correct"] != s["correct_v1"]:
                    changed += 1
                    report.append(f"{Path(base).name}: gold={r['gold']!r} pred={s['pred']!r} "
                                  f"{s['correct_v1']} -> {s['correct']}")
        write_jsonl(path, records)

        summary = json.loads(Path(base + ".summary.json").read_text())
        flat = [s for r in records for s in r["samples"]]
        k = summary["k"]
        summary["accuracy"] = mean([float(s["correct"]) for s in flat])
        summary["strict_accuracy"] = mean([float(s["strict_correct"]) for s in flat])
        summary["accuracy_per_1k_tokens"] = summary["accuracy"] / max(summary["avg_tokens"], 1) * 1000
        for j in (1, 4, 16, 64):
            if k > 1 and j <= k:
                summary[f"pass@{j}"] = mean([pass_at_k(sum(s["correct"] for s in r["samples"]), k, j)
                                             for r in records])
                summary[f"cons@{j}"] = mean([cons_at_k([s["pred"] for s in r["samples"]], r["gold"], j)
                                             for r in records])
        write_json(base + ".summary.json", summary)
        old = mean([float(s["correct_v1"]) for s in flat])
        print(f"{Path(base).name:34s} accuracy {old:.3f} -> {summary['accuracy']:.3f}   ({changed} changed)")
    Path("outputs/eval/rescore_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\nchanged verdicts listed in outputs/eval/rescore_report.txt")


if __name__ == "__main__":
    main()