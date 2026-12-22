"""Build the ablation table (Markdown) and pass@k plot from outputs/eval/*.summary.json."""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["name", "dataset", "problems", "k", "accuracy", "strict_accuracy", "format_rate",
        "avg_tokens", "truncated_rate", "repetition_rate"]


def main():
    rows = [json.load(open(p)) for p in sorted(glob.glob("outputs/eval/*.summary.json"))]
    if not rows:
        raise SystemExit("Run evaluate.py first.")
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    print("| " + " | ".join(COLS) + " |")
    print("|" + "---|" * len(COLS))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(c, "")) for c in COLS) + " |")
    curves = [r for r in rows if "pass@4" in r]
    if curves:
        for r in curves:
            ks = [k for k in (1, 4, 16, 64) if f"pass@{k}" in r]
            plt.plot(ks, [r[f"pass@{k}"] for k in ks], marker="o",
                     label=f"{r['name']} ({r['dataset']})")
        plt.xscale("log", base=2)
        plt.xlabel("k")
        plt.ylabel("pass@k")
        plt.legend()
        plt.savefig("outputs/eval/pass_at_k.png", dpi=150)


if __name__ == "__main__":
    main()
