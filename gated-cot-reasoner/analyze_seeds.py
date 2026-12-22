"""Aggregate several training seeds and compare each arm with the control, problem by problem.

python analyze_seeds.py --dataset math500 \
  --arm control=r1_control,r1_control_s43,r1_control_s44 \
  --arm headwise=r1_headwise,r1_headwise_s43,r1_headwise_s44 \
  --arm elementwise=r1_elementwise,r1_elementwise_s43,r1_elementwise_s44
The first --arm is the control. Problems are resampled (not seeds), because the same problems are reused.
"""
import argparse
import random
import statistics as st

from common.config import read_jsonl


def load(name, dataset):
    return {r["question"]: r["samples"][0]
            for r in read_jsonl(f"outputs/eval/{name}_{dataset}.records.jsonl")}


def per_problem(runs, field):
    """Mean over seeds of a 0/1 field, for each problem."""
    qs = list(runs[0])
    return {q: sum(float(r[q][field]) for r in runs) / len(runs) for q in qs}


def bootstrap(diffs, trials=5000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    m = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(trials))
    return m[int(.025 * trials)], m[int(.975 * trials)]


def sign_flip_p(diffs, trials=20000, seed=0):
    """Two-sided: how often does a random sign flip give a mean as extreme as observed?"""
    rng = random.Random(seed)
    obs = abs(sum(diffs))
    hits = sum(abs(sum(d if rng.random() < .5 else -d for d in diffs)) >= obs - 1e-12 for _ in range(trials))
    return (hits + 1) / (trials + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="label=run1,run2,run3")
    ap.add_argument("--dataset", default="math500")
    args = ap.parse_args()

    arms = {}
    for spec in args.arm:
        label, names = spec.split("=")
        arms[label] = [load(n, args.dataset) for n in names.split(",")]
    control = next(iter(arms))

    print("| arm | accuracy per seed | mean | sd | strict acc | format | avg tokens | truncated | repetition |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, runs in arms.items():
        accs = [sum(s["correct"] for s in r.values()) / len(r) for r in runs]
        mean_of = lambda f: st.mean(sum(float(s[f]) for s in r.values()) / len(r) for r in runs)
        print(f"| {label} | {' / '.join(f'{a:.2f}' for a in accs)} | {st.mean(accs):.3f} | "
              f"{st.stdev(accs) if len(accs) > 1 else 0:.3f} | {mean_of('strict_correct'):.3f} | "
              f"{mean_of('format_ok'):.3f} | {mean_of('tokens'):.0f} | {mean_of('truncated'):.2f} | "
              f"{mean_of('repetition'):.3f} |")

    base = per_problem(arms[control], "correct")
    print(f"\npaired against {control} (problems resampled, seeds averaged):")
    print("| arm | mean diff | 95% CI | p (sign-flip) | seeds where arm > control |")
    print("|---|---|---|---|---|")
    for label, runs in arms.items():
        if label == control:
            continue
        mine = per_problem(runs, "correct")
        diffs = [mine[q] - base[q] for q in base]
        lo, hi = bootstrap(diffs)
        wins = sum(sum(s["correct"] for s in r.values()) > sum(s["correct"] for s in c.values())
                   for r, c in zip(runs, arms[control]))
        print(f"| {label} | {sum(diffs) / len(diffs):+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
              f"{sign_flip_p(diffs):.3f} | {wins}/{len(runs)} |")


if __name__ == "__main__":
    main()