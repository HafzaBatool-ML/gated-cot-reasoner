"""Regenerates every figure of the paper from the numbers logged in the experiments.
Run:  python make_figures.py      (needs matplotlib)"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"base": "#7f7f7f", "control": "#1f77b4", "headwise": "#d62728", "elementwise": "#2ca02c", "b0": "#ff7f0e"}

# ---- Fig 2: Phase 1 loss curves (arrays from phase1_transformers/outputs/*/metrics.json) ----
enc_tr = [0.5495, 0.0159, 0.0055, 0.0033, 0.0022, 0.0016]
enc_va = [0.0395, 0.0057, 0.0030, 0.0020, 0.0014, 0.0010]
dec_tr = [1.1286, 0.3318, 0.1169, 0.0606, 0.0417, 0.0317, 0.0266, 0.0247]
dec_va = [0.4635, 0.1137, 0.0404, 0.0206, 0.0107, 0.0062, 0.0049, 0.0044]
s2s_tr = [0.5255, 0.1729, 0.0788, 0.0540, 0.0440, 0.0353, 0.0300, 0.0262, 0.0228, 0.0198, 0.0186, 0.0179]
s2s_va = [0.2086, 0.1019, 0.0485, 0.0345, 0.0323, 0.0257, 0.0194, 0.0171, 0.0142, 0.0136, 0.0121, 0.0116]
fig, ax = plt.subplots(1, 3, figsize=(7.1, 1.9))
for a, (t, v, name) in zip(ax, [(enc_tr, enc_va, "Encoder-only"), (dec_tr, dec_va, "Decoder-only"),
                                (s2s_tr, s2s_va, "Encoder--decoder")]):
    x = range(1, len(t) + 1)
    a.plot(x, t, "o-", ms=3, label="train"); a.plot(x, v, "s--", ms=3, label="validation")
    a.set_yscale("log"); a.set_title(name); a.set_xlabel("epoch")
ax[0].set_ylabel("loss (log scale)"); ax[0].legend()
plt.tight_layout(); plt.savefig("fig_phase1_loss.pdf"); plt.close()

# ---- Fig 4: attention sink ----
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.0), gridspec_kw={"width_ratios": [1, 1.25]})
names = ["Baseline", "Gate\n(headwise)", "Gate\n(elementwise)"]
vals = [0.457, 0.075, 0.033]
ax[0].bar(names, vals, color=[C["base"], C["headwise"], C["elementwise"]])
for i, v in enumerate(vals): ax[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
ax[0].set_ylim(0, 0.55); ax[0].set_ylabel("mean first-token attention")
ax[0].set_title("(a) Authors' checkpoints (scratch-trained)")
labels = ["Control\n(LoRA only)", "Gate b=4\n(retrofit)", "Gate b=0\n(retrofit)"]
raw = [0.412, 0.409, 0.314]; eff = [0.412, 0.396, 0.195]
xs = range(3)
ax[1].bar([x - 0.2 for x in xs], raw, 0.4, label="softmax weight (raw)", color="#4c72b0")
ax[1].bar([x + 0.2 for x in xs], eff, 0.4, label="gate $\\times$ weight (effective)", color="#dd8452")
for x, r, e in zip(xs, raw, eff):
    ax[1].text(x - 0.2, r + 0.01, f"{r:.3f}", ha="center", fontsize=6.5)
    ax[1].text(x + 0.2, e + 0.01, f"{e:.3f}", ha="center", fontsize=6.5)
ax[1].set_xticks(list(xs)); ax[1].set_xticklabels(labels); ax[1].set_ylim(0, 0.55)
ax[1].set_title("(b) Our retrofit of R1-Distill-Qwen-1.5B"); ax[1].legend(loc="upper right"); ax[1].set_ylim(0, 0.62)
plt.tight_layout(); plt.savefig("fig_sink.pdf"); plt.close()

# ---- Fig 5: Phase 3 training loss (values logged by the trainer) ----
ep = [0.0889, 0.1778, 0.2667, 0.3556, 0.4444, 0.5333, 0.6222, 0.7111, 0.8, 0.8889, 0.9778,
      1.053, 1.142, 1.231, 1.32, 1.409, 1.498, 1.587, 1.676, 1.764, 1.853, 1.942]
runs = {
 "control": [0.366, 0.3496, 0.3279, 0.2491, 0.2537, 0.1985, 0.1717, 0.1947, 0.1695, 0.1809, 0.1645,
             0.2141, 0.2022, 0.1879, 0.188, 0.1838, 0.1571, 0.1606, 0.1869, 0.1838, 0.1892, 0.1595],
 "headwise": [0.3649, 0.3339, 0.2917, 0.199, 0.2346, 0.1859, 0.1641, 0.1834, 0.1626, 0.176, 0.1591,
              0.2055, 0.1928, 0.1806, 0.1774, 0.1752, 0.1521, 0.1552, 0.1771, 0.1763, 0.1796, 0.1519],
 "elementwise": [0.3447, 0.2737, 0.2448, 0.1793, 0.2213, 0.1782, 0.1588, 0.1689, 0.157, 0.1721, 0.1568,
                 0.186, 0.1632, 0.1466, 0.1436, 0.1454, 0.1206, 0.1182, 0.1464, 0.136, 0.1447, 0.1174],
 "b0": [1.301, 0.7944, 0.5302, 0.3458, 0.3535, 0.2856, 0.2532, 0.2579, 0.2253, 0.2449, 0.2199,
        0.2616, 0.2334, 0.2192, 0.2164, 0.2173, 0.1889, 0.1918, 0.2153, 0.2094, 0.2195, 0.1876]}
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.9), gridspec_kw={"width_ratios": [1.3, 1]})
lab = {"control": "control", "headwise": "headwise ($b$=4)", "elementwise": "elementwise ($b$=4)", "b0": "headwise ($b$=0)"}
for k, v in runs.items():
    ax[0].plot(ep, v, label=lab[k], color=C[k], lw=1)
ax[0].set_ylim(0.1, 0.5); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train loss"); ax[0].legend(fontsize=5.5)
ax[1].plot(ep[:6], runs["b0"][:6], color=C["b0"]); ax[1].set_title("$b$=0 start", fontsize=7)
ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.savefig("fig_phase3_loss.pdf"); plt.close()

# ---- Fig 6: pass@k and accuracy per seed ----
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.95))
ks = [1, 4, 16]
for name, vals, col in [("base R1", [0.454, 0.650, 0.767], C["base"]), ("control", [0.423, 0.605, 0.700], C["control"]),
                        ("headwise", [0.421, 0.617, 0.733], C["headwise"])]:
    ax[0].plot(ks, vals, "o-", ms=3, label=name, color=col)
ax[0].set_xscale("log", base=2); ax[0].set_xticks(ks); ax[0].set_xticklabels(ks)
ax[0].set_xlabel("$k$"); ax[0].set_ylabel("pass@$k$"); ax[0].legend(fontsize=5.5); ax[0].set_ylim(0.38, 0.82)
ax[0].set_title("30 hard problems", fontsize=7)
seeds = {"control": [0.60, 0.66, 0.62], "headwise": [0.64, 0.62, 0.63], "elementwise": [0.59, 0.57, 0.58]}
for i, (k, v) in enumerate(seeds.items()):
    ax[1].scatter([i] * 3, v, color=C[k], s=14, zorder=3)
    ax[1].hlines(sum(v) / 3, i - 0.25, i + 0.25, color="k", lw=1)
ax[1].axhline(0.59, color=C["base"], ls="--", lw=0.8); ax[1].text(2.45, 0.595, "base", fontsize=5.5, ha="right")
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["control", "head", "elem."], fontsize=6)
ax[1].set_ylabel("MATH-500 accuracy"); ax[1].set_ylim(0.54, 0.68); ax[1].set_title("3 seeds", fontsize=7)
plt.tight_layout(); plt.savefig("fig_passk_seeds.pdf"); plt.close()

# ---- Fig 7: CoT failure taxonomy ----
types = ["A loop, cut", "B long, cut", "C wrong", "D correct"]
data = {"control": [17, 17, 9, 57], "headwise": [18, 16, 4, 62], "elementwise": [19, 16, 10, 55]}
cols = ["#c44e52", "#dd8452", "#8172b3", "#55a868"]
fig, ax = plt.subplots(figsize=(3.45, 1.6))
left = {k: 0 for k in data}
for j, t in enumerate(types):
    for i, k in enumerate(data):
        ax.barh(i, data[k][j], left=left[k], color=cols[j], label=t if i == 0 else None)
        ax.text(left[k] + data[k][j] / 2, i, str(data[k][j]), ha="center", va="center", fontsize=6, color="white")
        left[k] += data[k][j]
ax.set_yticks(range(3)); ax.set_yticklabels(list(data)); ax.invert_yaxis(); ax.set_xlabel("problems (of 100, seed 42)")
ax.legend(ncol=4, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False)
plt.tight_layout(); plt.savefig("fig_taxonomy.pdf"); plt.close()
print("figures written")
