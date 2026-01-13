import os
import json
import matplotlib.pyplot as plt

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# ------------------ utils ------------------ #
def load_precision_curve(folder):
    xs, ys = [], []
    for fname in os.listdir(folder):
        if not fname.endswith("_pr_metrics.json"):
            continue
        with open(os.path.join(folder, fname), "r") as f:
            data = json.load(f)
        xs.append(data["t_occlusions [s]"])
        ys.append(data["global"]["precision"])
    xs, ys = zip(*sorted(zip(xs, ys)))
    return list(xs), list(ys)


def load_recall_curve(folder):
    xs, ys = [], []
    for fname in os.listdir(folder):
        if not fname.endswith("_pr_metrics.json"):
            continue
        with open(os.path.join(folder, fname), "r") as f:
            data = json.load(f)
        xs.append(data["t_occlusions [s]"])
        ys.append(data["global"]["recall"])
    xs, ys = zip(*sorted(zip(xs, ys)))
    return list(xs), list(ys)


# ------------------ paths ------------------ #
BASE_RESULTS = "results"
model_name = "model_e20_bs16_lr0.001_warm0_decay1e-05_workers0_valbs32_minL15_inL30" # to be change if you want to evaluate another model 

aflink_baseline_path = os.path.join(
    BASE_RESULTS, "AFLink_downloaded", "TEMPORAL_SPATIAL"
)
best_model_path = os.path.join(
    BASE_RESULTS, model_name, "ALL"
)

# ------------------ load data ------------------ #
x_af_p, y_af_p = load_precision_curve(aflink_baseline_path)
x_bm_p, y_bm_p = load_precision_curve(best_model_path)

x_af_r, y_af_r = load_recall_curve(aflink_baseline_path)
x_bm_r, y_bm_r = load_recall_curve(best_model_path)

# ------------------ plot ------------------ #
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)

# ---- (a) Precision ---- #
ax = axes[0]

ax.scatter(x_af_p, y_af_p, color="gray", marker="s", s=60, label="AFLink baseline")
ax.plot(x_af_p, y_af_p, color="gray", linestyle="--", alpha=0.6)

ax.scatter(x_bm_p, y_bm_p, color="black", marker="o", s=60, label="Final model")
ax.plot(x_bm_p, y_bm_p, color="black", alpha=0.7)

ax.set_title("(a) Precision vs occlusion duration")
ax.set_xlabel("Occlusion duration [s]")
ax.set_ylabel("Precision")
ax.set_ylim(0.0, 1.05)
ax.grid(True, axis="y", alpha=0.3)

# ---- (b) Recall ---- #
ax = axes[1]

ax.scatter(x_af_r, y_af_r, color="gray", marker="s", s=60)
ax.plot(x_af_r, y_af_r, color="gray", linestyle="--", alpha=0.6)

ax.scatter(x_bm_r, y_bm_r, color="black", marker="o", s=60)
ax.plot(x_bm_r, y_bm_r, color="black", alpha=0.7)

ax.set_title("(b) Recall vs occlusion duration")
ax.set_xlabel("Occlusion duration [s]")
ax.set_ylabel("Recall")
ax.set_ylim(0.0, 1.05)
ax.grid(True, axis="y", alpha=0.3)

# ---- legend (unique) ---- #
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)

plt.tight_layout(rect=[0, 0.12, 1, 1])
plt.savefig("figures/precision_recall_vs_gap.png")
plt.show()