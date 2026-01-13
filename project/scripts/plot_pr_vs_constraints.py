import os, json
import matplotlib.pyplot as plt

# ------------------ config ------------------ #
model_name = "model_e20_bs16_lr0.001_warm0_decay1e-05_workers0_valbs32_minL15_inL30" # model name to adapt if you want to evaluate an other model 
RESULTS_ROOT = "results"
BEST_MODEL_DIRNAME = model_name
N_LIST = [1, 3, 6, 10] # number of frame gaps considered 

CONFIG_ORDER = [
    "TEMPORAL_SPATIAL",
    "TEMPORAL_SPATIAL_FORWARD",
    "TEMPORAL_SPATIAL_FORWARD_COSINE",
    "TEMPORAL_SPATIAL_FORWARD_COSINE_MARGIN",
    "ALL",
]

X_LABELS = [
    "T + S",
    "+ Forward",
    "+ Direction",
    "+ Margin",
    "+ Prediction",
]

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
LINESTYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]
LINEWIDTH = 1.8
MARKERSIZE = 6

# ------------------ loaders ------------------ #
def load_metric_for(model_dirname, cfg_name, n, key):
    path = os.path.join(RESULTS_ROOT, model_dirname, cfg_name, f"n={n}_pr_metrics.json")
    with open(path, "r") as f:
        data = json.load(f)
    return float(data["global"][key])

def load_time_seconds_for(model_dirname, cfg_name, n):
    path = os.path.join(RESULTS_ROOT, model_dirname, cfg_name, f"n={n}_pr_metrics.json")
    with open(path, "r") as f:
        data = json.load(f)
    return float(data.get("t_occlusions [s]", n / 6.0))

# ------------------ plot ------------------ #
x = list(range(len(CONFIG_ORDER)))

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharex=True, sharey=True)

# ---- (a) Precision ---- #
ax = axes[0]
for idx, n in enumerate(N_LIST):
    t_sec = load_time_seconds_for(BEST_MODEL_DIRNAME, CONFIG_ORDER[0], n)
    y = [load_metric_for(BEST_MODEL_DIRNAME, cfg, n, "precision") for cfg in CONFIG_ORDER]

    ax.plot(
        x, y,
        color=COLORS[idx],
        linestyle=LINESTYLES[idx],
        marker=MARKERS[idx],
        linewidth=LINEWIDTH,
        markersize=MARKERSIZE,
        label=f"gap ≈ {t_sec:.2f}s (n={n})",
    )

ax.set_title("(a) Precision")
ax.set_xlabel("Added motion constraints")
ax.set_ylabel("Precision")
ax.set_xticks(x)
ax.set_xticklabels(X_LABELS)
ax.grid(True, axis="y", alpha=0.25)
ax.set_ylim(0.0, 1.05)

# ---- (b) Recall ---- #
ax = axes[1]
for idx, n in enumerate(N_LIST):
    y = [load_metric_for(BEST_MODEL_DIRNAME, cfg, n, "recall") for cfg in CONFIG_ORDER]

    ax.plot(
        x, y,
        color=COLORS[idx],
        linestyle=LINESTYLES[idx],
        marker=MARKERS[idx],
        linewidth=LINEWIDTH,
        markersize=MARKERSIZE,
    )

ax.set_title("(b) Recall")
ax.set_xlabel("Added motion constraints")
ax.set_ylabel("Recall")
ax.set_xticks(x)
ax.set_xticklabels(X_LABELS)
ax.grid(True, axis="y", alpha=0.25)
ax.set_ylim(0.0, 1.05)

# ---- legend (unique) ---- #
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)

plt.tight_layout(rect=[0, 0.12, 1, 1])
plt.savefig("figures/constraints_ablation_precision_recall.png")

plt.show()
