# subplot precision par classes 
import os, json
import matplotlib.pyplot as plt

model_name = "model_e20_bs16_lr0.001_warm0_decay1e-05_workers0_valbs32_minL15_inL30" 

def load_class_precision_vs_time(folder, class_id):
    xs, ys = [], []

    for fname in os.listdir(folder):
        if not fname.endswith("_pr_metrics.json"):
            continue

        with open(os.path.join(folder, fname), "r") as f:
            data = json.load(f)

        t = data["t_occlusions [s]"]
        prec = data["per_class"][str(class_id)]["precision"]

        xs.append(t)
        ys.append(prec)

    xs, ys = zip(*sorted(zip(xs, ys)))
    return list(xs), list(ys)


RESULTS_ROOT = "results"

# --- paths ---
MODEL_DIR = model_name          # ton meilleur modèle
CFG = "ALL"

BASELINE_MODEL_DIR = "AFLink_downloaded"
BASELINE_CFG = "TEMPORAL_SPATIAL"

base_path_model = os.path.join(RESULTS_ROOT, MODEL_DIR, CFG)
base_path_baseline = os.path.join(RESULTS_ROOT, BASELINE_MODEL_DIR, BASELINE_CFG)

CLASSES = {
    4: "(a) Motorbike",
    3: "(b) Pedestrian",
    1: "(c) Car",
}

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

for ax, (cls_id, cls_name) in zip(axes, CLASSES.items()):

    # --- Final model (noir) ---
    x, y = load_class_precision_vs_time(base_path_model, cls_id)
    ax.scatter(
        x, y,
        color="black",
        marker="o",
        s=60,
        label="Final model (ALL)" if cls_id == 4 else None
    )
    ax.plot(
        x, y,
        color="black",
        linewidth=1.8,
        alpha=0.7
    )

    # --- Baseline (gris) ---
    xb, yb = load_class_precision_vs_time(base_path_baseline, cls_id)
    ax.scatter(
        xb, yb,
        color="gray",
        marker="s",
        s=50,
        alpha=0.7,
        label="AFLink baseline (T+S)" if cls_id == 4 else None
    )
    ax.plot(
        xb, yb,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        alpha=0.6
    )

    ax.set_title(cls_name)
    ax.set_xlabel("Occlusion duration [s]")
    ax.grid(True, axis="y", alpha=0.3)

axes[0].set_ylabel("Precision")
plt.ylim(0.0, 1.05)

# --- légende globale ---
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)

plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig("figures/precision_per_class.png")
plt.show()