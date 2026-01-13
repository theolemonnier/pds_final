import os 
from os.path import join
import numpy as np 

from project.config import MODELS_DIR
from project.config import SEQUENCES_DICT, bad_test_seq_for_kalman

from project.utils import *


sequences = [seq for seq in SEQUENCES_DICT["test"] if seq not in bad_test_seq_for_kalman]

from project.utils import CONSTRAINT_CONFIGS
from tqdm import tqdm

"model names: "
"best_precision -> model_e20_bs32_lr0.01_warm0_decay0.0001_workers0_valbs32_minL15_inL30",
"best_recall -> model_e20_bs16_lr0.001_warm0_decay1e-05_workers0_valbs32_minL15_inL30", # the one used to get results 

model_name = "model_e20_bs16_lr0.001_warm0_decay1e-05_workers0_valbs32_minL15_inL30"


model_path = join(MODELS_DIR, model_name, "model.pth")


def evaluate_model_on_sequence(seq_name, model, constraints_cfg=None, n_occlusion=1): 

    if constraints_cfg == None: 
        constraints_cfg = {}    

    dataset = LinkData('', '')

    # AFLink thresholds 
    thrT = (0,15) # temporal
    thrS = 400 # spatial
    thrP = 5 # max cost threshold 
    out_dir = join(OCCLUDED_TRAJ_DIR, f"n={n_occlusion}", seq_name)
    out_txt = join(out_dir, "traj_recombined.txt")
    out_links = join(out_dir, "links.json")

    path = join(OCCLUDED_TRAJ_DIR, f"n={n_occlusion}", seq_name, "occluded_traj.txt")

    # run AFLink model using thresholds above
    # print(f"  → Run AFLink on {path}")
    linker = AFLink(
        path_in=path,
        path_out=out_txt,
        path_out_mapping = out_links,
        model=model,
        dataset=dataset,
        thrT=thrT,  # (-10, 30) for CenterTrack, FairMOT, TransTrack. # Temporal trhreshold
        thrS=thrS, # spatial threshold (L2 distance) 
        thrP=thrP,   # 0.10 for CenterTrack, FairMOT, TransTrack. # max cost threshold 
        **constraints_cfg, 
    )
    with torch.no_grad():
        linker.link()

    gt_path = join(OCCLUDED_TRAJ_DIR, f"n={n_occlusion}", seq_name, "associations.txt")
    occluded_traj_path = join(OCCLUDED_TRAJ_DIR, f"n={n_occlusion}", seq_name, "occluded_traj.txt")

    metrics = compute_TP_FP_FN(gt_txt_path= gt_path, pred_json_path=out_links, occluded_traj_path = occluded_traj_path,  filter_perturbation_only=True, compute_per_class=True)
    # print(metrics.items())

    return metrics["TP"], metrics["FP"], metrics["FN"], metrics["per_class"]


def save_pr_metrics_for_n(save_dir, n, precision, recall, per_class_sum, categories_dict):

    os.makedirs(save_dir, exist_ok=True)

    per_class_metrics = {}
    for c, name in categories_dict.items():
        TPc = per_class_sum[c]["TP"]
        FPc = per_class_sum[c]["FP"]
        FNc = per_class_sum[c]["FN"]

        pc = TPc / (TPc + FPc) if (TPc + FPc) > 0 else 0.0
        rc = TPc / (TPc + FNc) if (TPc + FNc) > 0 else 0.0

        per_class_metrics[c] = {
            "name": name,
            "precision": pc,
            "recall": rc,
            "TP": TPc,
            "FP": FPc,
            "FN": FNc,
        }

    data = {
        "n_occlusion [frames]": n,
        "t_occlusions [s]": n / 6, 
        "global": {
            "precision": precision,
            "recall": recall,
        },
        "per_class": per_class_metrics,
    }

    out_path = os.path.join(save_dir, f"n={n}_pr_metrics.json")
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"[Saved PR metrics] {out_path}")

# define bounds for perturbation 
n_max = 10 # occlusion duration in frames 
# occlusion_sweep = list(range(1, n_max + 1)) 
occlusion_sweep = [1, 3, 6, n_max] # to get results from report 


# load model 
model = PostLinker()
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()


# evaluation and computation of metrics 
for cfg_name in tqdm(CONSTRAINT_CONFIGS.keys()): 
    constraints_cfg = CONSTRAINT_CONFIGS[cfg_name]

    for n_occlusion in occlusion_sweep: 

        TP_count = FP_count = FN_count = 0
        per_class_sum = {c: {"TP": 0, "FP": 0, "FN": 0} for c in categories_dict.keys()}

        # evaluate model on all sequences 
        for seq in sequences:
            
            TP_i, FP_i, FN_i, per_class_i = evaluate_model_on_sequence(
                seq_name=seq,
                model=model,
                constraints_cfg=constraints_cfg, 
                n_occlusion=n_occlusion
            )

            # update coount of TP, FP anf FN
            TP_count += TP_i
            FP_count += FP_i
            FN_count += FN_i

            # same but per class
            if per_class_i is not None:
                for c in per_class_sum:
                    per_class_sum[c]["TP"] += per_class_i[c]["TP"]
                    per_class_sum[c]["FP"] += per_class_i[c]["FP"]
                    per_class_sum[c]["FN"] += per_class_i[c]["FN"]


        # compute precision and recall across all sequences 
        precision = TP_count / (TP_count + FP_count) if (TP_count + FP_count) > 0 else 0.0
        recall    = TP_count / (TP_count + FN_count) if (TP_count + FN_count) > 0 else 0.0
        # print(f"global p/r: {precision:.4f}/{recall:.4f}")

        for c, name in categories_dict.items():
            TPc = per_class_sum[c]["TP"]
            FPc = per_class_sum[c]["FP"]
            FNc = per_class_sum[c]["FN"]
            pc = TPc / (TPc + FPc) if (TPc + FPc) > 0 else 0.0
            rc = TPc / (TPc + FNc) if (TPc + FNc) > 0 else 0.0
            # print(f"{name:10s} p/r: {pc:.4f}/{rc:.4f}  (TP/FP/FN={TPc}/{FPc}/{FNc})")


        save_dir = join("results", model_name, cfg_name)

        save_pr_metrics_for_n(
            save_dir=save_dir,
            n=n_occlusion,
            precision=precision,
            recall=recall,
            per_class_sum=per_class_sum,
            categories_dict=categories_dict,
        )