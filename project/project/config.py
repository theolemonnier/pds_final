import os
from pathlib import Path
import sys 
from os.path import join


# ==== ROOT PATH OF PROJECT ====
# Automatically finds the project's root (2 levels above this file)
ROOT = Path(__file__).resolve().parents[2]

# ==== DATA DIRECTORIES ====
DATA_DIR = ROOT/"data"
RAW_DIR = DATA_DIR / "raw"
MOT_FORMAT_DIR = DATA_DIR / "mot_format"
DETECTIONS_DIR = DATA_DIR / "detections"
SELECTED_SEQUENCES_PATH = DATA_DIR / "selected_sequences.py"
TRAJ_DIR = DATA_DIR / "trajectories"
GT_FOR_AFLINK_DIR = DATA_DIR / "gt_for_AFLink"
PROTOTYPE_DIR = DATA_DIR / "prototype"
PERTURBED_TRAJ_DIR = DATA_DIR / "perturbed_traj"
OCCLUDED_TRAJ_DIR = DATA_DIR / "occluded_traj" 
PRE_LINK_DIR = DATA_DIR / "pre_link_traj"

PROCESSED_DIR = DATA_DIR / "processed"
GT_DIR = DATA_DIR / "gt"

# ==== RAW INPUT FILES ====
TRAIN_JSON = RAW_DIR / "train.json"
TEST_JSON = RAW_DIR / "test.json"


# ==== OUTPUT FILES (GENERATED) ====
TRAIN_TRAJ_FILE = TRAJ_DIR / "train_trajectories.pkl"
TEST_TRAJ_FILE = TRAJ_DIR / "test_trajectories.pkl"


# ==== MODEL DIRECTORY ====
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ==== DEFAULT MODEL / TRAINING HYPERPARAMETERS ====
ROOT_TRAIN = GT_FOR_AFLINK_DIR

HYPERPARAMS = {
    "train_batch": 16,
    "train_epoch": 1,
    "train_lr": 0.001,
    "train_warm": 0,
    "train_decay": 0.00001,
    "num_workers": 0,
    "val_batch": 32,
    "model_minLen": 15,
    "model_inputLen": 30,
} # a rajouter: les constantes de perturbations car le domaine n'est pas le meme 


GRID_SEARCH_PARAMS = {
    "train_batch": [16, 32],# 8 abandonné trop lent
    "train_epoch": 20,
    "train_lr": [1e-2, 1e-3, 1e-4],
    "train_warm": 0,
    "train_decay": [0.0001, 0.00001],
    "num_workers": 0,
    "val_batch": 32,
    "model_minLen": 15,
    "model_inputLen": [30],
} 

# GRID_SEARCH_PARAMS = {
#     "train_batch": [32],# 8 abandonné trop lent
#     "train_epoch": 20,
#     "train_lr": [1e-2],
#     "train_warm": 0,
#     "train_decay": [1e-5],
#     "num_workers": 0,
#     "val_batch": 32,
#     "model_minLen": 7,
#     "model_inputLen": [15],
# } 


# ======import sequences dict from selected_sequences ========= 
module_path = join(ROOT,"data")

# 2. Ajoutez ce chemin à sys.path
sys.path.append(module_path)

try:
    # 3. Importez le fichier comme un module (sans l'extension .py)
    # Si le fichier s'appelle sequences.py, le module est 'sequences'
    from selected_sequences import sequences as SEQUENCES_DICT
    # print("Données importées avec succès.")

except ImportError as e:
    print(f"Erreur d'importation : {e}. Assurez-vous que le chemin est correct et que le fichier existe.")

# Optionnel : Retirez le chemin après l'importation pour nettoyer
sys.path.pop()

# ======== other stuff ==========
categories_dict = {0: "bus", 1: "car", 2:"bike", 3:"ped", 4:"motorbike", 5:"truck", 6:"tricyle", 7:"van", -1:"No Label", 9:"unknown", 8:"unkown"}

fps = 6 

bad_train_seq_for_kalman = ["DJI_0067_cut3", "DJI_0073_cut3"]
bad_test_seq_for_kalman = {"DJI_0065_cut2", "DJI_0073_cut3", "DJI_0076_cut1"}
