import json
from pathlib import Path
import numpy as np

import torch
import numpy as np
from os.path import join, exists
from collections import defaultdict
from sklearn.preprocessing import normalize
from scipy.optimize import linear_sum_assignment
import project.StrongSORT.AFLink.config as cfg
from project.StrongSORT.AFLink.train import train
from project.StrongSORT.AFLink.dataset import LinkData
from project.StrongSORT.AFLink.model import PostLinker
from datetime import datetime
import json 
from random import randint, normalvariate
from torch.utils.data import Dataset, DataLoader
from project.config import HYPERPARAMS, SEQUENCES_DICT, bad_train_seq_for_kalman, bad_test_seq_for_kalman, MOT_FORMAT_DIR, DETECTIONS_DIR, TRAJ_DIR, GT_FOR_AFLINK_DIR, OCCLUDED_TRAJ_DIR

import sys
import random
import colorsys
import cv2
import os 
from os.path import join, dirname





SEQ = SEQUENCES_DICT

# print(f"keys available are {SEQ.keys()}")
SEQ["train"] = [train_seq for train_seq in SEQ["train"] if train_seq not in bad_train_seq_for_kalman]
SEQ["test"] = [test_seq for test_seq in SEQ["test"] if test_seq not in bad_test_seq_for_kalman]


def load_json(path):
    """
    Load a JSON file and return its content as a Python object (dict or list).

    Parameters
    ----------
    path : str or Path
        Path to the JSON file.

    Returns
    -------
    data : dict or list
        Parsed JSON content.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    json.JSONDecodeError
        If the file is not valid JSON.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r") as f:
        return json.load(f)
    
categories = [
        {
            "id": 0,
            "name": "bus"
        },
        {
            "id": 1,
            "name": "car"
        },
        {
            "id": 2,
            "name": "bike"
        },
        {
            "id": 3,
            "name": "ped"
        },
        {
            "id": 4,
            "name": "motorbike"
        },
        {
            "id": 5,
            "name": "truck"
        },
        {
            "id": 6,
            "name": "tricycle"
        },
        {
            "id": 7,
            "name": "van"
        }
]

categories_dict = {0: "bus", 1: "car", 2:"bike", 3:"ped", 4:"motorbike", 5:"truck", 6:"tricyle", 7:"van"}


# ================== VISUALIZATION ===========================

def is_folder_empty(path):
    # Cette fonction est utilisée ailleurs dans votre code pour vérifier si un dossier est vide.
    # On ajoute un try/except pour gérer le cas où le dossier n'existe pas.
    try:
        # os.listdir(path) will raise FileNotFoundError if the path doesn't exist
        return not os.listdir(path)
    
    except FileNotFoundError:
        # 1. Print a clear error message
        print("---------------------------------------------------------")
        print(f"🛑 ERREUR FATALE : Dossier introuvable.")
        print(f"Le chemin spécifié n'existe pas ou est incorrect :")
        print(f"-> {path}")
        print("Veuillez corriger le chemin et relancer le programme.")
        print("---------------------------------------------------------")
        
        # 2. Stop the program immediately
        sys.exit(1) # sys.exit(1) indique une sortie avec une erreur (non-zero exit status)

    except Exception as e:
        # Gérer d'autres erreurs potentielles (ex: permission denied)
        print(f"🛑 ERREUR INCONNUE lors de l'accès au chemin {path}: {e}")
        sys.exit(1)


def prepare_frame_detections(all_detections_data, frame_id):
    "return list of dict; each element of the list refers to a detection in the frame"
    frame_id_column = all_detections_data[:,0]

    # creation of a mask to select all lines where first col element (ie frame id column) is equal to current frame id
    # return list of boolean, boolean is True if corbboxponding line starts by current_frame_id
    frame_mask = frame_id_column == frame_id

    # Appliquer le masque pour extraire les lignes correspondantes
    frame_detections_np = all_detections_data[frame_mask]

    current_frame_detections = []

    for detection_row in frame_detections_np:
        detection_info = {}
        detection_info["traj_id"] = detection_row[1]
        detection_info["bbox_tlwh"] = detection_row[2:6]
        detection_info["confidence_score"] = detection_row[6]
        detection_info["cat"] = detection_row[7]
        current_frame_detections.append(detection_info)

    return current_frame_detections


def unwrap_frame_detections(frame_detections): 
    traj_ids = [detection["traj_id"] for detection in frame_detections]
    bboxes = [detection["bbox_tlwh"] for detection in frame_detections]
    confidence_scores = [detection["confidence_score"] for detection in frame_detections]
    cats = [detection["cat"] for detection in frame_detections]
    labels = [categories_dict[cat] for cat in cats]

    return traj_ids, bboxes, confidence_scores, labels 


def get_color_for_id(track_id):
    """
    Generate a highly visible, bright, deterministic BGR color
    from an integer ID using HSV color space.
    """
    # Use the track_id to generate a reproducible hue
    random.seed(int(track_id))
    
    # Pick a hue in [0, 1]
    h = (track_id * 0.07) % 1   # spreads colors nicely
    
    # Full saturation + full brightness = vivid colors
    s = 1.0
    v = 1.0

    # Convert HSV -> RGB in [0,1]
    r, g, b = colorsys.hsv_to_rgb(h, s, v)

    # Convert to BGR uint8
    return int(b * 255), int(g * 255), int(r * 255)


def drawBoundingBoxes(imageData, frame_detections):
    """Draw bounding boxes on an image.
    imageData: image data in numpy array format
    frame_detection: list of dict;  
    """

    traj_ids, bboxes, confidence_scores, labels = unwrap_frame_detections(frame_detections=frame_detections)

    for i, bbox in enumerate(bboxes):

            # Les dimensions de l'image sont calculées une seule fois
            imgHeight, imgWidth, _ = imageData.shape
            thick = int((imgHeight + imgWidth) // 900)
            font = cv2.FONT_HERSHEY_SIMPLEX # Une police lisible

            # 1. Extraction des coordonnées et conversion TLWH -> TLBR
            left = int(bbox[0])
            top = int(bbox[1])
            width = int(bbox[2])
            height = int(bbox[3])
            
            right = left + width
            bottom = top + height
            
            # 2. Récupération des informations additionnelles
            track_id = traj_ids[i]
            confidence = confidence_scores[i]
            category_label = labels[i]
            
            # 3. Création du texte du label combiné (Label, ID de Trajectoire, Confiance)
            # On utilise une chaîne formatée (f-string) pour combiner les informations.
            # On s'assure que la confiance est formatée avec 2 décimales.
            
            # Le label combiné doit être une chaîne de caractères (str)
            combined_infos = f"ID:{int(track_id)} | {category_label}"
            
            # 4. Dessiner le rectangle
            color = get_color_for_id(track_id=track_id)
            cv2.rectangle(imageData, (left, top), (right, bottom), color, thick)
            
            # 5. Dessiner le texte du label
            # Assurez-vous que 'category_label' est une chaîne pour cv2.putText
            cv2.putText(
                imageData, 
                combined_infos, 
                (left, top - 12),           # Position du texte (juste au-dessus de la boîte)
                font, 
                5e-4 * imgHeight,           # Échelle de la police
                color, 
                thick // 3                  # Épaisseur du texte
            )
    return imageData


def drawTitle(imageData, title): 
    # Les dimensions de l'image sont calculées une seule fois
    imgHeight, imgWidth, _ = imageData.shape
    thick = int((imgHeight + imgWidth) // 900)
    font = cv2.FONT_HERSHEY_SIMPLEX # Une police lisible

    # Calcule la position X centrale pour le texte et une position Y proche du bas.
    text_size = cv2.getTextSize(title, font, 1e-3 * imgHeight, thick // 3)[0]
    text_x = (imgWidth - text_size[0]) // 2
    text_y = imgHeight - 20 # 20 pixels au-dessus du bord inférieur

    cv2.putText(imageData, title, (text_x, text_y), font, 1e-3 * imgHeight, (255, 255, 255), thick // 3)
    return imageData


def draw_detections_on_image(img, all_detections_data, frame_id, seq_dir):
    frame_detections = prepare_frame_detections(all_detections_data=all_detections_data, frame_id=frame_id)
    imageData = drawBoundingBoxes(imageData=img, frame_detections=frame_detections)
    imageData = drawTitle(imageData=imageData, title=seq_dir)
    return imageData


def _load_overlay_data(split, seq_name, overlay, mode="train", path=None):
    """
    overlay: "ann" | "traj" | "gt" | "path"
    returns: all_detections_data (np array), first_img_index (int)
    """
    # Default first frame index from detections (same logic as your code)
    det_path = join(DETECTIONS_DIR, split, f"{seq_name}.npy")
    det_data = np.load(det_path)
    first_img_index = int(det_data[0, 0])

    if overlay == "ann":
        return det_data, first_img_index

    if overlay == "traj":
        traj_path = join(TRAJ_DIR, split, f"{seq_name}.txt")
        return np.loadtxt(traj_path, delimiter=","), first_img_index

    if overlay == "gt":
        gt_path = join(GT_FOR_AFLINK_DIR, seq_name, "gt", f"gt_{mode}_half.txt")
        return np.loadtxt(gt_path, delimiter=","), first_img_index

    if overlay == "path":
        if path is None:
            raise ValueError("overlay='path' requires `path`.")
        return np.loadtxt(path, delimiter=","), first_img_index

    raise ValueError(f"Unknown overlay: {overlay}")


def _make_video(split, seq_name, all_detections_data, first_img_index, out_path):
    """Core video creation logic."""
    seq_dir = join(MOT_FORMAT_DIR, split, seq_name)
    img1_dir = join(seq_dir, "img1")

    if is_folder_empty(img1_dir):
        print("Le dossier img1 pour cette séquence est vide.")
        return None

    # frame size from first image
    first_img_path = join(img1_dir, os.listdir(img1_dir)[0])
    first_img = cv2.imread(first_img_path)
    img_h, img_w, _ = first_img.shape

    os.makedirs(dirname(out_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"X264")
    video = cv2.VideoWriter(out_path, fourcc, fps=6, frameSize=(img_w, img_h), isColor=True)

    for i, img_name in enumerate(os.listdir(img1_dir), start=first_img_index):
        frame_id = i
        img_path = join(img1_dir, img_name)
        img = cv2.imread(img_path)

        imageData = draw_detections_on_image(
            img=img,
            all_detections_data=all_detections_data,
            frame_id=frame_id,
            seq_dir=seq_dir,
        )

        cv2.putText(imageData, f"FRAME {frame_id}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        video.write(imageData)

    video.release()
    return out_path


# -------------------------
# Public wrappers (3 methods)
# -------------------------

def create_video_annotations(split, seq_name):
    data, first_idx = _load_overlay_data(split, seq_name, overlay="ann")
    out_path = join("results", "annotations_only", split, f"{seq_name}.mp4")
    return _make_video(split, seq_name, data, first_idx, out_path)


def create_video_trajectories(split, seq_name):
    data, first_idx = _load_overlay_data(split, seq_name, overlay="traj")
    out_path = join("results", "traj", split, f"{seq_name}.mp4")
    return _make_video(split, seq_name, data, first_idx, out_path)


def create_video_occluded(split, seq_name, n):
    """
    n: occlusion length parameter (integer)
    """
    path = join(
        OCCLUDED_TRAJ_DIR,
        f"n={n}",
        seq_name,
        "occluded_traj.txt",
    )

    data, first_idx = _load_overlay_data(
        split, seq_name, overlay="path", path=path
    )

    out_path = join("results", "perturbations", f"n={n}", f"{seq_name}.mp4")
    return _make_video(split, seq_name, data, first_idx, out_path)

# ========= CREATE OCCLUSIONS ==========


# ========= COMPUTE METRICS ============

# def compute_precision_recall(gt_txt_path, pred_json_path):
    # --- Load GT ---
    gt_pairs = set()
    with open(gt_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pred_id, gt_id = line.split(",")
            gt_pairs.add((int(pred_id), int(gt_id)))

    # --- Load predictions ---
    with open(pred_json_path, "r") as f:
        data = json.load(f)

    pred_pairs = set()
    for k, v in data.get("mapping", {}).items():
        pred_id = int(float(k))
        if len(v) == 0:
            continue
        gt_id = int(v[0])
        pred_pairs.add((pred_id, gt_id))

    # --- Compute metrics ---
    TP = len(gt_pairs & pred_pairs)
    FP = len(pred_pairs - gt_pairs)
    FN = len(gt_pairs - pred_pairs)

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "precision": precision,
        "recall": recall
    }

# ========== TO BE DEFINED=========== 

categories_dict = {
    0: "bus",
    1: "car",
    2: "bike",
    3: "ped",
    4: "motorbike",
    5: "truck",
    6: "tricyle",
    7: "van",
}

from typing import Optional

ONE_M = 1_000_000

def _pair_is_perturbation_related(a: int, b: int, thr: int = ONE_M) -> bool:
    return (a > thr) or (b > thr)

def _infer_class_from_pair(a: int, b: int) -> Optional[int]:
    lo, hi = (a, b) if a <= b else (b, a)
    diff = hi - lo

    # bus: +8e6 => class 0
    if diff == 8 * ONE_M:
        return 0

    if diff % ONE_M != 0:
        return None

    c = diff // ONE_M
    if 1 <= c <= 7:
        return int(c)

    return None

def _build_id2cls_from_file(traj_path: str, delimiter: str = ","):
    """
    Build id->class from a track file, and also populate encoded ids (id + k*1e6).
    This lets you query class for both normal and encoded ids.
    """
    arr = np.loadtxt(traj_path, delimiter=delimiter)
    id2cls = {}

    for row in arr:
        tid = int(row[1])
        cat = int(row[7])

        # store base id
        id2cls[tid] = cat

        # store encoded variants so lookup works for ids > 1e6 too
        for k in range(1, 9):  # 1..7 and 8 (bus encoding)
            id2cls[tid + k * ONE_M] = cat

    return id2cls

def compute_TP_FP_FN(
    gt_txt_path: str,
    pred_json_path: str,
    occluded_traj_path: str,   # <--- NEW: file used to read classes if needed
    *,
    delimiter_tracks: str = ",",
    filter_perturbation_only: bool = True,
    compute_per_class: bool = True,
    categories_dict=None,
):
    if categories_dict is None:
        categories_dict = {0: "bus", 1: "car", 2:"bike", 3:"ped", 4:"motorbike", 5:"truck", 6:"tricyle", 7:"van"}

    # Build class lookup once
    id2cls = _build_id2cls_from_file(occluded_traj_path, delimiter=delimiter_tracks)

    # --- Load GT ---
    gt_pairs_all = set()
    with open(gt_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            a, b = line.split(",")
            gt_pairs_all.add((int(a), int(b)))

    # --- Load predictions ---
    with open(pred_json_path, "r") as f:
        data = json.load(f)

    pred_pairs_all = set()
    for k, v in data.get("mapping", {}).items():
        a = int(float(k))
        if not v:
            continue
        b = int(v[0])
        pred_pairs_all.add((a, b))

    # --- Optional: filter perturbation-only ---
    if filter_perturbation_only:
        gt_pairs = {p for p in gt_pairs_all if _pair_is_perturbation_related(p[0], p[1])}
        pred_pairs = {p for p in pred_pairs_all if _pair_is_perturbation_related(p[0], p[1])}
    else:
        gt_pairs = gt_pairs_all
        pred_pairs = pred_pairs_all

    # --- Global metrics (unchanged) ---
    TP = len(gt_pairs & pred_pairs)
    FP = len(pred_pairs - gt_pairs)
    FN = len(gt_pairs - pred_pairs)

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    out = {"TP": TP, "FP": FP, "FN": FN, "precision": precision, "recall": recall}

    # --- Per-class metrics (UPDATED with fallback + mismatch) ---
    if compute_per_class:
        per_class = {}
        FP_mismatch = 0

        # bucket GT by class using encoding (reliable)
        gt_by_class = {c: set() for c in categories_dict.keys()}
        for p in gt_pairs:
            cls = _infer_class_from_pair(p[0], p[1])
            if cls is not None and cls in gt_by_class:
                gt_by_class[cls].add(p)

        # bucket predictions: try encoding; else fallback to file classes
        pred_by_class = {c: set() for c in categories_dict.keys()}
        for p in pred_pairs:
            cls = _infer_class_from_pair(p[0], p[1])
            if cls is not None and cls in pred_by_class:
                pred_by_class[cls].add(p)
                continue

            a, b = p
            ca = id2cls.get(a, None)
            cb = id2cls.get(b, None)

            # if unknown classes -> keep it only in global, ignore for per-class
            if ca is None or cb is None:
                continue

            if ca == cb:
                # same category => count as FP of that category (if not in GT bucket)
                if ca in pred_by_class:
                    pred_by_class[ca].add(p)
            else:
                # explicit class mismatch
                FP_mismatch += 1

        # compute per-class TP/FP/FN
        for c, name in categories_dict.items():
            gt_c = gt_by_class[c]
            pred_c = pred_by_class[c]

            TPc = len(gt_c & pred_c)
            FPc = len(pred_c - gt_c)
            FNc = len(gt_c - pred_c)

            pc = TPc / (TPc + FPc) if (TPc + FPc) > 0 else 0.0
            rc = TPc / (TPc + FNc) if (TPc + FNc) > 0 else 0.0

            per_class[c] = {
                "name": name,
                "TP": TPc,
                "FP": FPc,
                "FN": FNc,
                "precision": pc,
                "recall": rc,
                "n_gt": len(gt_c),
                "n_pred": len(pred_c),
            }

        out["per_class"] = per_class
        out["FP_mismatch"] = FP_mismatch

    return out



# ===========ADD CONSTRAINTS TO AFLINK =================

CONSTRAINT_CONFIGS = {

    "TEMPORAL_SPATIAL": {
        "use_temporal_gap": True,
        "use_spatial_threshold": True,
    },
    "TEMPORAL_SPATIAL_FORWARD": {
        "use_temporal_gap": True,
        "use_spatial_threshold": True,
        "use_going_forward": True,
    },
    "TEMPORAL_SPATIAL_FORWARD_COSINE": {
        "use_temporal_gap": True,
        "use_spatial_threshold": True,
        "use_going_forward": True,
        "use_direction_coherence": True,  # cosine between velocities
    },
    "TEMPORAL_SPATIAL_FORWARD_COSINE_MARGIN": {
        "use_temporal_gap": True,
        "use_spatial_threshold": True,
        "use_going_forward": True,
        "use_direction_coherence": True,
        "use_forward_margin": True,
    },
    "ALL": {
        "use_temporal_gap": True,
        "use_spatial_threshold": True,
        "use_going_forward": True,
        "use_direction_coherence": True,
        "use_forward_margin": True,
        "use_predictive_gate": True,
    },
}



def estimate_velocity(info, K=5):
    pts = np.array([x[1:3] for x in info[-K:]])
    ts  = np.array([x[0]   for x in info[-K:]])
    if len(pts) < 2:
        return None
    v = (pts[-1] - pts[0]) / (ts[-1] - ts[0])
    return v


def predictive_gate(info_i, info_j, dt, r_max_px=30, K=5):
    bi = np.array(info_i[-1][1:3], dtype=float)
    bj = np.array(info_j[0][1:3], dtype=float)

    vi = estimate_velocity(info_i, K=K)
    if vi is None:
        return False

    b_pred = bi + vi * dt
    r = np.linalg.norm(bj - b_pred)  # residual in pixels
    return r <= r_max_px


class AFLink:
    def __init__(
        self,
        path_in,
        path_out,
        path_out_mapping,
        model,
        dataset,
        thrT: tuple,
        thrS: int,
        thrP: float,

        # --- constraint toggles (OFF by default)
        use_temporal_gap: bool = False,
        use_spatial_threshold: bool = False,
        use_going_forward: bool = False,
        use_direction_coherence: bool = False,
        use_forward_margin: bool = False,
        use_predictive_gate: bool = False,

        # --- constraint parameters
        forward_margin_px: float = 10.0,
        predictive_r_max_px: float = 60.0,
        velocity_K: int = 5,
    ):
        # thresholds
        self.thrP = thrP
        self.thrT = thrT
        self.thrS = thrS

        # data / model
        self.model = model
        self.dataset = dataset
        self.path_out = path_out
        self.path_out_mapping = path_out_mapping
        self.track = np.loadtxt(path_in, delimiter=',')
        self.INFINITY = 1e5

        # device
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        else:
            self.model = self.model.cpu()
        self.model.eval()

        # --- constraint config
        self.use_temporal_gap = use_temporal_gap
        self.use_spatial_threshold = use_spatial_threshold
        self.use_going_forward = use_going_forward
        self.use_direction_coherence = use_direction_coherence
        self.use_forward_margin = use_forward_margin
        self.use_predictive_gate = use_predictive_gate

        # --- constraint params
        self.forward_margin_px = forward_margin_px
        self.predictive_r_max_px = predictive_r_max_px
        self.velocity_K = velocity_K

    # Get trajectory information
    def gather_info(self):
        id2info = defaultdict(list)
        self.track = self.track[np.argsort(self.track[:, 0])]  # sort by frame index
        for row in self.track:
            f, i, x, y, w, h = row[:6]
            id2info[i].append([f, x, y, w, h])
        self.track = np.array(self.track)
        id2info = {k: np.array(v) for k, v in id2info.items()}
        return id2info

    # Cost matrix compression
    def compression(self, cost_matrix, ids):
        # Row compression
        mask_row = cost_matrix.min(axis=1) < self.thrP
        matrix = cost_matrix[mask_row, :]
        ids_row = ids[mask_row]
        # Column compression
        mask_col = cost_matrix.min(axis=0) < self.thrP
        matrix = matrix[:, mask_col]
        ids_col = ids[mask_col]
        # Matrix compression
        return matrix, ids_row, ids_col

    # Link cost prediction
    def predict(self, track1, track2):
        track1, track2 = self.dataset.transform(track1, track2)
        # track1, track2 = track1.unsqueeze(0).cuda(), track2.unsqueeze(0).cuda() # for GPU only
        if torch.cuda.is_available():
            track1, track2 = track1.unsqueeze(0).cuda(), track2.unsqueeze(0).cuda()  # for GPU
        else:
            track1, track2 = track1.unsqueeze(0).cpu(), track2.unsqueeze(0).cpu()  # for CPU
        score = self.model(track1, track2)[0, 1].detach().cpu().numpy()
        return 1 - score

    # Deduplication: remove cases where the same frame and same ID have multiple bounding boxes
    @staticmethod
    def deduplicate(tracks):
        _, index = np.unique(tracks[:, :2], return_index=True, axis=0)  # ensure uniqueness of frame number and ID
        return tracks[index]

    # Main function
    def link(self):
        id2info = self.gather_info()
        num = len(id2info)  # number of targets
        ids = np.array(list(id2info))  # target IDs
        fn_l2 = lambda x, y: np.sqrt(x ** 2 + y ** 2)  # L2 distance
        cost_matrix = np.ones((num, num)) * self.INFINITY  # cost matrix

        # Compute cost matrix
        for i, id_i in enumerate(ids):      # previous trajectory
            for j, id_j in enumerate(ids):  # next trajectory
                if id_i == id_j:
                    continue   # prevent self-linking

                info_i, info_j = id2info[id_i], id2info[id_j]
                fi, bi = info_i[-1][0], np.array(info_i[-1][1:3], dtype=float)
                fj, bj = info_j[0][0],  np.array(info_j[0][1:3], dtype=float)

                dt = fj - fi
                dx = bj - bi

                # 1) temporal gap constraint
                if self.use_temporal_gap:
                    if not (self.thrT[0] <= dt < self.thrT[1]):
                        continue

                # 2) spatial threshold constraint
                if self.use_spatial_threshold:
                    if self.thrS < fn_l2(dx[0], dx[1]):
                        continue

                # compute velocities only if needed
                need_vi = (
                    self.use_going_forward
                    or self.use_direction_coherence
                    or self.use_forward_margin
                    or self.use_predictive_gate
                )
                need_vj = self.use_direction_coherence

                vi = None
                vj = None

                if need_vi:
                    vi = estimate_velocity(info_i, K=self.velocity_K)
                    if vi is None:
                        continue

                if need_vj:
                    vj = estimate_velocity(info_j, K=self.velocity_K)
                    if vj is None:
                        continue

                # 3) going forward constraint: dot(dx, vi) > 0
                if self.use_going_forward:
                    if np.dot(dx, vi) <= 0:
                        continue

                # 4) direction coherence constraint: cos(vi, vj) >= 0
                if self.use_direction_coherence:
                    speed_i = np.linalg.norm(vi)
                    speed_j = np.linalg.norm(vj)
                    if speed_i < 1e-3 or speed_j < 1e-3:
                        continue
                    cos_dir = np.dot(vi, vj) / (speed_i * speed_j)
                    if cos_dir < 0:
                        continue

                # 5) forward margin constraint: dot(dx, di) >= -margin
                if self.use_forward_margin:
                    speed = np.linalg.norm(vi)
                    if speed < 1e-3:
                        continue
                    di = vi / speed
                    if np.dot(dx, di) < +float(self.forward_margin_px):
                        continue

                # 6) predictive gate constraint
                if self.use_predictive_gate:
                    if not predictive_gate(
                        info_i,
                        info_j,
                        dt,
                        r_max_px=float(self.predictive_r_max_px),
                        K=self.velocity_K,
                    ):
                        continue

                # model cost
                cost = self.predict(info_i, info_j)
                if cost <= self.thrP:
                    cost_matrix[i, j] = cost

        # Optimal bipartite matching
        id2id = dict()  # temporary matching results
        ID2ID = dict()  # final matching results
        cost_matrix, ids_row, ids_col = self.compression(cost_matrix, ids)
        indices = linear_sum_assignment(cost_matrix)

        for ii, jj in zip(indices[0], indices[1]):
            if cost_matrix[ii, jj] < self.thrP:
                id2id[ids_row[ii]] = ids_col[jj]

        for k, v in id2id.items():
            if k in ID2ID:
                ID2ID[v] = ID2ID[k]
            else:
                ID2ID[v] = k

        # Result storage
        res = self.track.copy()
        for k, v in ID2ID.items():
            res[res[:, 1] == k, 1] = v

        res = self.deduplicate(res)
        np.savetxt(
            self.path_out,
            res,
            fmt='%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%d'  # to add class
        )

        # Store id2id mapping in json
        json_data = {"mapping": {str(k): [v] for k, v in id2id.items()}}
        with open(self.path_out_mapping, "w") as f:
            json.dump(json_data, f, indent=4)


class LinkData(Dataset):
    def __init__(self, root, mode='train', minLen= HYPERPARAMS["model_minLen"], inputLen=HYPERPARAMS["model_inputLen"]):
        """
        :param minLen: only consider GT trajectories whose length >= minLen
        :param inputLen: Length of the trajectory input of the network
        """
        self.minLen = minLen
        self.inputLen = inputLen
        if root:
            assert mode in ('train', 'val')
            self.root = root
            self.mode = mode
            self.id2info = self.initialize()
            self.ids = list(self.id2info.keys())

    def initialize(self):
        id2info = dict()
        for seqid, seq in enumerate(SEQ['train'], start=1):
            path_gt = join(self.root, '{}/gt/gt_{}_half.txt'.format(seq, self.mode))
            # print(f"[DEBUG] Looking for: {os.path.abspath(path_gt)}")

            gts = np.loadtxt(path_gt, delimiter=',')
            # print(f"[DEBUG] Loaded {len(gts)} boxes from {path_gt}")

            # gts = gts[(gts[:, 6] == 1) * (gts[:, 7] == 1)]  # Only pedestrians are considered. for paper training 

            ids = set(gts[:, 1]) # set des trajectoires 
            for objid in ids:
                id_ = objid + seqid * 1e5
                track = gts[gts[:, 1] == objid]
                fxywh = [[t[0], t[2], t[3], t[4], t[5]] for t in track]
                if len(fxywh) >= self.minLen:
                    id2info[id_] = np.array(fxywh)
        print(f"[DEBUG] Found {len(id2info)} valid tracks after filtering")
        # # to study effect of minLen on number of valid traj 
        # out_dir = join("results/train_AFLink")
        # os.makedirs(out_dir, exist_ok=True)
        # out_path = join(out_dir, "number_of_traj_vs_minLen.txt" )
        # with open(out_path, "a") as f:
        #     f.write(f"{self.minLen},{len(id2info)}\n")
        return id2info

    def fill_or_cut(self, x, former: bool):
        """
        :param x: input
        :param former: True means the trajectory segment is the former one when connecting
        """
        lengthX, widthX = x.shape
        if lengthX >= self.inputLen:
            if former:
                x = x[-self.inputLen:]
            else:
                x = x[:self.inputLen]
        else:
            zeros = np.zeros((self.inputLen - lengthX, widthX))
            if former:
                x = np.concatenate((zeros, x), axis=0)
            else:
                x = np.concatenate((x, zeros), axis=0)
        return x

    def transform(self, x1, x2):
        # fill or cut
        x1 = self.fill_or_cut(x1, True)
        x2 = self.fill_or_cut(x2, False)
        # min-max normalization
        min_ = np.concatenate((x1, x2), axis=0).min(axis=0)
        max_ = np.concatenate((x1, x2), axis=0).max(axis=0)
        subtractor = (max_ + min_) / 2
        divisor = (max_ - min_) / 2 + 1e-5
        x1 = (x1 - subtractor) / divisor
        x2 = (x2 - subtractor) / divisor
        # numpy to torch
        x1 = torch.tensor(x1, dtype=torch.float)
        x2 = torch.tensor(x2, dtype=torch.float)
        # unsqueeze channel=1
        x1 = x1.unsqueeze(dim=0)
        x2 = x2.unsqueeze(dim=0)
        return x1, x2

    def __getitem__(self, item):
        info = self.id2info[self.ids[item]]
        numFrames = info.shape[0]
        if self.mode == 'train':
            idxCut = randint(self.minLen//3, numFrames - self.minLen//3)  # Random cutting point
            # Pair of samples
            info1 = info[:idxCut + int(normalvariate(-5, 3))]  # Add random offset to the index
            info2 = info[idxCut + int(normalvariate(5, 3)):]   # Add random offset to the index
            # Temporal perturbation
            info2_t = info2.copy()
            info2_t[:, 0] += (-1) ** randint(1, 2) * randint(30, 100)
            # Spatial perturbation
            info2_s = info2.copy()
            info2_s[:, 1] += (-1) ** randint(1, 2) * randint(100, 500)
            info2_s[:, 2] += (-1) ** randint(1, 2) * randint(100, 500)
        else:
            idxCut = numFrames // 2
            # Pair of samples
            info1 = info[:idxCut]
            info2 = info[idxCut:]
            # Temporal perturbation
            info2_t = info2.copy()
            info2_t[:, 0] += (-1) ** idxCut * 50
            # Spatial perturbation
            info2_s = info2.copy()
            info2_s[:, 1] += (-1) ** idxCut * 300
            info2_s[:, 2] += (-1) ** idxCut * 300
        # Return positive and negative sample pairs
        return self.transform(info1, info2), \
               self.transform(info2, info1), \
               self.transform(info1, info2_t), \
               self.transform(info1, info2_s), \
               (1, 0, 0, 0)

    def __len__(self):
        return len(self.ids)