# create trainval for GT for AFLink 

import numpy as np
import os
from glob import glob
from os.path import join 
from project.config import TRAJ_DIR, GT_FOR_AFLINK_DIR, MOT_FORMAT_DIR, DETECTIONS_DIR, SEQUENCES_DICT, bad_train_seq_for_kalman
from tqdm import tqdm

def save_array_as_txt(out_path, data): 
    with open(out_path, "w") as f:
        for row in data:
            # Convert all elements to string
            row_str = ",".join(map(str, row))
            f.write(row_str + "\n")
    # print(f"gt saved at {out_path}")

def create_gt_for_AFLink(seq_name): 
    # save gt dir 
    gt_dir = GT_FOR_AFLINK_DIR

    # save gt path 
    gt_path = join(gt_dir, seq_name, "gt")
    os.makedirs(gt_path, exist_ok=True)
    gt_train_path = join(gt_path, "gt_train_half.txt")
    gt_val_path = join(gt_path, "gt_val_half.txt")

    # traj dir 
    traj_dir= join(TRAJ_DIR, "train")

    # traj_path 
    traj_path = join(traj_dir, seq_name+".txt")

    # load traj file 
    trajectories = np.loadtxt(traj_path, delimiter=",")

    # median frame 
    frames = trajectories[:, 0].astype(int) # all frame indices
    unique_frames = np.unique(frames) # no duplciate 
    mid_frame = unique_frames[len(unique_frames) // 2] # mid frame 

    # construct train and val halves 
    train_half = []
    val_half = []
    for row in trajectories: 
        f = row[0]
        if f <= mid_frame: 
            train_row = [int(el) for el in row[:8] ] # f, track_id, x, y, w, h , confidence, category;  converted as integers
            train_row.append(1) # ajoute une colomne pour la visibilité comme dans le code original, not used in the training 
            train_half.append(train_row)
        elif f > mid_frame: 
            val_row = [int(el) for el in row[:8] ] # f, track_id, x, y, w, h , confidence, category
            val_row.append(1) 
            val_half.append(val_row)

    save_array_as_txt(gt_train_path, train_half)    
    save_array_as_txt(gt_val_path, val_half)

def create_all_gt_for_AFLink(sequences): 

    for seq in tqdm(sequences):
            create_gt_for_AFLink(seq)


if __name__ == "__main__": 
    # train dirs
    dir_dataset_train = join(MOT_FORMAT_DIR, "train")
    dir_dets_train = join(DETECTIONS_DIR, "train")
    train_sequences = SEQUENCES_DICT["train"] 
    sequences = [train_seq for train_seq in train_sequences if train_seq not in bad_train_seq_for_kalman] # get rid of sequences that makes kalman filter bug


    create_all_gt_for_AFLink(sequences)

