import os
from os.path import join
import numpy as np

from project.config import TRAJ_DIR, SEQUENCES_DICT, bad_test_seq_for_kalman
from project.config import OCCLUDED_TRAJ_DIR
from tqdm import tqdm
MAX_N_OCCLUSION = 15 

def create_occlusions(
    max_n: int,
    split: str = "test",
    category_col: int = 7,
    category_scale: int = 1_000_000,
):
    """
    Create occluded trajectories by removing a middle time window of length n (0..max_n).
    For each track that exists both before and after the occlusion window, re-ID the 'after'
    segment as: new_id = old_id + category * category_scale. Exept for bus which is offset by 8*1e6 (and not by 0*e6)

    Saves under: OCCLUDED_TRAJ_DIR / f"n={n}" / <seq> / {occluded_traj.txt, associations.txt}

    max_n: maximum occlusion length (inclusive)
    split: "train" or "test"
    category_col: column index containing category (column)
    category_scale: multiplier (default 1e6)
    """
    if max_n < 0:
        raise ValueError("max_n must be >= 0")

    traj_dir = join(TRAJ_DIR, split)
    sequences = [s for s in SEQUENCES_DICT[split] if s not in bad_test_seq_for_kalman]

    for n in tqdm(range(0, max_n + 1)):
        root_out = join(OCCLUDED_TRAJ_DIR, f"n={n}")
        os.makedirs(root_out, exist_ok=True)

        for seq in sequences:
            traj_path = join(traj_dir, f"{seq}.txt")
            traj = np.loadtxt(traj_path, delimiter=",")

            frames = traj[:, 0]
            track_ids = traj[:, 1]

            # middle occlusion window [lost_start, lost_end]
            first_frame = int(np.min(frames))
            last_frame = int(np.max(frames))
            lost_start = (first_frame + last_frame) // 2
            lost_end = lost_start + n

            before = traj.copy()[frames < lost_start]
            after = traj.copy()[frames > lost_end]

            associations = []
            unique_ids = np.unique(track_ids)

            for tid in unique_ids:
                if before.size == 0 or after.size == 0:
                    continue
                if tid not in before[:, 1] or tid not in after[:, 1]:
                    continue

                # category for this track (take first occurrence in AFTER, fallback to BEFORE)
                after_rows = after[after[:, 1] == tid]
                if after_rows.size > 0:
                    cat = int(after_rows[0, category_col])
                else:
                    before_rows = before[before[:, 1] == tid]
                    cat = int(before_rows[0, category_col])
                    
                if cat == 0: # if it is a bus 
                    cat = 8 # otherwise we would mutliply category scale by zero and not change id after occlsuion

                new_id = tid + cat * category_scale
                associations.append((tid, new_id))

                # update IDs in AFTER segment
                after[after[:, 1] == tid, 1] = new_id

            occluded_traj = np.concatenate((before, after), axis=0) if (before.size or after.size) else traj

            save_dir = join(root_out, seq)
            os.makedirs(save_dir, exist_ok=True)

            occluded_path = join(save_dir, "occluded_traj.txt")
            assoc_path = join(save_dir, "associations.txt")

            np.savetxt(occluded_path, occluded_traj, delimiter=",", fmt="%.0f")
            np.savetxt(assoc_path, np.array(associations), delimiter=",", fmt="%.0f")

            # print(f"[n={n}] saved: {occluded_path}")


if __name__ == "__main__": 
    max_n = MAX_N_OCCLUSION
    split = "test" # since we evaluate perf of our model only on testing set, no need to build occlusions for training set 
    
    create_occlusions(max_n=max_n, split=split)
    