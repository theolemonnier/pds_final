from tqdm import tqdm
import warnings
from os.path import join
warnings.filterwarnings("ignore")
from project.StrongSORT.opts import opt
# from .opts import opt
from project.StrongSORT.deep_sort_app import run
from project.StrongSORT.AFLink.AppFreeLink import *

from project.config import MOT_FORMAT_DIR, DETECTIONS_DIR, SEQUENCES_DICT, TRAJ_DIR, bad_train_seq_for_kalman, bad_test_seq_for_kalman

def create_trajectories(sequences, dir_dataset, dir_detections, split): 
    """
    sequences: sequence names (after filtering)
    dir_dataset: direction to mot_format folder
    dir_detection: direction to detection folder
    split: train or test 
    """

    for i, seq in enumerate(tqdm(sequences), start=1):
        # print('processing the {}th video {}...'.format(i, seq))
        save_dir = join(TRAJ_DIR, split)
        os.makedirs(save_dir, exist_ok=True)
        path_save = join(save_dir, seq + '.txt')

        # some sequences makes the tracking algorithm crashes, this snippet prevent this, further improvement should solve this problem 
        if split == "train": 
            bad_seq_for_kalman = bad_train_seq_for_kalman
        elif split == "test": 
            bad_seq_for_kalman = bad_test_seq_for_kalman

        if seq not in bad_seq_for_kalman:

            run(
                sequence_dir=join(dir_dataset, seq),
                detection_file=join(dir_detections, seq + '.npy'),
                output_file=path_save, 
                min_confidence=opt.min_confidence,
                nms_max_overlap=opt.nms_max_overlap,
                min_detection_height=opt.min_detection_height,
                max_cosine_distance=opt.max_cosine_distance,
                nn_budget=opt.nn_budget,
                display=False
            ) ## Run Multi-target tracker on a perticular sequence 


if __name__ == '__main__':

    # create trajectories for training set 
    dir_dataset_train = join(MOT_FORMAT_DIR, "train")
    dir_dets_train = join(DETECTIONS_DIR, "train")
    train_sequences = SEQUENCES_DICT["train"]
    create_trajectories(sequences=train_sequences, dir_dataset=dir_dataset_train, dir_detections=dir_dets_train, split="train")

    # create trajectories for test set 
    dir_dataset_test = join(MOT_FORMAT_DIR, "test")
    dir_dets_test = join(DETECTIONS_DIR, "test")
    test_sequences = SEQUENCES_DICT["test"]
    create_trajectories(sequences=test_sequences, dir_dataset=dir_dataset_test, dir_detections=dir_dets_test, split="test")






    
 



