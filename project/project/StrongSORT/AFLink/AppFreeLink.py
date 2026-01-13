"""
@Author: Du Yunhao
@Filename: AFLink.py
@Contact: dyh_bupt@163.com
@Time: 2021/12/28 19:55
@Description: Appearance-Free Post Link
"""

import os
import glob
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

from project.utils import * 

INFINITY = 1e5


class AFLink:
    def __init__(self, path_in, path_out, path_out_mapping,  model, dataset, thrT: tuple, thrS: int, thrP: float, ):
        self.thrP = thrP          # prediction threshold
        self.thrT = thrT          # temporal threshold
        self.thrS = thrS          # spatial threshold
        self.model = model        # prediction model
        self.dataset = dataset    # dataset class
        self.path_out = path_out  # path to save results
        self.path_out_mapping = path_out_mapping # path to save asssociation made by AFLink 
        self.track = np.loadtxt(path_in, delimiter=',')
        # self.model.cuda() # for GPU
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        else:
            self.model = self.model.cpu()
        self.model.eval()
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
        cost_matrix = np.ones((num, num)) * INFINITY  # cost matrix

        # Compute cost matrix
        for i, id_i in enumerate(ids):      # previous trajectory
            for j, id_j in enumerate(ids):  # next trajectory
                if id_i == id_j:
                    continue   # prevent self-linking
                info_i, info_j = id2info[id_i], id2info[id_j]
                fi, bi = info_i[-1][0], info_i[-1][1:3]
                fj, bj = info_j[0][0], info_j[0][1:3]
                if not self.thrT[0] <= fj - fi < self.thrT[1]:
                    continue
                if self.thrS < fn_l2(bi[0] - bj[0], bi[1] - bj[1]):
                    continue
                cost = self.predict(info_i, info_j)
                if cost <= self.thrP:
                    cost_matrix[i, j] = cost
                vi = estimate_velocity(info_i, K=5)
                if vi is None:
                    continue
                dt = fj - fi
                dx = bj - bi
                # forward motion (half-space constraint)
                if np.dot(dx, vi) >= 0:
                    continue


        # Optimal bipartite matching
        id2id = dict()  # temporary matching results
        ID2ID = dict()  # final matching results
        cost_matrix, ids_row, ids_col = self.compression(cost_matrix, ids)
        indices = linear_sum_assignment(cost_matrix)
        for i, j in zip(indices[0], indices[1]):
            if cost_matrix[i, j] < self.thrP:
                id2id[ids_row[i]] = ids_col[j]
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
            # fmt='%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d' # PAPER VERSION
            fmt='%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%d' # to add class
        )

        # Store id2id and class information in a json file
        json_data = {
            "mapping": {str(k): [v] for k, v in id2id.items()},  
        }


        # Write to file
        with open(self.path_out_mapping, "w") as f:
            json.dump(json_data, f, indent=4)


if __name__ == '__main__':
    print(datetime.now())
    # dir_in = '/data/dyh/results/StrongSORT/TEST/MOT20_StrongSORT'
    dir_in = '/data/dyh/results/StrongSORT/ABLATION/CenterTrack'
    dir_out = dir_in + '_tmp'
    # dir_out = '/data/dyh/results/StrongSORT/ABLATION/CenterTrack_AFLink'
    if not exists(dir_out):
        os.mkdir(dir_out)
    model = PostLinker()
    model.load_state_dict(torch.load(join(cfg.model_savedir, 'newmodel_epoch20.pth')))
    dataset = LinkData(cfg.root_train, 'train')
    for path_in in sorted(glob.glob(dir_in + '/*.txt')):
        print(f'processing the file {path_in}')
        linker = AFLink(
            path_in=path_in,
            path_out=path_in.replace(dir_in, dir_out),
            model=model,
            dataset=dataset,
            thrT=(-10, 30),  # temporal threshold (0,30) or (-10,30)
            thrS=75,         # spatial threshold
            thrP=0.10,       # prediction threshold (0.05 or 0.10)
        )
        linker.link()
    print(datetime.now())
    eval(dir_out, flag=0)
