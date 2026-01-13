# imports 
import os
import torch
from torch import nn
from torch.optim import Adam
from datetime import datetime
from os.path import join, exists
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from project.config import ROOT_TRAIN, MODELS_DIR, GRID_SEARCH_PARAMS
from project.StrongSORT.AFLink.model import PostLinker
from project.StrongSORT.AFLink.dataset import LinkData

import numpy as np
from tqdm.notebook import tqdm

import pandas as pd

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # choose between cpu or gpu 
torch.autograd.set_detect_anomaly(True) # usefull print if gradient collpase or explode 

# training 
def train(save: bool, params):
    model = PostLinker() # Neural Net, outputs logits for yes or no 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # choose between cpu or gpu 
    model.to(device) # all parameters, buffers, layers, and the whole architecture transfered to CPU RAM or GPU memory if available 
    torch.autograd.set_detect_anomaly(True) # usefull print if gradient collpase or explode 

    # def des hyperparamètres 
    train_batch = params["train_batch"]
    train_epoch = params["train_epoch"]
    train_lr = params["train_lr"]
    train_warm = params["train_warm"]
    train_decay = params["train_decay"]
    num_workers = params["num_workers"]
    val_batch = params["val_batch"]
    model_minLen = params["model_minLen"]
    model_inputLen = params["model_inputLen"]


    model.train() # training mode, update BN, dropout, etc... 

    dataset = LinkData(ROOT_TRAIN, 'train', minLen=model_minLen, inputLen=model_inputLen) 

    dataloader = DataLoader(
        dataset=dataset,
        batch_size= train_batch,
        shuffle=True,
        num_workers= num_workers,
        drop_last=True
    )

    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(),train_lr, weight_decay=train_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=train_epoch, eta_min=1e-5)
    # validate(model, loss_fn)
    print('======================= Start Training =======================')
    loss_history = []
    for epoch in tqdm(range(train_epoch)):
        # print('epoch: %d with lr=%.0e' % (epoch, optimizer.param_groups[0]['lr']))
        loss_sum = 0
        for i, (pair1, pair2, pair3, pair4, label) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{train_epoch}", leave=False)):
            optimizer.zero_grad()
            # pairs_1 = torch.cat((pair1[0], pair2[0], pair3[0], pair4[0]), dim=0).cuda()
            # pairs_2 = torch.cat((pair1[1], pair2[1], pair3[1], pair4[1]), dim=0).cuda()
            # label = torch.cat(label, dim=0).cuda()
            pairs_1 = torch.cat((pair1[0], pair2[0], pair3[0], pair4[0]), dim=0).to(device)
            pairs_2 = torch.cat((pair1[1], pair2[1], pair3[1], pair4[1]), dim=0).to(device)
            label = torch.cat(label, dim=0).to(device)
            output = model(pairs_1, pairs_2)
            loss = loss_fn(output, label)
            loss_sum += loss.item()
            loss.backward()
            optimizer.step()
        scheduler.step()
        print('  loss_train: {:.2f}'.format(loss_sum / len(dataloader)))
        epoch_loss = loss_sum / len(dataloader)
        loss_history.append(epoch_loss)
        # validate(model)
    if save:
        if not exists(MODELS_DIR): os.mkdir(MODELS_DIR)
        filename = (
            f"model_e{epoch+1}"
            f"_bs{train_batch}"
            f"_lr{train_lr}"
            f"_warm{train_warm}"
            f"_decay{train_decay}"
            f"_workers{num_workers}"
            f"_valbs{val_batch}"
            f"_minL{model_minLen}"
            f"_inL{model_inputLen}"
        )
        save_dir = join(MODELS_DIR, filename)
        os.makedirs(save_dir, exist_ok=True)
        save_path = join(save_dir, "model.pth")
        torch.save(model.state_dict(), save_path)
        loss_path = join(save_dir, "loss.npy")
        np.save(loss_path, np.array(loss_history))

    return model

def run_once(params): 
    print(datetime.now())
    train(save=True, params=params)
    print(datetime.now())

def run_grid_search(params): 
    param = params.copy()
    for train_batch in params["train_batch"]: 
        for train_lr in params["train_lr"]: 
            for train_decay in params["train_decay"]: 
                for model_inputLen in params["model_inputLen"]:
                    param["train_batch"] = train_batch
                    param["train_lr"] = train_lr
                    param["train_decay"] = train_decay
                    param["model_inputLen"] = model_inputLen
                    print(datetime.now())
                    print(f"param:{param.items()}")
                    train(save=True, params=param)
                    print(datetime.now())

# evaluation
def validate(model, params):

    # def des hyperparamètres 
    num_workers = params["num_workers"]
    val_batch = params["val_batch"]

    model.eval()
    dataset = LinkData(ROOT_TRAIN, 'val')
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=val_batch,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )
    labels = list()
    outputs = list()
    for i, (pair1, pair2, pair3, pair4, label) in enumerate(dataloader):
        # pairs_1 = torch.cat((pair1[0], pair2[0], pair3[0], pair4[0]), dim=0).cuda()
        # pairs_2 = torch.cat((pair1[1], pair2[1], pair3[1], pair4[1]), dim=0).cuda()
        # label = torch.cat(label, dim=0).cuda()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        pairs_1 = torch.cat((pair1[0], pair2[0], pair3[0], pair4[0]), dim=0).to(device)
        pairs_2 = torch.cat((pair1[1], pair2[1], pair3[1], pair4[1]), dim=0).to(device)
        label = torch.cat(label, dim=0).to(device)
        output = model(pairs_1, pairs_2)
        labels.extend(label.tolist())
        outputs.extend(output.tolist())
    outputs = [0 if x[0] > x[1] else 1 for x in outputs]
    precision = precision_score(labels, outputs, average='macro', zero_division=0)
    recall = recall_score(labels, outputs, average='macro', zero_division=0)
    f1 = f1_score(labels, outputs, average='macro', zero_division=0)
    confusion = confusion_matrix(labels, outputs)
    print('  f1/p/r: {:.2f}/{:.2f}/{:.2f}'.format(f1, precision, recall))
    print('  ConfMat: ', confusion.tolist())
    model.train()
    return f1, precision, recall

def eval_model(model_path, params): 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PostLinker().to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()  # inference mode
    f1, precision, recall = validate(model, params)

    return f1, precision, recall 

def eval_all_models(params): 
    param = params.copy()
    results = []

    for train_batch in params["train_batch"]: 
        for train_lr in params["train_lr"]: 
            for train_decay in params["train_decay"]: 
                for model_inputLen in params["model_inputLen"]:
                    
                    param["train_batch"] = train_batch
                    param["train_lr"] = train_lr
                    param["train_decay"] = train_decay
                    param["model_inputLen"] = model_inputLen

                    model_name = (
                        f"model_e{params['train_epoch']}"
                        f"_bs{train_batch}"
                        f"_lr{train_lr}"
                        f"_warm{params['train_warm']}"
                        f"_decay{train_decay}"
                        f"_workers{params['num_workers']}"
                        f"_valbs{params['val_batch']}"
                        f"_minL{params['model_minLen']}"
                        f"_inL{model_inputLen}"
                    )
                    print(f"model_name is :{model_name}")
                    model_dir = join(MODELS_DIR, model_name)
                    print(f"looking for model dir: {model_dir}")
                    if exists(model_dir): 
                        model_path = join(model_dir, "model.pth")
                        loss_path = join(model_dir, "loss.npy")
                        loss = np.load(loss_path)
                        f1, precision, recall = eval_model(model_path, params)
                        result = {
                            "params": param.copy(), 
                            "f1": f1,
                            "precision": precision,
                            "recall": recall,
                            "loss": loss[-1], 
                            "name": model_name
                        }
                        results.append(result)
    results_path = join(MODELS_DIR, "results.csv")
    df = pd.DataFrame(results)
    df.to_csv(results_path)


if __name__ == "__main__": 

    print("Grid search params are: ", GRID_SEARCH_PARAMS)
    run_grid_search(params=GRID_SEARCH_PARAMS)

    eval_all_models(params=GRID_SEARCH_PARAMS)