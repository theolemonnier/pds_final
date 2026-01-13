import os
from os.path import join, exists
from tqdm.notebook import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from project.config import HYPERPARAMS, ROOT_TRAIN, MODELS_DIR
from scripts.train_AFLink import eval_model 

results_path = join(MODELS_DIR, "results.csv")
df = pd.read_csv(results_path)
print(df.head())

x = df["recall"].tolist()
y = df["precision"].tolist()

# params = HYPERPARAMS # just use evaluation batch and num_workers, dont care about the rest 
# model_path = join(MODELS_DIR, "AFLink_downloaded.pth")
# f1, precision, recall = eval_model(model_path=model_path, params=params)
downloaded_f1, downloaded_precision, downloaded_recall = (0.55, 0.68, 0.56) # values returned by dowloaded evaluation


# best models for each 
idx_best_recall = np.argmax(x)
idx_best_precision = np.argmax(y)
best_precision_model = (x[idx_best_precision], y[idx_best_precision], df["name"].tolist()[idx_best_precision])
best_recall_model = (x[idx_best_recall], y[idx_best_recall], df["name"].tolist()[idx_best_recall])

print(f"best precision model: {best_precision_model}")
print(f"best recall model: {best_recall_model}")

# from graph, want to take second best

plt.scatter(x, y, color="grey", label="candidate model")
plt.scatter(
    best_recall_model[0],
    best_recall_model[1],
    label="selected model",
    color="black",
    marker = "s", 
    s=100, 
)
plt.scatter(
    downloaded_recall,
    downloaded_precision,
    label="downloaded model",
    color="grey",
    marker = "^", 
    s=100, 
)


plt.title("Precision vs Recall Tradeoff for Different Models")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.axis("equal")        # same scale on x and y
plt.xlim(0, 1)           # optional but recommended
plt.ylim(0, 1)

plt.legend(loc="lower left")
plt.savefig("figures/hyperparams.png")
plt.show()