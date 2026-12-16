from tabm import TabM
from torch import nn


def network(kind, d, drop):
    if kind == "TabM":
        return TabM.make(n_num_features=d, d_out=1, k=8, n_blocks=2, d_block=128, dropout=drop)
    if kind == "MLP":
        return nn.Sequential(
            nn.Linear(d, 128),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(128, 1),
        )
    if kind == "Linear":
        return nn.Sequential(nn.Dropout(drop), nn.Linear(d, 1))
    raise ValueError(kind)


def probability(z):
    return z.reshape(len(z), -1).sigmoid().mean(1)
