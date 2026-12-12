"""Learned candidate gate shared by training and inference."""

import numpy as np
import torch
from torch import nn


class Head(nn.Module):
    def __init__(self, width=11):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 24), nn.ReLU(),
                                    nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1))

    def forward(self, values):
        return self.layers(values).squeeze(-1)


def load(path):
    payload = torch.load(path, map_location="cpu")
    model = Head(int(payload["mean"].shape[0]))
    model.load_state_dict(payload["state"])
    model.eval()
    return {"model": model, "mean": payload["mean"], "std": payload["std"]}


def probability(payload, vector):
    with torch.no_grad():
        value = (torch.tensor(vector, dtype=torch.float32) - payload["mean"]) / payload["std"]
        return float(torch.sigmoid(payload["model"](value)))
