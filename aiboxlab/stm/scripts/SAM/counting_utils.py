import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os

def gen_counting_label(labels, channel, tag):
    b, t = labels.size()
    counting_labels = torch.zeros((b, channel))
    if tag:
        # ignore = [0, 1, 107, 108, 109, 110]
        # ignore = [0, 1, 7, 8, 20] #base hibrida
        # ignore = [0, 1, 18] #hme7k
        # ignore = [0] #hme7k_new
        ignore = [0, 5, 6] #base hibrida novo
    else:
        ignore = []
    for i in range(b):
        for j in range(t):
            k = labels[i][j]
            if k in ignore:
                continue
            else:
                counting_labels[i][k] += 1
    return counting_labels.detach()
