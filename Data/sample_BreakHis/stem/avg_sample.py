import os
import torch
import numpy as np
from tqdm import tqdm

torch.manual_seed(42)
for file in tqdm(os.listdir('../diff0')):
    if file.endswith('py'):
        continue
    if os.path.exists('./'+file):
        continue
    try:
        path = f"../diff0/{file}"

        x = torch.load(path)
        num_rep = 20  # number of samples generated for one image patch
        num_selected = 20  # take average of (a subset / all) samples and use it as prediction

        pred = x.squeeze(1)
        random_selected_index = torch.from_numpy(
            np.random.choice(np.arange(num_rep), num_selected, replace=False)).to(pred.device)

        pred_reshaped = pred.view(-1, num_rep, pred.shape[-1])
        pred_selected = pred_reshaped[:, random_selected_index, :]
        pred_avg = pred_selected.mean(dim=1)
        pred_avg = pred_avg  # cell x gene
        torch.save(pred_avg,'./'+file)
    except:
        print(file)
        continue