import os
import random

import pandas as pd
import numpy as np
import torch
from numpy.core.numeric import ones_like
from torch.utils.data import DataLoader, Dataset, random_split
import torch.nn.functional as F
import argparse
from models.mlp import MLP
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from tqdm import tqdm
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from datasets import WSIDataset, ROIDataset
from models.CLAM import CLAM_SB
from models.fusion import MoEFusion
from models.align_model import AlignModel

# available_slides = np.genfromtxt('./Data/processed_TCGA/available_slide_lst_400.txt', dtype=str)

def find_model(model_name, device=""):
    assert os.path.isfile(model_name), f'Could not find checkpoint at {model_name}'
    if device == "":
        checkpoint = torch.load(model_name, map_location=lambda storage, loc: storage)
    else:
        checkpoint = torch.load(model_name, map_location=device)
    if "ema" in checkpoint:
        checkpoint = checkpoint["ema"]
    return checkpoint


def assemble_fusion_dataset(input_args):
    data_path = f"./Data/processed_{input_args.dataset_name}/"  # processed data path

    # load test slide IDs
    test_lst = list(np.genfromtxt(os.path.join(data_path, f"fold/fold{input_args.fold}/test_slide.txt"), dtype=str))
    all_lst = list(np.genfromtxt(data_path + "all_slide_lst.txt", dtype=str))

    test_idx = [index for index, value in enumerate(all_lst) if value in test_lst]
    print(f'num of test_lst : {len(test_lst)}')

    label_path = f'./Data/{input_args.dataset_name}/labels.txt'

    test_dataset = ROIDataset(test_lst, label_path, test_idx, input_args)

    return test_dataset, input_args


def generate_tumor_pred(args):
    device = args.device
    test_set, args = assemble_fusion_dataset(args)

    test_data = DataLoader(
        test_set,
        batch_size=int(args.global_batch_size),
        pin_memory=True,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    dim_map = {'conch': 512, 'uni': 1024, 'plip': 512, 'gigapath': 1536, 'virchow': 2560, 'virchow2': 2560}
    input_dim_img = dim_map[args.extractor]
    aligned_dim = 512

    aligned_model = AlignModel(
        input_dim_img=input_dim_img,
        input_dim_st=200,
        hidden_dim=aligned_dim,
        dropout=args.dropout
    )
    state_dict = torch.load(args.checkpoint_dir + f'{args.fold}/{args.dataset_name}_align_best.pt')
    aligned_model.load_state_dict(state_dict['model'])
    aligned_model = aligned_model.to(device)
    aligned_model.eval()

    n_classes = test_set.get_n()
    model_dict = {"dropout": 0.5,
                  'n_classes': n_classes,
                  "embed_dim": aligned_dim // 2}
    mil_model = CLAM_SB(**model_dict)
    fusion_model = MoEFusion(
        embed_dim=aligned_dim,
        num_experts=3,
        num_classes=n_classes,
        mil_model=mil_model,
        task=args.task
    )

    ckpt_path = args.checkpoint_dir
    ckpt_path = os.path.join(ckpt_path, f'{args.fold}/{args.dataset_name}_moe_best.pt')
    state_dict = find_model(ckpt_path, device=args.device)
    fusion_model.load_state_dict(state_dict['model'], strict=False)
    fusion_model.to(device)

    fusion_model.eval()

    all_predictions, all_y, all_probs = [], [], []
    with torch.no_grad():
        for batch in test_data:
            img_feat, st_feat, label, patch_labels = batch['img_ebd'], batch['pred_avg'], batch['label'], batch[
                'patch_label']
            img_feat = img_feat.squeeze().to(device, non_blocking=True)
            st_feat = st_feat.squeeze().to(device, non_blocking=True).to(torch.float32)
            label = label.to(device, non_blocking=True)
            patch_labels = patch_labels.squeeze().to(device, non_blocking=True)

            img_feat = torch.nn.functional.normalize(img_feat, p=2, dim=1)
            st_feat = torch.nn.functional.normalize(st_feat, p=2, dim=1)

            z_img = aligned_model.encoding_img(img_feat)
            z_st = aligned_model.encoding_st(st_feat)

            outputs, _, _, _, instance_loss, _ = fusion_model(z_img, z_st, patch_label=patch_labels,
                                                              label=label)  # N x ebd_dim
            logits = outputs['logits']
            label = label.view(-1) if label.dim() > 1 else label

            prob = F.softmax(logits, dim=-1)
            _, prediction = torch.max(logits, -1)

            all_predictions.append(prediction)
            all_y.append(label)
            all_probs.append(prob)
        all_predictions = torch.cat(all_predictions).detach().cpu().numpy()
        all_y = torch.cat(all_y).detach().cpu().numpy()
        all_probs = torch.cat(all_probs).detach().cpu().numpy()

    return all_predictions, all_y, all_probs, args


def draw_auc(y_true, y_scores):
    y_scores = y_scores.squeeze()
    if len(y_scores.shape) == 2:
        y_scores = y_scores[:, 1]
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    roc_auc = auc(fpr, tpr)
    print(f"AUC score: {roc_auc:.4f}")

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()
    return roc_auc


def main(available_gpus: list,
         input_args):
    device = available_gpus[0]
    input_args.device = device
    seed = input_args.global_seed
    print("Device: ", device, " | Seed: ", seed)
    # set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.set_device(device)

    # get tumor prediction
    all_predictions, all_labels, all_probs, args = generate_tumor_pred(input_args)

    # draw auc
    roc_auc = draw_auc(all_labels, all_probs)

    # calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    print(accuracy)
    precision = precision_score(all_labels, all_predictions, average='weighted')
    recall = recall_score(all_labels, all_predictions, average='weighted')
    f1 = f1_score(all_labels, all_predictions, average='weighted')

    with open(f'./result/{args.dataset_name}_{args.task}_result_{args.fold}.csv', 'a') as f:
        f.write(str(accuracy) + ',' + str(precision) + ',' + str(recall) + ',' + str(f1) + ',' + str(roc_auc) + '\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # test slide & gene list
    parser.add_argument("--task", type=str, default="roisubtyping")
    parser.add_argument("--dataset_name", type=str, default="BreakHis", help="Dataset will be used")

    # global parameter
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global_batch_size", type=int, default=128,
                        help="Batch size when sampling. Reduce if GPU memory is limited")
    parser.add_argument("--global_seed", type=int, default=42)
    parser.add_argument("--extractor", type=str, default="conch", help="Feature extracting model which used")
    parser.add_argument("--generator", type=str, default="stem", help="Generate model which used")
    parser.add_argument("--dropout", type=float, default=0.4)

    # parser.add_argument("--save_path", type=str, default="./Data/SingleCell_TCGA/")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoint/", help="Path to save checkpoints")
    parser.add_argument("--data_path", type=str, default="./Data/")

    parser.add_argument("--num_workers", type=int, default=14, help="Number of GPUs to run the job")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fold", type=str)

    input_args = parser.parse_args()

    ## specify GPU id
    available_gpus = ["cuda:0"]
    ## or use all available GPU
    print("Available GPUs: ", available_gpus)

    main(available_gpus, input_args)
