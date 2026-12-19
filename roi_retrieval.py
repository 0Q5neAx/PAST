import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import random_split
import argparse
from torchmetrics import Metric, MetricCollection, CohenKappa
from torchmetrics.wrappers.bootstrapping import BootStrapper
from torchmetrics.classification import MulticlassAccuracy, auroc
from torch.nn.functional import one_hot, softmax
import json
import os
from datasets import ROIDataset


def build_retrieval_metric(num_classes):
    metrics = {
        "top1 acc": MulticlassAccuracy(top_k=1, num_classes=int(num_classes), average='macro'),
        "top3 acc": MulticlassAccuracy(top_k=3, num_classes=int(num_classes), average='macro'),
        "top5 acc": MulticlassAccuracy(top_k=5, num_classes=int(num_classes), average='macro'),
    }
    # boot strap wrap
    for k, m in metrics.items():
        print('wrapping:', k)
        metrics[k] = BootStrapper(m, num_bootstraps=1000)

    metrics = MetricCollection(metrics)
    return metrics


if __name__ == '__main__':
    # Setup the argument parser
    parser = argparse.ArgumentParser(description='ROI retrieval')
    parser.add_argument('--dataset_name', type=str, default='CRC-100K')
    parser.add_argument("--extractor", type=str, default="conch", help="Feature extracting model which used")
    parser.add_argument("--generator", type=str, default="diff", help="Generate model which used")
    parser.add_argument('--batch_size', type=int, default=1000)
    parser.add_argument("--global_seed", type=int, default=42)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--img_only", type=bool,default=False)

    args = parser.parse_args()
    if args.img_only:
        args.metric_file_path = f'./result/{args.dataset_name}_retrieval_result_contrast.txt'
    else:
        args.metric_file_path = f'./result/{args.dataset_name}_retrieval_result.txt'


    # Check for GPU availability
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')
    seed = args.global_seed
    print("Device: ", device, " | Seed: ", seed)
    # set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.set_device(device)

    print('loading features')

    # train_meta = pd.read_csv(args.train_mets_path)
    # val_meta = pd.read_csv(args.val_mets_path)
    # train_id = [i.split('\\')[-1][:-4] for i in train_meta['filepath'].tolist()]
    # val_id = [i.split('\\')[-1][:-4] for i in val_meta['filepath'].tolist()]
    # 
    # 
    # train_features=[]
    # for i in train_id:
    #     img_ebd_uni = torch.load(f'./Data/processed_{args.dataset_name}/' + "1spot_uni_ebd/" + i + ".pt")
    #     img_ebd_conch = torch.load(f'./Data/processed_{args.dataset_name}/' + "1spot_conch_ebd/" + i + ".pt")
    #     img_ebd = torch.cat([img_ebd_uni, img_ebd_conch], dim=1)
    #     train_features.append(img_ebd)
    # train_features = torch.cat(train_features,dim=0).to(device)
    # 
    # val_features=[]
    # for i in val_id:
    #     img_ebd_uni = torch.load(f'./Data/processed_{args.dataset_name}/' + "1spot_uni_ebd/" + i + ".pt")
    #     img_ebd_conch = torch.load(f'./Data/processed_{args.dataset_name}/' + "1spot_conch_ebd/" + i + ".pt")
    #     img_ebd = torch.cat([img_ebd_uni, img_ebd_conch], dim=1)
    #     val_features.append(img_ebd)
    # val_features = torch.cat(val_features,dim=0).to(device)
    data_path = f"./Data/processed_{args.dataset_name}/"  # processed data path

    test_lst = list(np.genfromtxt(data_path + f'fold/fold{args.fold}/' + "test_slide.txt", dtype=str))
    all_lst = list(np.genfromtxt(data_path + "all_slide_lst.txt", dtype=str))
    train_idx, test_idx = [], []
    for index, value in enumerate(all_lst):
        if value in test_lst:
            test_idx.append(index)
        else:
            train_idx.append(index)
    if args.img_only:
        all_features = torch.load(data_path + f'{args.extractor}_ebd/1_{args.extractor}.pt')
    else:
        all_features = torch.load(data_path + f'aligned_ebd/{args.fold}_aligned.pt')
    all_labels = pd.read_csv(f'./Data/{args.dataset_name}/labels.txt')
    all_labels = torch.tensor(all_labels['label'].tolist())

    # 根据索引取数据
    train_features = all_features[train_idx]
    train_labels = all_labels[train_idx]
    val_features = all_features[test_idx]
    val_labels = all_labels[test_idx]

    # normlization
    var, mean = torch.var_mean(train_features, dim=0, keepdim=True)
    std = torch.sqrt(var)
    print('Variance shape:', var.shape)
    print('Mean shape:', mean.shape)
    train_features = (train_features - mean) / std
    val_features = (val_features - mean) / std

    num_classes = 9

    print('num of train features:', train_features.size(0))
    print('num of val features:', val_features.size(0))

    # Define a batch size
    batch_size = args.batch_size  # Adjust based on the memory capacity


    def knn_batch(train_features, val_features, k, batch_size):
        num_val = val_features.size(0)
        distances = []
        indices = []
        for i in range(0, num_val, batch_size):
            batch = val_features[i:i + batch_size]
            batch = batch.squeeze()
            train_features = train_features.squeeze()
            # Compute the distances from the batch to all train features
            dist = torch.cdist(batch, train_features)
            # Obtain the k nearest neighbors for the batch
            k_dist, k_idx = torch.topk(dist, k, largest=False, sorted=True)
            distances.append(k_dist)
            indices.append(k_idx)
        return torch.cat(distances), torch.cat(indices)


    print('predicting')

    # Call knn_batch function
    distances, indices = knn_batch(train_features, val_features, num_classes, batch_size)

    metrics = build_retrieval_metric(num_classes=num_classes)

    # eval
    prediciton = []
    target_labels = []

    for i in range(len(val_labels)):
        if i % 100 == 0:
            print('Progress: [{}/{}]'.format(i, len(val_labels)))

        target_label = val_labels[i:i + 1]
        prob = torch.zeros((1, num_classes))
        ratio = 1.0
        for j in indices[i][:num_classes]:
            prob[0, train_labels[j]] += ratio
            ratio -= 0.1
        prob = softmax(prob, dim=-1)
        prediciton.append(prob)
        target_labels.append(target_label)

    prediciton = torch.cat(prediciton, dim=0)
    target_labels = torch.cat(target_labels)

    metrics.update(prediciton, target_labels)

    results_dict = {k: m.compute() for k, m in metrics.items()}
    final_dict = {}
    for knn_name, result in results_dict.items():
        temp_dict = {}
        for k, v in result.items():
            temp_dict[k] = v.item()
        final_dict[knn_name] = temp_dict

    # save result
    prefix = os.path.split(args.metric_file_path)[0]
    if not os.path.exists(prefix):
        os.makedirs(prefix)

    with open(args.metric_file_path, "a") as f:
        f.write("\n")
        for k, v in final_dict.items():
            f.write(json.dumps({k: v}) + "\n")
