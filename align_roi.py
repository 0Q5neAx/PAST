import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import random
from torch.utils.data import random_split, DataLoader
from datasets import ROIDataset, CollateFnWrapper
from models.mlp import MLP
from models.align_model import AlignModel
from tqdm import tqdm
from models.loss import SupConLoss, CLIPLoss
import matplotlib.pyplot as plt


class Trainer:
    def __init__(
            self,
            model: torch.nn.Module,
            train_data: DataLoader,
            val_data: DataLoader,
            device: int,
            model_args,
    ) -> None:
        self.device = device
        self.train_data = train_data
        self.val_data = val_data
        self.batch_size = model_args.batch_size
        self.args = model_args

        self.model = model.to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=1e-4)
        self.criterion = SupConLoss(model_args.temperature)
        # self.criterion = CLIPLoss()

        self.running_loss = 0
        self.val_loss = 0
        self.best_val_loss = 1e6

        # AMP mixed precision & logging interval
        self.scaler = torch.cuda.amp.GradScaler(enabled=True)
        self.log_interval = 50

        # Top-k accuracy settings
        self.topk_list = [1, 5, 10, 50]
        self.train_topk_correct = {k: 0 for k in self.topk_list}
        self.val_topk_correct = {k: 0 for k in self.topk_list}
        self.train_seen_samples = 0
        self.val_seen_samples = 0

        self.train_loss_history = []
        self.val_loss_history = []
        self.train_topk_history = {k: [] for k in self.topk_list}
        self.val_topk_history = {k: [] for k in self.topk_list}

        # LR Scheduler (warmup + cosine)
        self.global_step = 0
        steps_per_epoch = max(1, len(self.train_data))
        self.total_steps = steps_per_epoch * self.args.total_epochs
        self.warmup_steps = int(self.args.warmup_ratio * self.total_steps)
        min_lr_factor = max(0.0, float(self.args.min_lr) / float(self.args.lr))

        def lr_lambda(current_step: int):
            if self.warmup_steps > 0 and current_step < self.warmup_steps:
                return float(current_step + 1) / float(self.warmup_steps)
            # cosine decay to min_lr
            progress = (current_step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            import math
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return max(min_lr_factor, cosine)

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    @staticmethod
    def _topk_correct(logits: torch.Tensor, labels: torch.Tensor, topk_list):
        with torch.no_grad():
            device = logits.device
            labels = labels.to(device)

            num_queries = logits.size(0)
            num_candidates = logits.size(1)

            max_k_req = max(topk_list)
            max_k = int(min(max_k_req, num_candidates))

            _, topk_indices = torch.topk(logits, k=max_k, dim=1)

            query_labels = labels.view(-1, 1)
            # Assume rows and columns share the same label order; candidate_labels: [N, max_k]
            candidate_labels = labels[topk_indices]

            result = {}
            for k in topk_list:
                kk = int(min(k, max_k))
                topk_lbl = candidate_labels[:, :kk]
                correct_k = topk_lbl.eq(query_labels).any(dim=1).sum()
                result[k] = int(correct_k.item())

            return result

    def _run_train_batch(self, img_ebd, st_ebd, patch_label,label):
        # mixed precision autocast
        with torch.cuda.amp.autocast(enabled=True):
            img_ebd = torch.nn.functional.normalize(img_ebd, p=2, dim=1)
            st_ebd = torch.nn.functional.normalize(st_ebd, p=2, dim=1)

            z_img, z_st = self.model(img_ebd, st_ebd)

            z_img = torch.nn.functional.normalize(z_img, p=2, dim=1)
            z_st = torch.nn.functional.normalize(z_st, p=2, dim=1)

            loss = self.criterion(z_img, z_st, patch_label, label)

            self.running_loss += loss.detach().item()

        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # step scheduler per iteration
        self.scheduler.step()
        self.global_step += 1

        with torch.no_grad():
            labels = patch_label
            sim = torch.matmul(z_img, z_st.T)
            acc1 = self._topk_correct(sim, labels, self.topk_list)  # img->st
            acc2 = self._topk_correct(sim.T, labels, self.topk_list)  # st->img
            for k in self.topk_list:
                self.train_topk_correct[k] += (acc1[k] + acc2[k]) // 2
            self.train_seen_samples += int(labels.size(0))

    def _run_val_batch(self, img_ebd, st_ebd, patch_label, label):
        with torch.no_grad():
            img_ebd = F.normalize(img_ebd, p=2, dim=1)
            st_ebd = F.normalize(st_ebd, p=2, dim=1)

            z_img, z_st = self.model(img_ebd, st_ebd)

            z_img = F.normalize(z_img, p=2, dim=1)
            z_st = F.normalize(z_st, p=2, dim=1)

            loss = self.criterion(z_img, z_st, patch_label, label)
            self.val_loss += loss.item()

            labels = patch_label
            sim = torch.matmul(z_img, z_st.T)
            acc1 = self._topk_correct(sim, labels, self.topk_list)
            acc2 = self._topk_correct(sim.T, labels, self.topk_list)
            for k in self.topk_list:
                self.val_topk_correct[k] += (acc1[k] + acc2[k]) // 2
            self.val_seen_samples += int(labels.size(0))

    def _run_train_epoch(self, epoch):
        b_sz = self.batch_size

        for batch in tqdm(self.train_data, desc=f"[GPU{self.device}] Epoch {epoch + 1} | Batchsize: {b_sz}"):
            img_feat, st_feat = batch['img_ebd'], batch['pred_avg']
            label, patch_label = batch['label'], batch['patch_label']

            img_feat = img_feat.to(self.device, non_blocking=True)
            st_feat = st_feat.to(self.device, non_blocking=True).to(torch.float32)
            patch_label = patch_label.to(self.device, non_blocking=True)
            label = label.to(self.device, non_blocking=True)

            self._run_train_batch(img_feat, st_feat, patch_label=patch_label,label=label)

            del img_feat, st_feat, patch_label

    def _run_val_epoch(self, epoch):
        with torch.no_grad():
            for idx, batch in enumerate(self.val_data):
                img_feat, st_feat = batch['img_ebd'], batch['pred_avg']
                label, patch_label = batch['label'], batch['patch_label']
                img_feat = img_feat.to(self.device, non_blocking=True)
                st_feat = st_feat.to(self.device, non_blocking=True).to(torch.float32)
                patch_label = patch_label.to(self.device, non_blocking=True)
                label = label.to(self.device, non_blocking=True)

                self._run_val_batch(img_feat, st_feat, patch_label=patch_label,label=label)

                del img_feat, st_feat, patch_label, label

    def _save_checkpoint(self,fold, latest=False):
        checkpoint = {
            "model": self.model.state_dict(),
            "opt": self.optimizer.state_dict()
        }
        if not os.path.exists(f"{self.args.checkpoint_dir}/{fold}/"):
            os.mkdir(f"{self.args.checkpoint_dir}/{fold}/")
        if latest:
            checkpoint_path = f"{self.args.checkpoint_dir}/{fold}/{self.args.dataset_name}_align_latest.pt"
        else:
            checkpoint_path = f"{self.args.checkpoint_dir}/{fold}/{self.args.dataset_name}_align_best.pt"

        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

    def train(self, max_epochs: int):
        best_epoch = 0
        for epoch in range(max_epochs):
            self.model.train()
            # reset epoch metrics
            self.train_topk_correct = {k: 0 for k in self.topk_list}
            self.train_seen_samples = 0
            self._run_train_epoch(epoch)
            # record train information
            avg_running_loss = torch.tensor(self.running_loss / len(self.train_data))
            avg_running_loss = avg_running_loss.item()
            self.train_loss_history.append(avg_running_loss)

            train_acc_values = {}
            for k in self.topk_list:
                acc = 100.0 * self.train_topk_correct[k] / max(1, self.train_seen_samples)
                self.train_topk_history[k].append(acc)
                train_acc_values[k] = acc

            train_topk_str = " ".join([
                f"Train@{k}:{train_acc_values[k]:.2f}%"
                for k in self.topk_list
            ])
            print(f"Epoch={epoch + 1:04d} | Training Loss: {avg_running_loss:.5f} | {train_topk_str}")
            self.running_loss = 0

            self.model.eval()
            self.val_topk_correct = {k: 0 for k in self.topk_list}
            self.val_seen_samples = 0
            self._run_val_epoch(epoch)
            # record val information
            avg_val_loss = torch.tensor(self.val_loss / len(self.val_data))
            avg_val_loss = avg_val_loss.item()
            self.val_loss_history.append(avg_val_loss)

            val_acc_values = {}
            for k in self.topk_list:
                acc = 100.0 * self.val_topk_correct[k] / max(1, self.val_seen_samples)
                self.val_topk_history[k].append(acc)
                val_acc_values[k] = acc

            val_topk_str = " ".join([
                f"Val@{k}:{val_acc_values[k]:.2f}%"
                for k in self.topk_list
            ])
            print(f"Epoch={epoch + 1:04d} | val Loss: {avg_val_loss:.5f} | {val_topk_str}")
            self.val_loss = 0

            self._save_checkpoint(input_args.fold,latest=True)
            if avg_val_loss < self.best_val_loss:
                best_epoch = 0
                self.best_val_loss = avg_val_loss
                self._save_checkpoint(input_args.fold)
                print("Saved new best model!")

            best_epoch += 1
            # Early stopping to prevent overfitting when validation loss stops improving
            if best_epoch >= 50:
                break

        # self._plot_metrics()
        exit()

    def _plot_metrics(self):
        """Plot and save training/validation loss and top-k accuracy curves."""
        result_dir = './result'
        os.makedirs(result_dir, exist_ok=True)

        epochs = range(1, len(self.train_loss_history) + 1)

        plt.figure(figsize=(15, 6))

        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_loss_history, 'bo-', label='Training Loss')
        plt.plot(epochs, self.val_loss_history, 'ro-', label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        for i, k in enumerate(self.topk_list):
            plt.plot(epochs, self.train_topk_history[k], linestyle='-', marker='o', color=f'C{i}',
                     label=f'Train Top-{k} Acc')
            plt.plot(epochs, self.val_topk_history[k], linestyle='--', marker='x', color=f'C{i}',
                     label=f'Val Top-{k} Acc')

        plt.title('Training and Validation Top-k Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        save_path = os.path.join(result_dir, f"{self.args.dataset_name}_training_metrics.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Metrics plot saved to {save_path}")


def assemble_dataset(input_args):
    data_path = f"./Data/processed_{input_args.dataset_name}/"  # processed data path

    # load training slide IDs
    train_lst = list(np.genfromtxt(data_path + f"fold/fold{input_args.fold}/train_slide.txt", dtype=str))
    val_lst = list(np.genfromtxt(data_path + f"fold/fold{input_args.fold}/val_slide.txt", dtype=str))
    all_lst = list(np.genfromtxt(data_path + "all_slide_lst.txt", dtype=str))

    train_idx = [index for index, value in enumerate(all_lst) if value in train_lst]
    val_idx = [index for index, value in enumerate(all_lst) if value in val_lst]

    label_path=f'./Data/{input_args.dataset_name}/labels.txt'

    train_dataset = ROIDataset(train_lst, label_path, train_idx, input_args)
    val_dataset = ROIDataset(val_lst, label_path, val_idx, input_args)

    return train_dataset, val_dataset, input_args


def load_train_objs(args):
    train_set, val_set, args = assemble_dataset(args)

    dim_map = {'conch': 512, 'uni': 1024, 'plip': 512, 'gigapath': 1536, 'virchow': 2560, 'virchow2': 2560}
    align_model = AlignModel(
        input_dim_img=dim_map[args.extractor],
        input_dim_st=200,
        hidden_dim=512,
        dropout=args.dropout
    )

    print(f"Train dataset contains {len(train_set)} images ({args.data_path})")
    return (train_set, val_set), align_model, args


def main(available_gpus: list, input_args):
    device = available_gpus[0]
    seed = input_args.global_seed
    print("Device: ", device, " | Seed: ", seed)
    # set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.set_device(device)

    dataset, model, args = load_train_objs(input_args)
    train_dataset, val_dataset = dataset
    print(f"Dataset, model, and args finished loading.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=input_args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=input_args.num_workers,
        persistent_workers=True if input_args.num_workers and input_args.num_workers > 0 else False,
        prefetch_factor=2 if input_args.num_workers and input_args.num_workers > 0 else None
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=input_args.batch_size * 2,
        shuffle=False,
        pin_memory=True,
        num_workers=max(1, input_args.num_workers // 2) if hasattr(input_args, 'num_workers') else 1,
        persistent_workers=True if hasattr(input_args, 'num_workers') and input_args.num_workers > 0 else False,
        prefetch_factor=2 if hasattr(input_args, 'num_workers') and input_args.num_workers > 0 else None
    )
    print(f"Dataloader finished loading.")

    trainer = Trainer(
        model=model,
        train_data=train_loader,
        val_data=val_loader,
        device=int(device.split(":")[-1]),
        model_args=args)
    print(f"Trainer finished loading.")

    print(f"Starting...")
    trainer.train(args.total_epochs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="./Data/", help="Dataset path")
    parser.add_argument("--dataset_name", type=str, default="BreakHis", help="Dataset will be used")
    parser.add_argument("--extractor", type=str, default="conch", help="Feature extracting model which used")
    parser.add_argument("--generator", type=str, default="stem", help="Generate model which used")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--global_seed", type=int, default=42)
    parser.add_argument('--dropout', type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--total_epochs", type=int, default=400)
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoint", help="Path to save checkpoints")
    parser.add_argument("--temperature", type=float, default=0.07, help="Temperature for SupConLoss")
    parser.add_argument("--fold", type=int)

    input_args = parser.parse_args()

    ## specify GPU id
    available_gpus = ["cuda:0"]
    ## or use all available GPU
    print("Available GPUs: ", available_gpus)
    torch.backends.cudnn.benchmark = True
    main(available_gpus, input_args)
