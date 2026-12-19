import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import random
import os
import matplotlib.pyplot as plt
from torch.utils.data import random_split, DataLoader
from tqdm import tqdm
from models.align_model import AlignModel
from models.fusion import MoEFusion
from models.mlp import MLP
from models.mil import ABMIL
from models.CLAM import CLAM_SB
from datasets import ROIDataset


class Trainer:
    def __init__(
            self,
            aligned_model: torch.nn.Module,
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

        self.aligned_model = aligned_model.to(device)
        self.aligned_model.eval()
        self.model = model.to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=1e-4)
        if model_args.task in ['subtyping', 'roisubtyping']:
            self.criterion = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError

        self.running_loss = 0
        self.running_acc = 0
        self.val_loss = 0
        self.val_acc = 0
        self.best_val_loss = 1e6

        self.train_loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []

        self.log_interval = 50
        self.grad_accumulation_steps = 16

    def _run_train_batch(self, img_ebd, st_ebd, label, patch_labels, idx):
        # logits, _, _, _, _ = self.model(img_ebd, st_ebd)  # N x ebd_dim
        output, _, _, _, instance_loss, _ = self.model(img_ebd, st_ebd, patch_label=patch_labels,
                                                       label=label)  # N x ebd_dim
        logits = output['logits']
        label = label.view(-1) if label.dim() > 1 else label

        bag_loss = self.criterion(logits, label.long())
        loss = 0.7 * bag_loss + 0.3 * instance_loss

        preds = torch.argmax(logits, dim=1)
        acc = (preds == label.long()).float().mean()
        self.running_acc += acc.item()

        # Normalize loss for gradient accumulation
        loss = loss / self.grad_accumulation_steps

        self.running_loss += loss.detach().item() * self.grad_accumulation_steps
        #--------进行loss计算--------

        loss.backward()

        # Gradient accumulation: only update every grad_accumulation_steps
        if (idx + 1) % self.grad_accumulation_steps == 0:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

    def _run_val_batch(self, img_ebd, st_ebd, label, patch_labels):
        # logits, _, _, _, _ = self.model(img_ebd, st_ebd)
        output, _, _, _, instance_loss, _ = self.model(img_ebd, st_ebd, patch_label=patch_labels, label=label)
        logits = output['logits']
        # --------进行loss计算--------
        if label.dim() > 1:
            label = label.view(-1)
        else:
            label = label

        bag_loss = self.criterion(logits, label.long())
        loss = 0.7 * bag_loss + 0.3 * instance_loss
        self.val_loss += loss.item()

        preds = torch.argmax(logits, dim=1)
        acc = (preds == label.long()).float().mean()
        self.val_acc += acc.item()
        # --------进行loss计算--------

    def _run_train_epoch(self, epoch):
        b_sz = self.batch_size

        for idx, batch in enumerate(
                tqdm(self.train_data, desc=f"[GPU{self.device}] Epoch {epoch + 1} | Batchsize: {b_sz}")):
            img_feat, st_feat, label, patch_labels = batch['img_ebd'], batch['pred_avg'], batch['label'], batch[
                'patch_label']
            img_feat = img_feat.squeeze().to(self.device, non_blocking=True)
            st_feat = st_feat.squeeze().to(self.device, non_blocking=True).to(torch.float32)
            label = label.to(self.device, non_blocking=True)
            patch_labels = patch_labels.squeeze().to(self.device, non_blocking=True)

            img_feat = torch.nn.functional.normalize(img_feat, p=2, dim=1)
            st_feat = torch.nn.functional.normalize(st_feat, p=2, dim=1)
            
            with torch.no_grad():
                img_feat = self.aligned_model.encoding_img(img_feat)
                st_feat = self.aligned_model.encoding_st(st_feat)

            self._run_train_batch(img_feat, st_feat, label, patch_labels, idx)

    def _run_val_epoch(self, epoch):
        with torch.no_grad():
            for idx, batch in enumerate(self.val_data):
                img_feat, st_feat, label, patch_labels = batch['img_ebd'], batch['pred_avg'], batch['label'], batch[
                    'patch_label']
                img_feat = img_feat.squeeze().to(self.device, non_blocking=True)
                st_feat = st_feat.squeeze().to(self.device, non_blocking=True).to(torch.float32)
                label = label.to(self.device, non_blocking=True)
                patch_labels = patch_labels.squeeze().to(self.device, non_blocking=True)

                img_feat = torch.nn.functional.normalize(img_feat, p=2, dim=1)
                st_feat = torch.nn.functional.normalize(st_feat, p=2, dim=1)
                
                img_feat = self.aligned_model.encoding_img(img_feat)
                st_feat = self.aligned_model.encoding_st(st_feat)

                self._run_val_batch(img_feat, st_feat, label, patch_labels)

    def _save_checkpoint(self,fold, latest=False):
        checkpoint = {
            "model": self.model.state_dict(),
            "opt": self.optimizer.state_dict()
        }
        if latest:
            checkpoint_path = f"{self.args.checkpoint_dir}{fold}/{self.args.dataset_name}_moe_latest.pt"
        else:
            checkpoint_path = f"{self.args.checkpoint_dir}{fold}/{self.args.dataset_name}_moe_best.pt"

        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

    def train(self, max_epochs: int):
        best_epoch = 0
        for epoch in range(max_epochs):
            self.model.train()
            # reset epoch metrics
            self._run_train_epoch(epoch)
            # record train information
            avg_running_loss = torch.tensor(self.running_loss / len(self.train_data))
            avg_running_loss = avg_running_loss.item()
            avg_running_acc = self.running_acc / len(self.train_data)

            print(
                f"Epoch={epoch + 1:04d} | Training Loss: {avg_running_loss:.5f} | Training Acc: {avg_running_acc:.5f}")

            self.train_loss_history.append(avg_running_loss)
            self.train_acc_history.append(avg_running_acc)

            self.running_loss = 0
            self.running_acc = 0

            self.model.eval()
            self._run_val_epoch(epoch)
            # record val information
            avg_val_loss = torch.tensor(self.val_loss / len(self.val_data))
            avg_val_loss = avg_val_loss.item()
            avg_val_acc = self.val_acc / len(self.val_data)

            print(f"Epoch={epoch + 1:04d} | val Loss: {avg_val_loss:.5f} | val Acc: {avg_val_acc:.5f}")

            self.val_loss_history.append(avg_val_loss)
            self.val_acc_history.append(avg_val_acc)

            self.val_loss = 0
            self.val_acc = 0

            # 保存模型
            self._save_checkpoint(input_args.fold,latest=True)
            if avg_val_loss < self.best_val_loss:
                best_epoch = 0
                self.best_val_loss = avg_val_loss
                self._save_checkpoint(input_args.fold)
                print("Saved new best model!")

            best_epoch += 1
            if best_epoch >= 30:
                break

        self._plot_curves()

    def _plot_curves(self):
        epochs = range(1, len(self.train_loss_history) + 1)

        plt.figure(figsize=(12, 5))

        # Loss plot
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_loss_history, label='Train Loss')
        plt.plot(epochs, self.val_loss_history, label='Val Loss')
        plt.title('Loss Curve')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()

        # Acc plot
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.train_acc_history, label='Train Acc')
        plt.plot(epochs, self.val_acc_history, label='Val Acc')
        plt.title('Accuracy Curve')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()

        if not os.path.exists("./result"):
            os.makedirs("./result")

        save_path = os.path.join("./result", f"{self.args.dataset_name}_moe_training_metrics.png")
        plt.savefig(save_path)
        print(f"Saved training curves to {save_path}")
        plt.close()


def assemble_dataset(input_args):
    data_path = f"./Data/processed_{input_args.dataset_name}/"  # processed data path

    # load training slide IDs
    train_lst = list(np.genfromtxt(data_path + f'fold/fold{input_args.fold}/' + "train_slide.txt", dtype=str))
    val_lst = list(np.genfromtxt(data_path + f'fold/fold{input_args.fold}/' + "val_slide.txt", dtype=str))
    all_lst = list(np.genfromtxt(data_path + "all_slide_lst.txt", dtype=str))

    train_idx = [index for index, value in enumerate(all_lst) if value in train_lst]
    val_idx = [index for index, value in enumerate(all_lst) if value in val_lst]

    label_path = f'./Data/{input_args.dataset_name}/labels.txt'

    train_dataset = ROIDataset(train_lst, label_path, train_idx, input_args)
    val_dataset = ROIDataset(val_lst, label_path, val_idx, input_args)

    return train_dataset, val_dataset, input_args


def load_train_objs(args):
    train_set, val_set, args = assemble_dataset(args)

    n_classes = train_set.get_n()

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

    model_dict = {"dropout": args.dropout,
                  'n_classes': n_classes,
                  "embed_dim": aligned_dim // 2}

    mil_model = CLAM_SB(**model_dict)
    moe_model = MoEFusion(
        embed_dim=aligned_dim,
        num_experts=3,
        num_classes=n_classes,
        mil_model=mil_model,
        task=args.task
    )

    print(f"Train dataset contains {len(train_set)} images ({args.data_path})")
    return (train_set, val_set), aligned_model, moe_model, args


def main(available_gpus: list, input_args):
    device = available_gpus[0]
    seed = input_args.global_seed
    print("Device: ", device, " | Seed: ", seed)
    # set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.set_device(device)

    dataset, aligned_model, model, args = load_train_objs(input_args)
    train_dataset, val_dataset = dataset
    print(f"Dataset, model, and args finished loading.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=input_args.batch_size,
        shuffle=True,
        pin_memory=False,
        num_workers=input_args.num_workers,
        persistent_workers=True if input_args.num_workers and input_args.num_workers > 0 else False,
        prefetch_factor=2 if input_args.num_workers and input_args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=input_args.batch_size,
        shuffle=False,
        pin_memory=False,
        num_workers=max(1, input_args.num_workers // 2) if hasattr(input_args, 'num_workers') else 1,
        persistent_workers=True if hasattr(input_args, 'num_workers') and input_args.num_workers > 0 else False,
        prefetch_factor=2 if hasattr(input_args, 'num_workers') and input_args.num_workers > 0 else None,
    )
    print(f"Dataloader finished loading.")

    trainer = Trainer(
        aligned_model=aligned_model,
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
    parser.add_argument("--task", type=str, default="roisubtyping", help="Task will done")
    parser.add_argument("--data_path", type=str, default="./Data/", help="Dataset path")
    parser.add_argument("--dataset_name", type=str, default="BreakHis", help="Dataset will be used")
    parser.add_argument("--extractor", type=str, default="conch", help="Feature extracting model which used")
    parser.add_argument("--generator", type=str, default="stem", help="Generate model which used")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--global_seed", type=int, default=42)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--total_epochs", type=int, default=300)
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoint/", help="Path to save checkpoints")
    parser.add_argument("--fold", type=int)

    input_args = parser.parse_args()
    ## specify GPU id
    available_gpus = ["cuda:0"]
    ## or use all available GPU
    print("Available GPUs: ", available_gpus)
    torch.backends.cudnn.benchmark = True
    main(available_gpus, input_args)
