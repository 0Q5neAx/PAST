import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import random
import os
import subprocess
import matplotlib.pyplot as plt
from torch.utils.data import random_split, DataLoader
from tqdm import tqdm
from models.align_model import AlignModel
from models.fusion import MoEFusion
from models.mlp import MLP
from models.mil import ABMIL
from models.CLAM import CLAM_SB
from datasets import WSIDataset, SurvivalDataset
from sksurv.metrics import concordance_index_censored
from models.loss import get_loss_function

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
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=5e-4)
        self.criterion = get_loss_function(model_args)

        self.running_loss = 0
        self.running_acc = 0
        self.val_loss = 0
        self.val_acc = 0
        self.best_val_loss = 1e6

        self.train_all_risk_scores = np.zeros((len(self.train_data)))
        self.train_all_censorships = np.zeros((len(self.train_data)))
        self.train_all_event_times = np.zeros((len(self.train_data)))

        self.val_all_risk_scores = np.zeros((len(self.val_data)))
        self.val_all_censorships = np.zeros((len(self.val_data)))
        self.val_all_event_times = np.zeros((len(self.val_data)))

        self.train_loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []

        self.log_interval = 50
        self.grad_accumulation_steps = 16

    def _run_train_batch(self, img_ebd, st_ebd, label, patch_labels, idx, **kwargs):
        if self.args.task in ['subtyping', 'roisubtyping']:
            output, _, _, _, instance_loss, _ = self.model(img_ebd, st_ebd, patch_label=patch_labels,
                                                           label=label)  # N x ebd_dim
            logits = output['logits']
            label = label.view(-1) if label.dim() > 1 else label

            bag_loss = self.criterion(logits, label.long())
            loss = 0.7* bag_loss + 0.3 * instance_loss

            preds = torch.argmax(logits, dim=1)
            acc = (preds == label.long()).float().mean()
            self.running_acc += acc

            # Normalize loss for gradient accumulation
            loss = loss / self.grad_accumulation_steps

            self.running_loss += loss.detach() * self.grad_accumulation_steps
            loss.backward()

            # Gradient accumulation: only update every grad_accumulation_steps
            if (idx + 1) % self.grad_accumulation_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
        elif self.args.task == 'survival':
            output, _, _, _, instance_loss, _ = self.model(img_ebd, st_ebd, patch_label=patch_labels,
                                                           label=label)  # N x ebd_dim
            hazards, S, Y_hat = output['hazards'], output['S'], output['Y_hat']
            label = label.view(-1) if label.dim() > 1 else label

            c = kwargs['c']
            surv_loss = self.criterion(hazards=hazards, S=S, Y=label, c=c)
            loss = surv_loss

            risk = -torch.sum(S, dim=1).detach().cpu().numpy()
            batch_idx = kwargs['batch_idx']
            self.train_all_risk_scores[batch_idx] = risk[0]

            # Normalize loss for gradient accumulation
            loss = loss / self.grad_accumulation_steps

            self.running_loss += loss.detach() * self.grad_accumulation_steps

            loss.backward()

            # Gradient accumulation: only update every grad_accumulation_steps
            if (idx + 1) % self.grad_accumulation_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
        else:
            raise NotImplementedError

    def _run_val_batch(self, img_ebd, st_ebd, label, patch_labels, **kwargs):
        if self.args.task in ['subtyping', 'roisubtyping']:
            output, _, _, _, instance_loss, _ = self.model(img_ebd, st_ebd, patch_label=patch_labels, label=label)
            logits = output['logits']
            # --------进行loss计算--------
            label = label.view(-1) if label.dim() > 1 else label

            bag_loss = self.criterion(logits, label.long())
            loss = 0.7 * bag_loss + 0.3 * instance_loss
            self.val_loss += loss

            preds = torch.argmax(logits, dim=1)
            acc = (preds == label.long()).float().mean()
            self.val_acc += acc
        elif self.args.task == 'survival':
            output, _, _, _, instance_loss, _ = self.model(img_ebd, st_ebd, patch_label=patch_labels, label=label)

            hazards, S, Y_hat = output['hazards'], output['S'], output['Y_hat']
            label = label.view(-1) if label.dim() > 1 else label

            c = kwargs['c']
            surv_loss = self.criterion(hazards=hazards, S=S, Y=label, c=c)
            loss = surv_loss
            self.val_loss += loss

            risk = -torch.sum(S, dim=1).detach().cpu().numpy()
            batch_idx = kwargs['batch_idx']
            self.val_all_risk_scores[batch_idx] = risk[0]
        else:
            raise NotImplementedError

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

            if self.args.task == 'subtyping':
                self._run_train_batch(img_feat, st_feat, label, patch_labels, idx)
            elif self.args.task == 'survival':
                c, event_time = batch['c'], batch['event_time']
                c, event_time = c.to(self.device), event_time.to(self.device)
                self._run_train_batch(img_feat, st_feat, label, patch_labels, idx,
                                      **{'c': c, 'event_time': event_time, 'batch_idx': idx})

                self.train_all_censorships[idx] = c
                self.train_all_event_times[idx] = event_time
            else:
                raise NotImplementedError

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
                
                with torch.no_grad():
                    img_feat = self.aligned_model.encoding_img(img_feat)
                    st_feat = self.aligned_model.encoding_st(st_feat)

                if self.args.task == 'subtyping':
                    self._run_val_batch(img_feat, st_feat, label, patch_labels)
                elif self.args.task == 'survival':
                    c, event_time = batch['c'], batch['event_time']
                    c, event_time = c.to(self.device), event_time.to(self.device)
                    self._run_val_batch(img_feat, st_feat, label, patch_labels,
                                        **{'c': c, 'event_time': event_time, 'batch_idx': idx})

                    self.val_all_censorships[idx] = c
                    self.val_all_event_times[idx] = event_time
                else:
                    raise NotImplementedError

    def _save_checkpoint(self, epoch,fold, latest=False):
        checkpoint = {
            "model": self.model.state_dict(),
            "opt": self.optimizer.state_dict()
        }
        if not os.path.exists(f"{self.args.checkpoint_dir}/{fold}/"):
            os.mkdir(f"{self.args.checkpoint_dir}/{fold}/")
        if latest:
            checkpoint_path = f"{self.args.checkpoint_dir}/{fold}/{self.args.dataset_name}_moe_{epoch}.pt"
        else:
            checkpoint_path = f"{self.args.checkpoint_dir}/{fold}/{self.args.dataset_name}_moe_best.pt"

        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

    def train(self, max_epochs: int):
        best_epoch = 0
        for epoch in range(max_epochs):
            self.model.train()
            # reset epoch metrics
            self._run_train_epoch(epoch)
            # record train information
            avg_running_loss = self.running_loss / len(self.train_data)
            avg_running_loss = avg_running_loss.item()

            if input_args.task == 'subtyping':
                avg_running_acc = self.running_acc / len(self.train_data)
                avg_running_acc = avg_running_acc.item()
                print(
                    f"Epoch={epoch + 1:04d} | Training Loss: {avg_running_loss:.5f} | Training Acc: {avg_running_acc:.5f}")

                self.train_loss_history.append(avg_running_loss)
                self.train_acc_history.append(avg_running_acc)
            elif input_args.task == 'survival':
                c_index = \
                    concordance_index_censored((1 - self.train_all_censorships).astype(bool),
                                               self.train_all_event_times,
                                               self.train_all_risk_scores, tied_tol=1e-08)[0]
                print('Epoch: {}, Train Loss: {:.5f},  Train C_index: {:.4f}'.format(epoch, avg_running_loss, c_index))
                self.train_loss_history.append(avg_running_loss)
                self.train_acc_history.append(c_index)

            self.running_loss = 0
            self.running_acc = 0
            self.train_all_risk_scores = np.zeros_like(self.train_all_risk_scores)
            self.train_all_censorships = np.zeros_like(self.train_all_censorships)
            self.train_all_event_times = np.zeros_like(self.train_all_event_times)

            self.model.eval()
            self._run_val_epoch(epoch)
            # record val information
            avg_val_loss = self.val_loss / len(self.val_data)
            avg_val_loss = avg_val_loss.item()

            if input_args.task == 'subtyping':
                avg_val_acc = self.val_acc / len(self.val_data)
                avg_val_acc = avg_val_acc.item()
                print(f"Epoch={epoch + 1:04d} | val Loss: {avg_val_loss:.5f} | val Acc: {avg_val_acc:.5f}")

                self.val_loss_history.append(avg_val_loss)
                self.val_acc_history.append(avg_val_acc)
            elif input_args.task == 'survival':
                c_index = \
                    concordance_index_censored((1 - self.val_all_censorships).astype(bool),
                                               self.val_all_event_times,
                                               self.val_all_risk_scores, tied_tol=1e-08)[0]
                print('Epoch: {}, val Loss: {:.5f},  val C_index: {:.4f}'.format(epoch, avg_val_loss, c_index))
                self.val_loss_history.append(avg_val_loss)
                self.val_acc_history.append(c_index)

            self.val_loss = 0
            self.val_acc = 0
            self.val_all_risk_scores = np.zeros_like(self.val_all_risk_scores)
            self.val_all_censorships = np.zeros_like(self.val_all_censorships)
            self.val_all_event_times = np.zeros_like(self.val_all_event_times)

            # 保存模型
            self._save_checkpoint(epoch,input_args.fold,latest=True)
            if avg_val_loss < self.best_val_loss:
                best_epoch = 0
                self.best_val_loss = avg_val_loss
                self._save_checkpoint(epoch,input_args.fold)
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
    train_lst = list(np.genfromtxt(os.path.join(data_path ,'fold'+input_args.fold, "train_slide.txt"), dtype=str))
    val_lst = list(np.genfromtxt(os.path.join(data_path,'fold'+input_args.fold , "val_slide.txt"), dtype=str))

    if input_args.task == 'subtyping':
        label_path = f'./Data/{input_args.dataset_name}/labels.txt'

        if input_args.generator in['miso','stimage','bleep']:
            suffix='npy'
        elif input_args.generator in ['diff','stnet']:
            suffix='pt'
        else:
            raise NotImplementedError
            
        train_dataset = WSIDataset(train_lst, label_path, input_args,suffix=suffix)
        val_dataset = WSIDataset(val_lst, label_path, input_args,suffix=suffix)
    elif input_args.task == 'survival':
        survival_path = f"./Data/{input_args.dataset_name}/survival.csv"

        train_dataset = SurvivalDataset(train_lst, survival_path, input_args)
        val_dataset = SurvivalDataset(val_lst, survival_path, input_args,bins=train_dataset.get_n())
    else:
        raise NotImplementedError
    return train_dataset, val_dataset, input_args


def load_train_objs(args):
    train_set, val_set, args = assemble_dataset(args)

    n_classes = train_set.get_n()
    if args.task == 'survival':
        n_classes =4
        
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

    model_dict = {"dropout": 0.5,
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
        num_workers=input_args.num_workers,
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


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="subtyping", help="Task will done")
    parser.add_argument("--data_path", type=str, default="./Data/", help="Dataset path")
    parser.add_argument("--dataset_name", type=str, default="TCGA", help="Dataset will be used")
    parser.add_argument("--extractor", type=str, default="conch", help="Feature extracting model which used")
    parser.add_argument("--generator", type=str, default="stem", help="Generate model which used")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=15)
    parser.add_argument("--global_seed", type=int, default=42)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--total_epochs", type=int, default=200)
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoint/", help="Path to save checkpoints")
    parser.add_argument("--fold", type=str)

    input_args = parser.parse_args()

    ## specify GPU id
    available_gpus = ["cuda:0"]
    ## or use all available GPU
    print("Available GPUs: ", available_gpus)
    torch.backends.cudnn.benchmark = True
    main(available_gpus, input_args)
