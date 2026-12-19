import json
import os
import pickle

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class CollateFnWrapper:
    def __init__(self, sample_num):
        self.sample_num = sample_num

    def __call__(self, batch):
        img_list = []
        st_list = []
        patch_label_list = []

        for item in batch:
            img = item["img_ebd"]
            st = item["pred_avg"]
            patch_label = item["patch_label"]

            # Ensure they are tensors
            if not isinstance(img, torch.Tensor):
                img = torch.tensor(img)
            if not isinstance(st, torch.Tensor):
                st = torch.tensor(st)
            if not isinstance(patch_label, torch.Tensor):
                patch_label = torch.tensor(patch_label)

            img_list.append(img)
            st_list.append(st)
            patch_label_list.append(patch_label)

        return {
            "img_ebd": torch.cat(img_list, dim=0),
            "pred_avg": torch.cat(st_list, dim=0),
            "patch_label": torch.cat(patch_label_list, dim=0),
        }

class WSIDataset(Dataset):
    def __init__(self, slidename_lst, label_path, args, suffix='pt', ram_threshold=40):
        self.slidename_lst = slidename_lst
        self.dataset_name = args.dataset_name
        self.data_path = f"./Data/processed_{self.dataset_name}/"

        labels = pd.read_csv(label_path)
        labels = labels.set_index('name')['label'].to_dict()
        self.labels = labels

        self.generator = args.generator
        self.extractor = args.extractor
        # 在 Dataset 中记录 sample_num，便于在 __getitem__ 内部完成 patch 级随机采样
        self.sample_num = getattr(args, "sample_num", None)
        self.suffix = suffix
        self.n = len(set(labels.values()))
        
        # --- 混合缓存初始化 ---
        self.cache = {} # 用于存放预加载的数据
        self.use_cache = True # 标记是否继续尝试缓存
        self.ram_threshold = ram_threshold*1024*1024*1024
        self.process = psutil.Process(os.getpid())
        
        print(f"开始预加载数据... (内存阈值: {self.ram_threshold}%)")
        
        # 遍历所有样本进行预加载
        for idx, sample_name in tqdm(enumerate(self.slidename_lst), total=len(self.slidename_lst)):
            
            # 1. 检查内存是否充足
            if self.use_cache:
                current_process_memory = self.process.memory_info().rss
                if current_process_memory >= self.ram_threshold:
                    print(f"\n[Warning] 内存已占用 {current_process_memory}，停止预加载。剩余 {len(self.slidename_lst) - idx} 个样本将使用懒加载。")
                    self.use_cache = False # 之后的样本都不再尝试加载进内存
            
            # 2. 如果还在缓存模式，尝试加载数据
            if self.use_cache:
                try:
                    data_item = self._load_data_from_disk(sample_name)
                    self.cache[sample_name] = data_item
                except Exception as e:
                    print(f"加载样本 {sample_name} 失败: {e}")
                    # 如果加载单个文件失败，可以选择跳过或报错，这里不中断
                    pass

    def _load_data_from_disk(self, sample_name):
            """
            辅助函数：从硬盘读取单个样本的所有数据
            """
            # A. Image Embedding
            img_ebd_path = f"./Data/processed_{self.dataset_name}/{self.extractor}_ebd/{sample_name}_{self.extractor}.pt"
            img_ebd = torch.load(img_ebd_path)
    
            # B. Prediction
            sample_path = f"./Data/sample_{self.dataset_name}/{self.generator}/{sample_name}.{self.suffix}"
            if sample_path.endswith('.npy'):
                pred = torch.from_numpy(np.load(sample_path))
            elif sample_path.endswith('.pt'):
                pred = torch.load(sample_path)
            else:
                raise NotImplementedError
            
            if not isinstance(pred, torch.Tensor):
                 pred = torch.from_numpy(pred)
    
            # C. Patch Label
            patch_label_path = f'./Data/processed_{self.dataset_name}/patch_label/{sample_name}_label.pt'
            patch_label = torch.load(patch_label_path).squeeze()
            patch_label[patch_label >= 4] = 4
    
            # D. Label
            label = torch.tensor(self.labels[sample_name]).long()
            
            return img_ebd, pred, patch_label, label
        
    def __len__(self):
        return len(self.slidename_lst)
        
    def __getitem__(self, idx):
        sample_name = self.slidename_lst[idx]

        if sample_name in self.cache:
            # 命中缓存！直接返回内存中的数据
            img_ebd, pred, patch_label, label = self.cache[sample_name]
        else:
            # 未命中缓存（或是之前内存满了没加载），此时从硬盘读取
            img_ebd, pred, patch_label, label = self._load_data_from_disk(sample_name)
        # 确保 img_ebd / pred / patch_label 的第 0 维一致
        N = img_ebd.shape[0]
        if self.sample_num is not None and N > 0:
            current_sample_num = min(self.sample_num, N)
            indices = torch.randperm(N)[:current_sample_num]

            img_ebd = img_ebd[indices]
            pred = pred.squeeze()[indices]
            patch_label = patch_label[indices]

        output = {
            'sample_name': sample_name,
            'img_ebd': img_ebd,
            'pred_avg': pred,
            'patch_label': patch_label,
            'label': label
        }

        return output

    def get_n(self):
        return self.n


class ROIDataset(Dataset):
    def __init__(self, slidename_lst, label_path, idx_list, args, suffix='pt'):
        self.slidename_lst = slidename_lst
        self.dataset_name = args.dataset_name
        self.data_path = f"./Data/processed_{self.dataset_name}/"

        labels = pd.read_csv(label_path)
        labels = labels['label'].tolist()
        self.labels = labels

        self.generator = args.generator
        self.extractor = args.extractor
        self.n = len(set(labels))

        preds_path = f"./Data/sample_{self.dataset_name}/{self.generator}/1.{suffix}"
        if preds_path.endswith('npy'):
            self.preds = np.load(preds_path)
        elif preds_path.endswith('pt'):
            self.preds = torch.load(preds_path).squeeze()
        else:
            raise NotImplementedError

        if isinstance(self.preds, np.ndarray):
            self.preds = torch.from_numpy(self.preds)

        self.img_ebd = torch.load(self.data_path + f"{self.extractor}_ebd/" + f"1_{self.extractor}.pt")[idx_list]
        patch_label = torch.load(f'./Data/processed_{self.dataset_name}/patch_label/1_label.pt').squeeze()
        patch_label[patch_label >= 4] = 4
        self.patch_label = patch_label[idx_list]
        self.preds = self.preds[idx_list]
        self.label = torch.tensor(labels)[idx_list].squeeze()


    def __len__(self):
        return len(self.slidename_lst)

    def __getitem__(self, idx):
        sample_name = self.slidename_lst[idx]
        img_ebd = self.img_ebd[idx]
        pred = self.preds[idx]
        patch_label = self.patch_label[idx]
        label = self.label[idx]

        if isinstance(pred, np.ndarray):
            pred = torch.from_numpy(pred)

        output = {
            'sample_name': sample_name,
            'img_ebd': img_ebd,
            'pred_avg': pred,
            'patch_label': patch_label,
            'label': label
        }

        return output

    def get_n(self):
        return self.n

class SurvivalDataset(Dataset):
    def __init__(self, slidename_lst, survival_path, args, bins=None, suffix='pt', print_info=True, ram_threshold=50):
        """
        Args:
            bins: explicitly pass bins calculated from TRAINING set to val/test sets.
        """
        self.slidename_lst = slidename_lst  # Convert to set for O(1) lookup
        self.generator = args.generator
        self.extractor = args.extractor
        self.dataset_name = args.dataset_name
        self.suffix = suffix
        self.data_path = f"./Data/processed_{args.dataset_name}/"
        self.n_bins = 4
        self.label_col = 'event_time'
        self.sample_num = getattr(args, "sample_num", None)

        # --- 1. Load and Clean Data ---
        raw_df = pd.read_csv(survival_path)

        # Filter rows where at least one slide is in our file list
        # And Explode slides (Separate multiple slides into different rows if doing slide-level training)
        # Assuming format: slide_id = "slideA;slideB"

        valid_data = []
        for idx, row in raw_df.iterrows():
            curr_slides = str(row['slide_id']).split(';')
            for slide in curr_slides:
                if slide in self.slidename_lst:
                    # Create a new entry for EACH valid slide
                    new_row = row.copy()
                    new_row['slide_id'] = slide  # Now this row implies ONE slide
                    valid_data.append(new_row)

        self.slide_data = pd.DataFrame(valid_data).reset_index(drop=True)

        if len(self.slide_data) == 0:
            raise ValueError("No matching slides found in survival_path vs slidename_lst")

        # --- 2. Handle Bins (Fixing Data Leakage) ---
        uncensored_df = self.slide_data[self.slide_data['censorship'] < 1]

        if bins is None:
            # Training Mode: Calculate bins
            _, self.bins = pd.qcut(uncensored_df[self.label_col], q=self.n_bins, retbins=True, labels=False)
            # Adjust edges
            eps = 1e-6
            self.bins[-1] = self.slide_data[self.label_col].max() + eps
            self.bins[0] = self.slide_data[self.label_col].min() - eps
        else:
            # Test/Val Mode: Use provided bins
            self.bins = bins

        # Apply bins to get discrete label (0-3)
        self.slide_data['disc_label'] = pd.cut(self.slide_data[self.label_col],
                                               bins=self.bins,
                                               labels=False,
                                               include_lowest=True,
                                               right=False)

        # Fill NaN values if any data falls outside provided bins (rare but possible in test)
        self.slide_data['disc_label'] = self.slide_data['disc_label'].fillna(self.n_bins - 1).astype(int)

        # --- 3. Optional: Print Stats ---
        if print_info:
            self.summarize()


        slidename_lst=self.slide_data['slide_id'].tolist()
        self.cache = {} # 用于存放预加载的数据
        self.use_cache = True # 标记是否继续尝试缓存
        self.ram_threshold = ram_threshold*1024*1024*1024
        self.process = psutil.Process(os.getpid())
        
        print(f"开始预加载数据... (内存阈值: {self.ram_threshold}%)")
        
        # 遍历所有样本进行预加载
        for idx, sample_name in tqdm(enumerate(self.slidename_lst), total=len(self.slidename_lst)):
            
            # 1. 检查内存是否充足
            if self.use_cache:
                current_process_memory = self.process.memory_info().rss
                if current_process_memory >= self.ram_threshold:
                    print(f"\n[Warning] 内存已占用 {current_process_memory}，停止预加载。剩余 {len(self.slidename_lst) - idx} 个样本将使用懒加载。")
                    self.use_cache = False # 之后的样本都不再尝试加载进内存
            
            # 2. 如果还在缓存模式，尝试加载数据
            if self.use_cache:
                try:
                    data_item = self._load_data_from_disk(sample_name)
                    self.cache[sample_name] = data_item
                except Exception as e:
                    print(f"加载样本 {sample_name} 失败: {e}")
                    # 如果加载单个文件失败，可以选择跳过或报错，这里不中断

    def summarize(self):
        print(f"Total Slides Loaded: {len(self.slide_data)}")
        print(f"Bins boundaries: {self.bins}")
        print("Class distribution (bins):")
        print(self.slide_data['disc_label'].value_counts().sort_index())

    def _load_data_from_disk(self, sample_name):
        """
        辅助函数：从硬盘读取单个样本的所有数据
        """
        # A. Image Embedding
        img_ebd_path = f"./Data/processed_{self.dataset_name}/{self.extractor}_ebd/{sample_name}_{self.extractor}.pt"
        img_ebd = torch.load(img_ebd_path)

        # B. Prediction
        sample_path = f"./Data/sample_{self.dataset_name}/{self.generator}/{sample_name}.{self.suffix}"
        if sample_path.endswith('.npy'):
            pred = torch.from_numpy(np.load(sample_path))
        elif sample_path.endswith('.pt'):
            pred = torch.load(sample_path)
        else:
            raise NotImplementedError
        
        if not isinstance(pred, torch.Tensor):
             pred = torch.from_numpy(pred)

        # C. Patch Label
        patch_label_path = f'./Data/processed_{self.dataset_name}/patch_label/{sample_name}_label.pt'
        patch_label = torch.load(patch_label_path).squeeze()
        patch_label[patch_label >= 4] = 4

        return img_ebd, pred, patch_label
        
    def __len__(self):
        return len(self.slide_data)

    def __getitem__(self, idx):
        sample_name = self.slide_data.loc[idx, 'slide_id']

        if sample_name in self.cache:
            # 命中缓存！直接返回内存中的数据
            img_ebd, pred, patch_label = self.cache[sample_name]
        else:
            # 未命中缓存（或是之前内存满了没加载），此时从硬盘读取
            img_ebd, pred, patch_label = self._load_data_from_disk(sample_name)
        # 确保 img_ebd / pred / patch_label 的第 0 维一致
        N = img_ebd.shape[0]
        if self.sample_num is not None and N > 0:
            current_sample_num = min(self.sample_num, N)
            indices = torch.randperm(N)[:current_sample_num]

            img_ebd = img_ebd[indices]
            pred = pred.squeeze()[indices]
            patch_label = patch_label[indices]


        # Labels
        disc_label = self.slide_data.loc[idx, 'disc_label']
        event_time = self.slide_data.loc[idx, self.label_col]
        c = self.slide_data.loc[idx, 'censorship']

        output = {
            'sample_name': sample_name,
            'img_ebd': img_ebd,
            'pred_avg': pred,
            'patch_label': patch_label,
            'label': torch.LongTensor([disc_label]),  # Returns bin index (0-3)
            'c': torch.tensor(c, dtype=torch.float32),
            'event_time': torch.tensor(event_time, dtype=torch.float32)
        }
        return output

    def get_n(self):
        return self.bins

