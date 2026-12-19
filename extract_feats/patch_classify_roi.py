import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import collections
from os.path import isfile, join
import math
import time
import json
from glob import glob
import pyvips
import openslide
import cv2
from matplotlib.collections import Collection
from tqdm import tqdm
import anndata as ad
import pandas as pd
import numpy as np
import anndata
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed

from conch.conch.open_clip_custom import create_model_from_pretrained
from conch.conch.downstream.zeroshot_path import zero_shot_classifier

Image.MAX_IMAGE_PIXELS = None
import scanpy as sc

import warnings
warnings.filterwarnings("ignore")


os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_data(data_name):
    if data_name == 'TCGA':
        ret_data = []
        for file in tqdm(sorted(glob('../../Data/TCGA/*/*/*.svs'))):
            fn = file.split('\\')[-2]
            slide = openslide.open_slide(file)
            mag = slide.properties.get('aperio.AppMag')
            if mag is None:
                continue

            scale = eval(mag)//20
            diameter = 224 * scale
            width,height = slide.dimensions
            x_range = np.arange(0+diameter//2, width +1-diameter//2, step=diameter)
            y_range = np.arange(0+diameter//2, height+1-diameter//2, step=diameter)
            x_coords, y_coords = np.meshgrid(x_range, y_range, indexing='ij')
            spatials = np.array([x_coords.flatten(), y_coords.flatten()]).transpose()
            ret_data.append({'image': file, 'diameter': diameter, 'spatial': spatials, 'fn': fn, 'mag': mag})

        return ret_data
    elif data_name == 'HBC':
        patients = pd.read_csv('./Data/HBC/metadata.csv')
        ret_data = []
        for index, row in patients.iterrows():
            fn = row['patient'] + '_' + row['replicate']
            # image data
            image = os.path.join('./Data/HBC/', f'HE_{fn}.tif')

            # st data
            st = pd.read_csv(os.path.join('./Data/HBC/', f'{fn}_stdata.tsv.gz'), sep='\t', index_col=0, header=0)

            # spot data
            spot = pd.read_csv(os.path.join('./Data/HBC/', f'spots_{fn}.csv.gz'), header=0)

            # coords data
            coords = pd.read_csv(os.path.join('./Data/HBC/', f'{fn}_Coords.tsv.gz'), sep='\t', header=0)
            coords.columns = ['1', 'xcoord', 'ycoord', 'lab', 'tumor']
            coords['spot'] = np.round(coords['xcoord'], decimals=0).astype(int).astype(str) + 'x' + np.round(
                coords['ycoord'], decimals=0).astype(int).astype(str)

            common_spot = set(set(st.index.tolist()) & set(spot.iloc[:, 0].tolist()) & set(coords['spot'].tolist()))

            spot_available = spot.iloc[:, 0].isin(common_spot)
            st_available = st.index.isin(common_spot)
            spot_data = spot[spot_available].iloc[:, 1:]
            st_data = st[st_available]

            if not st_data.shape[0] == spot_data.shape[0]:
                print(row['patient'], st_data.shape, spot_data.shape)
                raise LookupError

            adata = ad.AnnData(X=st_data)
            adata.uns['diameter'] = 100
            adata.obsm['spatial'] = spot_data.values
            ret_data.append({'image': image, 'adata': adata, 'fn': fn})
        return ret_data
    elif data_name == 'HEST':
        ret_data = []
        data_path='E:\\Data\\HEST-1k\\LUAD\\'
        wrong_slides=[137, 136, 135, 130, 131, 129, 127]
        slides=['TENX'+str(i) for i in range(118,142) if i not in wrong_slides]
        for slide in slides:
            adata=anndata.read_h5ad(os.path.join(data_path,'st',f'{slide}.h5ad'))
            diameter = adata.uns["spatial"]["ST"]["scalefactors"]["spot_diameter_fullres"]//2
            x = adata.obsm["spatial"][:, 0]  # x coordinate in H&E image
            y = adata.obsm["spatial"][:, 1]  # y coordinate in H&E image
            spatials = (np.array([x.flatten(), y.flatten()]).transpose()/2).astype(int)
            ret_data.append({'image': os.path.join(data_path,'wsis',f'{slide}.tif'), 'diameter': diameter, 'spatial': spatials, 'fn': slide})
        return ret_data
    elif data_name == 'BreakHis':
        data_path = 'E:\\Data\\BreakHis\\'
        data = pd.read_csv(data_path + 'manifest_binary.csv')
        fn = [i.split('\\')[-1][:-4] for i in data['filepath'].tolist()]
        label = ['benign' if i == 0 else 'malignant' for i in data['label'].tolist()]
        patches_path = [f"E:/Data/BreakHis/binary/{label[i]}/{fn[i]}.png" for i in range(len(fn))]

        ret_data = {'image': patches_path, 'diameter': 224, 'fn': fn}
        return ret_data
    elif data_name =='CRC-100K':
        all_files = glob('E:\\Data\\CRC-100K\\*\\*.tif')
        patches_path = all_files
        fn=[i.split('\\')[-1].split('.')[0] for i in all_files]
        ret_data = {'image': patches_path, 'diameter': 224, 'fn': fn}
        return ret_data
    elif data_name =='CCC':
        all_files = glob('E:\\Data\\CCC\\*\\*.tif')
        patches_path = all_files
        fn=[i.split('\\')[-1].split('.')[0] for i in all_files]
        ret_data = {'image': patches_path, 'diameter': 224, 'fn': fn}
        return ret_data
    else:
        raise NotImplementedError


def process_patch_worker(image_path):
    img = Image.open(image_path)
    return img


@torch.no_grad()
def run_zeroshot_wogt(patches, model, preprocess_func, classifier, device):
    """Perform zero-shot classification on a batch of patches."""
    processed_patches = torch.stack([preprocess_func(p) for p in patches]).to(device)

    with torch.inference_mode():
        image_features = model.encode_image(processed_patches)
    logits = image_features @ classifier
    preds = logits.argmax(dim=1)

    return preds

def compute_w(slide_path, model, transform, device, save_path, batch_size=32,
                                 num_workers=4):
    valid_patches = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_patch_worker, s): i for i, s in enumerate(slide_path)}

        for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting patches"):
            patch = future.result()
            if patch:
                valid_patches.append(patch)

    print(f"Found {len(valid_patches)} valid patches.")
    print(f"Running GPU batch inference with batch size {batch_size}...")

    all_preds = []

    for i in tqdm(range(0, len(valid_patches), batch_size), desc="GPU batch inference"):
        batch_patches = valid_patches[i:i + batch_size]
        patches = [p.resize((224, 224), Image.Resampling.LANCZOS) for p in batch_patches]

        preds = run_zeroshot_wogt(patches, model,transform, zeroshot_weights, device)
        all_preds.append(preds.cpu())

    print("Merging results and saving...")
    final_preds = torch.cat(all_preds, dim=0)
    # final_preds[final_preds >= 4] = 4

    print(f"Final prediction shape: {final_preds.shape}\n")
    print(torch.bincount(final_preds, minlength=4))
    torch.save(final_preds, os.path.join(save_path, "patch_label", f"1_label.pt"))
    print("Processing complete and saved.")



if __name__ == '__main__':
    # get model
    model_cfg = 'conch_ViT-B-16'
    checkpoint_path = "C:\\Users\\Administrator\\.cache\\huggingface\\hub\\models--MahmoodLab--conch\\snapshots\\f9ca9f877171a28ade80228fb195ac5d79003357\\pytorch_model.bin"
    force_image_size = 224
    model, preprocess_conch = create_model_from_pretrained(model_cfg, checkpoint_path, device=device)
    model.eval()

    # prompts
    prompt_file = './prompts/crc100k_prompts_all_per_class.json'
    with open(prompt_file) as f:
        prompts = json.load(f)
    classnames = prompts['classnames']
    templates = prompts['templates']
    n_classes = len(classnames)
    idx_to_class = {}
    for idx, k in enumerate(classnames.keys()):
        idx_to_class[idx] = k
    classnames_text = [classnames[str(idx_to_class[idx])] for idx in range(n_classes)]
    for class_idx, classname in enumerate(classnames_text):
        print(f'{class_idx} {idx_to_class[class_idx]}: {classname}')
    zeroshot_weights = zero_shot_classifier(model, classnames_text, templates, device=device)


    data_path = '../Data/'
    dataset_name = 'CCC'
    datas = get_data(dataset_name)

    os.makedirs(data_path+ f"processed_{dataset_name}/patch_label", exist_ok=True)

    image_path = datas['image']
    fn_lst = datas['fn']

    compute_w(
        slide_path=image_path,
        model=model,
        transform=preprocess_conch,
        device=device,
        save_path=os.path.join(data_path, f"processed_{dataset_name}/"),
        batch_size=128,  # Tunable: adjust based on GPU memory
        num_workers=8  # Tunable: typically set to the number of CPU cores
    )
