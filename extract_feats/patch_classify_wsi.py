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
    elif data_name == 'UNICORN':
        data_path = 'E:\\Data\\UNICORN\\shots-public'
        ret_data = []
        for file_id in os.listdir(data_path):
            file_path = os.path.join(data_path,file_id,'images','ihc-staining-for-pd-l1',f'{file_id}.tif')

            diameter = 224
            slide = openslide.open_slide(file_path)
            width, height = slide.dimensions
            x_range = np.arange(0 + diameter // 2, width + 1 - diameter // 2, step=diameter)
            y_range = np.arange(0 + diameter // 2, height + 1 - diameter // 2, step=diameter)
            x_coords, y_coords = np.meshgrid(x_range, y_range, indexing='ij')
            spatials = np.array([x_coords.flatten(), y_coords.flatten()]).transpose()
            ret_data.append({'image': file_path, 'diameter': diameter, 'spatial': spatials, 'fn': file_id})

        return ret_data
    else:
        raise NotImplementedError



def init_worker(path):
    """Worker initializer to open slide once per process"""
    global _worker_slide
    import openslide
    _worker_slide = openslide.open_slide(path)

def read_patch_with_worker(coords, radius):
    """Worker function to read patch using persistent slide object"""
    global _worker_slide
    x, y = coords
    try:
        patch = _worker_slide.read_region((x - radius, y - radius), level=0, size=(2 * radius, 2 * radius))
        patch = patch.convert('RGB')
        return patch
    except Exception as e:
        # print(f"Error reading patch {coords}: {e}")
        return None

def process_patch_worker(image_path, coords, radius):
    """
    Worker function to extract a single patch from a WSI and filter background.
    Note: openslide objects cannot be passed across processes, so the image path is passed and opened here.
    """
    x, y = coords
    try:
        img = openslide.open_slide(image_path)
        patch = img.read_region((x - radius, y - radius), level=0, size=(2 * radius, 2 * radius))
        patch = patch.convert('RGB')
        img.close()

        gray = patch.convert('L')
        bw = gray.point(lambda x: 0 if x < 220 else 1, 'F')
        avgBkg = np.average(bw)

        if avgBkg > 0.5:
            return None,[x,y]

        return patch,[x,y]
    except Exception as e:
        print(f"Error processing ({x}, {y}): {e}")
        return None



@torch.no_grad()
def run_zeroshot_wogt(patches, model, preprocess_func, classifier, device):
    """Perform zero-shot classification on a batch of patches."""
    processed_patches = torch.stack([preprocess_func(p) for p in patches]).to(device)

    with torch.inference_mode():
        image_features = model.encode_image(processed_patches)
    logits = image_features @ classifier
    preds = logits.argmax(dim=1)

    return preds

def compute_w(slide_path, args, samplename, model, transform, device, save_path, batch_size=32,
                                 num_workers=4):
    if os.path.exists(os.path.join(save_path, "patch_label", samplename + "_label.pt")):
        print(f"File already exists, skipping: {samplename}")
        return


    spot_diameter = args["diameter"]
    radius = max(112, int(spot_diameter // 2))

    coords_list = args["spatial"]

    print(f"[{samplename}] Step 1: Extracting patches in parallel using {num_workers} workers...")

    valid_patches, valid_coords=[],[]
    if not os.path.exists(os.path.join(save_path, "valid_spot", f"{fn}_spots.npy")):
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(process_patch_worker, slide_path, (coords[0], coords[1]), radius): i for i, coords in
                       enumerate(coords_list)}

            for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting patches"):
                patch,coords = future.result()
                if patch:
                    valid_patches.append(patch)
                    valid_coords.append(coords)

        np.save(os.path.join(save_path, "valid_spot", f"{fn}_spots.npy"),np.array(valid_coords))
        print('Valid spots saved')
    else:
        print('Found locally saved coords')
        valid_coords = np.load(os.path.join(save_path, "valid_spot", f"{samplename}_spots.npy"))

        print(f"[{samplename}] Step 1 (optimized): Reading patches in parallel using {num_workers} workers...")
        # Use persistent worker to avoid reopening the slide repeatedly
        with ProcessPoolExecutor(max_workers=num_workers, initializer=init_worker, initargs=(slide_path,)) as executor:
            futures = [executor.submit(read_patch_with_worker, (x, y), radius) for (x, y) in valid_coords]

            for future in tqdm(futures, desc="Reading patches"):
                patch = future.result()
                if patch:
                    valid_patches.append(patch)

    if not valid_patches:
        print(f"[{samplename}] No valid patches found, stopping.")
        return

    print(f"[{samplename}] Found {len(valid_patches)} valid patches.")
    print(f"[{samplename}] Step 2: Running GPU batch inference with batch size {batch_size}...")

    all_preds = []

    for i in tqdm(range(0, len(valid_patches), batch_size), desc="GPU batch inference"):
        batch_patches = valid_patches[i:i + batch_size]
        patches = [p.resize((224, 224), Image.Resampling.LANCZOS) for p in batch_patches]

        preds = run_zeroshot_wogt(patches, model,transform, zeroshot_weights, device)
        all_preds.append(preds.cpu())

    print(f"[{samplename}] Step 3: Merging results and saving...")
    final_preds = torch.cat(all_preds, dim=0)

    print(f"Final prediction shape: {final_preds.shape}\n")
    print(torch.bincount(final_preds, minlength=4))
    torch.save(final_preds, os.path.join(save_path, "patch_label", f"{samplename}_label.pt"))
    print(f"[{samplename}] Processing complete and saved.")



if __name__ == '__main__':
    # get model
    model_cfg = 'conch_ViT-B-16'
    checkpoint_path = "pytorch_model.bin"
    force_image_size = 224
    model, preprocess_conch = create_model_from_pretrained(model_cfg, checkpoint_path, device=device)
    model.eval()

    data_path = '../Data/'
    dataset_name = 'TCGA'

    # prompts
    prompt_file = f'./prompts/{dataset_name}_cls.json'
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


    datas = get_data(dataset_name)

    os.makedirs(data_path+ f"processed_{dataset_name}/patch_label", exist_ok=True)


    fn_lst = []
    stat_lst = []
    for idx, data in enumerate(datas):
        fn = data['fn']
        fn_lst.append(fn)
        image_path = data['image']
        args = data

        if not os.path.exists(image_path):
            print(f"Warning: Image file not found {image_path}, skipping {fn}.")
            continue

        compute_w(
            slide_path=image_path,
            args=args,
            samplename=fn,
            model=model,
            transform=preprocess_conch,
            device=device,
            save_path=os.path.join(data_path, f"processed_{dataset_name}/"),
            batch_size=128,  # Tunable: adjust based on GPU memory
            num_workers=8  # Tunable: typically set to the number of CPU cores
        )
