#!/usr/bin/env python3
"""
SEN12MS-CR Data Download and Preparation Script
================================================

Downloads SEN12MS-CR dataset (Sentinel-2 RGB), generates cloud masks,
partitions by ROI, and prepares crops for training.

Usage:
    python download_data.py --config configs/config.yaml
"""

import os
import sys
import argparse
import yaml
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def compute_file_hash(filepath: Path, chunk_size: int = 8192) -> str:
    """Compute SHA256 hash of a file for deduplication."""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> bool:
    """Download a file with progress bar."""
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        
        with open(dest, 'wb') as f, tqdm(
            total=total_size, unit='B', unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def get_sen12mscr_urls(roi_regions: List[str], seasons: List[str]) -> List[Dict]:
    """
    Generate download URLs for SEN12MS-CR.
    Note: SEN12MS-CR is hosted on Google Cloud Storage / AWS.
    Actual URLs need to be obtained from the dataset page.
    """
    # Base URL pattern for SEN12MS-CR (update with actual URLs)
    base_url = "https://storage.googleapis.com/sen12mscr"
    
    urls = []
    for roi in roi_regions:
        for season in seasons:
            urls.append({
                'roi': roi,
                'season': season,
                'url': f"{base_url}/{roi}/{season}/tiles.zip",
                'filename': f"{roi}_{season}.zip"
            })
    return urls


def extract_roi_from_path(filepath: Path) -> str:
    """Extract ROI name from file path."""
    import re
    for part in filepath.parts:
        if part.startswith('ROI_'):
            return part
        m = re.match(r'^s2(?:_cloudy)?_(\d+)$', part)
        if m:
            return f"ROI_{m.group(1)}"
    return "unknown"


def generate_cloud_mask_threshold(image: np.ndarray, threshold: float = 0.2) -> np.ndarray:
    """
    Generate cloud mask using simple thresholding on brightness.
    
    Args:
        image: RGB image (H, W, 3) normalized to [0, 1]
        threshold: Brightness threshold for cloud detection
    
    Returns:
        Binary cloud mask (H, W) where 1 = cloud, 0 = clear
    """
    # Compute brightness (average across RGB channels)
    brightness = np.mean(image, axis=2)
    # Clouds are bright
    mask = (brightness > threshold).astype(np.uint8)
    return mask


def generate_cloud_mask_detector(image: np.ndarray) -> np.ndarray:
    """
    Generate cloud mask using a more sophisticated detector.
    Placeholder for Fmask, Sen2Cor, or custom cloud detector.
    """
    # TODO: Implement actual cloud detector (e.g., Fmask, S2Cloudless)
    # For now, use threshold-based as fallback
    return generate_cloud_mask_threshold(image)


def normalize_reflectance(image: np.ndarray, clip_range: List[float] = [0, 10000]) -> np.ndarray:
    """
    Normalize Sentinel-2 reflectance values (DN) to [0, 1].
    
    Args:
        image: Raw DN values (H, W, C)
        clip_range: [min, max] DN values to clip
    
    Returns:
        Normalized image in [0, 1]
    """
    image = np.clip(image, clip_range[0], clip_range[1])
    image = (image - clip_range[0]) / (clip_range[1] - clip_range[0])
    return image.astype(np.float32)


def crop_image_with_stride(
    image: np.ndarray,
    mask: np.ndarray,
    crop_size: int,
    stride: int,
    min_valid_ratio: float = 0.1
) -> List[Tuple[np.ndarray, np.ndarray, Dict]]:
    """
    Extract overlapping crops from image with stride.
    
    Returns:
        List of (crop, mask, metadata) tuples
    """
    h, w = image.shape[:2]
    crops = []
    
    for y in range(0, h - crop_size + 1, stride):
        for x in range(0, w - crop_size + 1, stride):
            crop_img = image[y:y+crop_size, x:x+crop_size]
            crop_mask = mask[y:y+crop_size, x:x+crop_size]
            
            # Skip if too few valid pixels
            valid_ratio = 1.0 - np.mean(crop_mask)
            if valid_ratio < min_valid_ratio:
                continue
            
            metadata = {
                'x': x, 'y': y,
                'crop_size': crop_size,
                'cloud_coverage': float(np.mean(crop_mask)),
                'valid_ratio': valid_ratio
            }
            crops.append((crop_img, crop_mask, metadata))
    
    return crops


def partition_by_roi(
    crops_metadata: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, List[int]]:
    """
    Partition crops by ROI to avoid geographic leakage.
    All crops from same ROI go to same split.
    """
    np.random.seed(seed)
    
    # Group crop indices by ROI
    roi_to_indices = {}
    for idx, meta in enumerate(crops_metadata):
        roi = meta.get('roi', 'unknown')
        if roi not in roi_to_indices:
            roi_to_indices[roi] = []
        roi_to_indices[roi].append(idx)
    
    rois = list(roi_to_indices.keys())
    np.random.shuffle(rois)
    
    n_rois = len(rois)
    n_train = int(n_rois * train_ratio)
    n_val = int(n_rois * val_ratio)
    
    train_rois = rois[:n_train]
    val_rois = rois[n_train:n_train + n_val]
    test_rois = rois[n_train + n_val:]
    
    train_indices = []
    val_indices = []
    test_indices = []
    
    for roi in train_rois:
        train_indices.extend(roi_to_indices[roi])
    for roi in val_rois:
        val_indices.extend(roi_to_indices[roi])
    for roi in test_rois:
        test_indices.extend(roi_to_indices[roi])
    
    return {
        'train': train_indices,
        'val': val_indices,
        'test': test_indices,
        'roi_splits': {
            'train': train_rois,
            'val': val_rois,
            'test': test_rois
        }
    }


def process_sen12mscr_tile(
    tile_path: Path,
    config: dict,
    split: str = 'train'
) -> List[Dict]:
    """
    Process a single SEN12MS-CR tile: read, normalize, generate cloud mask, crop.
    """
    crop_size = config['data']['crop_size']
    stride = config['data'].get('stride', crop_size // 2)
    clip_range = config['data']['reflectance_clip']
    cloud_method = config['data']['cloud_mask_method']
    cloud_threshold = config['data']['cloud_threshold']
    
    crops_data = []
    
    try:
        with rasterio.open(tile_path) as src:
            # Read RGB bands (B4, B3, B2)
            image = src.read([4, 3, 2])
            image = np.transpose(image, (1, 2, 0))  # (C, H, W) -> (H, W, C)
            
            # Normalize
            image = normalize_reflectance(image, clip_range)
            
            # Generate cloud mask
            if cloud_method == 'detector':
                cloud_mask = generate_cloud_mask_detector(image)
            else:
                cloud_mask = generate_cloud_mask_threshold(image, cloud_threshold)
            
            # Extract ROI from path
            roi = extract_roi_from_path(tile_path)
            
            # Crop
            crops = crop_image_with_stride(image, cloud_mask, crop_size, stride)
            
            for crop_img, crop_mask, meta in crops:
                meta['roi'] = roi
                meta['source_tile'] = str(tile_path)
                meta['split'] = split
                crops_data.append({
                    'image': crop_img,
                    'mask': crop_mask,
                    'metadata': meta
                })
    
    except Exception as e:
        print(f"Error processing {tile_path}: {e}")
    
    return crops_data


def save_processed_data(crops_data: List[Dict], output_dir: Path, split: str):
    """Save processed crops as NPZ files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, crop_data in enumerate(crops_data):
        filename = f"{split}_{i:06d}.npz"
        filepath = output_dir / filename
        np.savez_compressed(
            filepath,
            image=crop_data['image'],
            mask=crop_data['mask'],
            **crop_data['metadata']
        )
    
    # Save metadata index
    metadata = [c['metadata'] for c in crops_data]
    with open(output_dir / f"{split}_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Download and prepare SEN12MS-CR data")
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--download', action='store_true', help='Download data')
    parser.add_argument('--process', action='store_true', help='Process downloaded data')
    parser.add_argument('--partition', action='store_true', help='Create train/val/test splits')
    args = parser.parse_args()
    
    config = load_config(args.config)
    data_config = config['data']
    
    raw_dir = Path(data_config['download_dir'])
    processed_dir = Path(data_config['processed_dir'])
    
    if args.download:
        print("Downloading SEN12MS-CR data...")
        print("NOTE: You need to manually download from https://patricktum.github.io/cloud_removal/sen12mscr/")
        print("Place downloaded tiles in:", raw_dir)
        print("Or update download_file() with actual GCS/AWS URLs")
    
    if args.process:
        print("Processing tiles...")
        all_crops = []
        
        # Find all TIFF files
        tiff_files = list(raw_dir.rglob("*.tif")) + list(raw_dir.rglob("*.tiff"))
        print(f"Found {len(tiff_files)} tiles")
        
        for tile_path in tqdm(tiff_files, desc="Processing tiles"):
            crops = process_sen12mscr_tile(tile_path, config)
            all_crops.extend(crops)
        
        print(f"Generated {len(all_crops)} crops")
        
        # Partition by ROI
        partition = partition_by_roi(
            [c['metadata'] for c in all_crops],
            train_ratio=data_config['train_ratio'],
            val_ratio=data_config['val_ratio'],
            test_ratio=data_config['test_ratio'],
            seed=config['hardware']['seed']
        )
        
        # Save splits
        for split_name, indices in partition.items():
            if split_name == 'roi_splits':
                continue
            split_crops = [all_crops[i] for i in indices]
            save_processed_data(split_crops, processed_dir / split_name, split_name)
            print(f"Saved {len(split_crops)} crops to {split_name}")
        
        # Save partition info
        with open(processed_dir / "partition_info.json", 'w') as f:
            json.dump(partition['roi_splits'], f, indent=2)
        
        print("Processing complete!")


if __name__ == "__main__":
    main()