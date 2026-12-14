#!/usr/bin/env python3
"""
Local Multi-Season SEN12MS-CR Processing Script
================================================
Run this on your LOCAL MACHINE (not Kaggle) where FTP may work.
Processes all 4 seasons with improved pipeline:
- s2cloudless masks (13-band)
- Paired clear/cloudy tiles by patch ID
- Official SEN12MS-CR ROI splits
- [-1, 1] scaling (clip at 2000)
- Metadata CSV + partition_info.json

Usage:
    python process_local.py --data-dir /path/to/EcoRestore_Gen/data --out-dir /path/to/output --rois-per-season 6
"""

import os
import sys
import json
import shutil
import subprocess
import tarfile
import csv
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict

import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

try:
    from s2cloudless import S2PixelCloudDetector
    HAS_S2CLOUDLESS = True
except ImportError:
    HAS_S2CLOUDLESS = False
    print("Warning: s2cloudless not installed. Run: pip install s2cloudless")

# ============================================================
# CONFIGURATION
# ============================================================

SEASON_MAP = {
    'spring': '1158',
    'summer': '1868',
    'fall': '1970',
    'winter': '2017'
}

BASE_URL = "ftp://m1554803:m1554803@dataserv.ub.tum.de/"

# Official SEN12MS-CR splits (from dataset authors)
OFFICIAL_SPLITS = {
    'spring': {'test': ['s2_106', 's2_123', 's2_140', 's2_31', 's2_44'],
               'val':  ['s2_17'],
               'train_pool': ['s2_114', 's2_126', 's2_143', 's2_119', 's2_56', 's2_73',
                            's2_85', 's2_100', 's2_121', 's2_127', 's2_139', 's2_142']},
    'summer': {'test': ['s2_119', 's2_73'],
               'val':  ['s2_19', 's2_127', 's2_17', 's2_80'],
               'train_pool': ['s2_36', 's2_56', 's2_85', 's2_100', 's2_114', 's2_126',
                            's2_139', 's2_135', 's2_40', 's2_133', 's2_55', 's2_113',
                            's2_123', 's2_143', 's2_146', 's2_93', 's2_125', 's2_89',
                            's2_120', 's2_121', 's2_140', 's2_95', 's2_102', 's2_7',
                            's2_11', 's2_132', 's2_15', 's2_137', 's2_4', 's2_27',
                            's2_147', 's2_86', 's2_47']},
    'fall':   {'test': ['s2_139'],
               'val':  ['s2_65'],
               'train_pool': ['s2_21', 's2_35', 's2_40', 's2_57', 's2_71', 's2_82',
                            's2_83', 's2_91', 's2_112', 's2_116', 's2_119', 's2_128',
                            's2_132', 's2_133', 's2_135', 's2_142', 's2_144', 's2_149']},
    'winter': {'test': ['s2_108', 's2_63'],
               'val':  ['s2_22', 's2_107', 's2_130', 's2_84'],
               'train_pool': ['s2_8', 's2_25', 's2_32', 's2_49', 's2_61', 's2_69',
                            's2_75', 's2_103', 's2_115', 's2_116', 's2_117', 's2_140',
                            's2_146']}
}

CROP_SIZE = 128
PATCH_SIZE = 256
OVERLAP = 0.5
STRIDE_256 = int(PATCH_SIZE * (1 - OVERLAP))  # 128
STRIDE_128 = CROP_SIZE // 2  # 64
NORMALIZE_METHOD = 'resnet'  # clip at 2000 -> [-1, 1]
ROIS_PER_SEASON = 6

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def create_cloud_detector():
    if not HAS_S2CLOUDLESS:
        return None
    return S2PixelCloudDetector(
        threshold=0.4, all_bands=True, average_over=4, dilation_size=2
    )


def generate_cloud_mask_s2cloudless(image_13band: np.ndarray, detector) -> np.ndarray:
    """Generate cloud mask using s2cloudless (expects 13-band image H,W,13)."""
    if detector is None:
        # Fallback: brightness threshold on RGB
        rgb = image_13band[:, :, [3, 2, 1]]
        brightness = np.mean(rgb, axis=2)
        return (brightness > 0.2).astype(np.uint8)
    
    img_norm = np.clip(image_13band, 0, 10000) / 10000.0
    img_input = img_norm[None, ...]  # (1, H, W, 13)
    cloud_prob = detector.get_cloud_probability_maps(img_input)[0, ...]
    cloud_prob[cloud_prob < 0.5] = 0
    cloud_prob = gaussian_filter(cloud_prob, sigma=2).astype(np.float32)
    return (cloud_prob > 0.5).astype(np.uint8)


def normalize_reflectance(image: np.ndarray, method: str = 'resnet') -> np.ndarray:
    """Normalize Sentinel-2 reflectance."""
    image = np.clip(image, 0, 10000).astype(np.float32)
    if method == 'resnet':
        image = image / 2000.0          # [0, 5]
        image = (image / 5.0) * 2.0 - 1.0  # [-1, 1]
    else:
        image = image / 10000.0         # [0, 1]
    return image


def extract_patches_256_then_128(
    clear_rgb: np.ndarray,
    cloudy_rgb: np.ndarray,
    cloud_mask: np.ndarray,
    patch_size: int = PATCH_SIZE,
    overlap: float = OVERLAP,
    crop_size: int = CROP_SIZE,
    min_valid_ratio: float = 0.1
) -> List[Dict]:
    """Extract 256x256 patches with 50% overlap, then 128x128 sub-crops."""
    h, w = clear_rgb.shape[:2]
    stride_256 = int(patch_size * (1 - overlap))
    stride_128 = crop_size // 2
    crops = []
    patch_id = 0
    
    for y in range(0, h - patch_size + 1, stride_256):
        for x in range(0, w - patch_size + 1, stride_256):
            patch_clear = clear_rgb[y:y+patch_size, x:x+patch_size]
            patch_cloudy = cloudy_rgb[y:y+patch_size, x:x+patch_size]
            patch_mask = cloud_mask[y:y+patch_size, x:x+patch_size]
            
            for cy in range(0, patch_size - crop_size + 1, stride_128):
                for cx in range(0, patch_size - crop_size + 1, stride_128):
                    c_clear = patch_clear[cy:cy+crop_size, cx:cx+crop_size]
                    c_cloudy = patch_cloudy[cy:cy+crop_size, cx:cx+crop_size]
                    c_mask = patch_mask[cy:cy+crop_size, cx:cx+crop_size]
                    
                    valid_ratio = 1.0 - np.mean(c_mask)
                    if valid_ratio < min_valid_ratio:
                        continue
                    
                    cloud_cov = float(np.mean(c_mask))
                    
                    crops.append({
                        'clear': c_clear,
                        'cloudy': c_cloudy,
                        'mask': c_mask,
                        'metadata': {
                            'patch_id': patch_id,
                            'x_256': x, 'y_256': y,
                            'x_128': cx, 'y_128': cy,
                            'patch_size': patch_size,
                            'crop_size': crop_size,
                            'cloud_coverage': cloud_cov,
                            'valid_ratio': valid_ratio
                        }
                    })
            patch_id += 1
    return crops


def select_rois(season: str, n: int = ROIS_PER_SEASON) -> list:
    """Select n ROIs: prioritize official test, then val, then train pool."""
    splits = OFFICIAL_SPLITS[season]
    selected = []
    for roi in splits['test']:
        if len(selected) >= n:
            break
        selected.append(('test', roi))
    for roi in splits['val']:
        if len(selected) >= n:
            break
        selected.append(('val', roi))
    for roi in splits['train_pool']:
        if len(selected) >= n:
            break
        selected.append(('train', roi))
    return selected


def download_season_archives(season: str, raw_dir: Path) -> bool:
    """Download clear + cloudy archives for a season via FTP."""
    prefix = SEASON_MAP[season]
    clear_arch = f'ROIs{prefix}_{season}_s2.tar.gz'
    cloudy_arch = f'ROIs{prefix}_{season}_s2_cloudy.tar.gz'
    
    success = True
    for arch_name in [clear_arch, cloudy_arch]:
        arch_path = raw_dir / arch_name
        if arch_path.exists():
            print(f'  {arch_name} already exists, skipping download')
            continue
        
        url = BASE_URL + arch_name
        print(f'  Downloading {arch_name}...')
        # Use wget with passive FTP, resume, retries
        result = subprocess.run([
            'wget', '-c', '--timeout=60', '--tries=3', '--passive-ftp',
            '-P', str(raw_dir), url
        ], capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f'  FAILED: {result.stderr}')
            success = False
        else:
            print(f'  Downloaded {arch_name}')
    return success


def extract_archives(season: str, raw_dir: Path):
    """Extract and clean up season archives."""
    prefix = SEASON_MAP[season]
    for arch_name in [f'ROIs{prefix}_{season}_s2.tar.gz', f'ROIs{prefix}_{season}_s2_cloudy.tar.gz']:
        arch_path = raw_dir / arch_name
        if arch_path.exists():
            print(f'  Extracting {arch_name}...')
            with tarfile.open(arch_path, 'r:gz') as tf:
                tf.extractall(raw_dir)
            arch_path.unlink()  # delete archive after extract


def process_roi(
    roi_clear_dir: Path,
    roi_cloudy_dir: Path,
    cloud_detector,
    season: str,
    roi_name: str
) -> List[Dict]:
    """Process all paired tiles in one ROI directory."""
    all_crops = []
    
    clear_tiles = list(roi_clear_dir.rglob('*.tif')) + list(roi_clear_dir.rglob('*.tiff'))
    cloudy_tiles = list(roi_cloudy_dir.rglob('*.tif')) + list(roi_cloudy_dir.rglob('*.tiff'))
    
    # Index cloudy tiles by patch ID
    cloudy_by_patch = {}
    for ct in cloudy_tiles:
        stem = ct.stem
        if '_p' in stem:
            patch_id = stem.split('_p')[-1]
            cloudy_by_patch[patch_id] = ct
    
    for clear_tile in clear_tiles:
        stem = clear_tile.stem
        if '_p' not in stem:
            continue
        patch_id = stem.split('_p')[-1]
        cloudy_tile = cloudy_by_patch.get(patch_id)
        if cloudy_tile is None:
            continue
        
        try:
            with rasterio.open(clear_tile) as src_clear, rasterio.open(cloudy_tile) as src_cloudy:
                # Read all 13 bands
                clear_13 = np.transpose(src_clear.read(), (1, 2, 0))      # (H, W, 13)
                cloudy_13 = np.transpose(src_cloudy.read(), (1, 2, 0))
                
                # Cloud mask from cloudy 13-band
                cloud_mask = generate_cloud_mask_s2cloudless(cloudy_13, cloud_detector)
                
                # Extract RGB (B4, B3, B2 = indices 3, 2, 1)
                clear_rgb = clear_13[:, :, [3, 2, 1]]
                cloudy_rgb = cloudy_13[:, :, [3, 2, 1]]
                
                # Normalize to [-1, 1]
                clear_rgb = normalize_reflectance(clear_rgb, NORMALIZE_METHOD)
                cloudy_rgb = normalize_reflectance(cloudy_rgb, NORMALIZE_METHOD)
                
                # Extract 256->128 crops
                crops = extract_patches_256_then_128(clear_rgb, cloudy_rgb, cloud_mask)
                
                for c in crops:
                    c['metadata'].update({
                        'roi': f'{season}_{roi_name}',
                        'season': season,
                        'source_clear': str(clear_tile),
                        'source_cloudy': str(cloudy_tile),
                    })
                all_crops.extend(crops)
        except Exception as e:
            print(f'    Error processing {clear_tile}: {e}')
    
    return all_crops


def save_processed_data(crops_data: List[Dict], output_dir: Path, split: str, metadata_csv_path: Path):
    """Save crops as NPZ + update metadata CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    csv_exists = metadata_csv_path.exists()
    csv_file = open(metadata_csv_path, 'a', newline='')
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow([
            'split', 'roi', 'season', 'patch_id', 'patch_x', 'patch_y',
            'crop_x', 'crop_y', 'crop_size', 'cloud_coverage', 'valid_ratio',
            'source_clear', 'source_cloudy', 'npz_filename'
        ])
    
    for i, crop_data in enumerate(crops_data):
        filename = f'{split}_{i:06d}.npz'
        filepath = output_dir / filename
        meta = crop_data['metadata']
        np.savez_compressed(
            filepath,
            clear=crop_data['clear'],
            cloudy=crop_data['cloudy'],
            mask=crop_data['mask'],
            **meta
        )
        csv_writer.writerow([
            split, meta['roi'], meta['season'], meta['patch_id'],
            meta['x_256'], meta['y_256'], meta['x_128'], meta['y_128'],
            meta['crop_size'], meta['cloud_coverage'], meta['valid_ratio'],
            meta['source_clear'], meta['source_cloudy'], filename
        ])
    csv_file.close()
    
    # JSON index
    metadata = [c['metadata'] for c in crops_data]
    with open(output_dir / f'{split}_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)


# ============================================================
# MAIN
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Process SEN12MS-CR locally')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Path to EcoRestore_Gen/data directory (contains raw/)')
    parser.add_argument('--out-dir', type=str, required=True,
                       help='Output directory for processed crops')
    parser.add_argument('--rois-per-season', type=int, default=ROIS_PER_SEASON,
                       help='Number of ROIs per season (default: 6)')
    parser.add_argument('--seasons', nargs='+', default=['spring', 'summer', 'fall', 'winter'],
                       help='Seasons to process')
    parser.add_argument('--skip-download', action='store_true',
                       help='Skip download, only process existing raw data')
    parser.add_argument('--skip-extract', action='store_true',
                       help='Skip extraction, assume already extracted')
    args = parser.parse_args()
    
    global ROIS_PER_SEASON
    ROIS_PER_SEASON = args.rois_per_season
    
    data_dir = Path(args.data_dir)
    raw_dir = data_dir / 'raw'
    out_dir = Path(args.out_dir)
    
    if not raw_dir.exists():
        print(f'ERROR: Raw data directory not found: {raw_dir}')
        sys.exit(1)
    
    # Verify winter raw exists
    winter_clear = raw_dir / 'ROIs2017_winter_s2'
    winter_cloudy = raw_dir / 'ROIs2017_winter_s2_cloudy'
    if not winter_clear.exists() or not winter_cloudy.exists():
        print(f'ERROR: Winter raw data not found in {raw_dir}')
        sys.exit(1)
    
    print(f'Data dir: {data_dir}')
    print(f'Output dir: {out_dir}')
    print(f'Seasons: {args.seasons}')
    print(f'ROIs per season: {args.rois_per_season}')
    
    # Clean output
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    
    metadata_csv = out_dir / 'metadata.csv'
    if metadata_csv.exists():
        metadata_csv.unlink()
    
    # Cloud detector
    cloud_detector = create_cloud_detector()
    if cloud_detector:
        print('Using s2cloudless for cloud detection')
    else:
        print('WARNING: s2cloudless not available, using threshold fallback')
    
    # Process each season
    all_splits = defaultdict(list)
    
    for season in args.seasons:
        print(f'\n=== {season.upper()} ===')
        
        if season != 'winter':
            # Download & extract other seasons
            if not args.skip_download:
                if not download_season_archives(season, raw_dir):
                    print(f'  WARNING: Download failed for {season}, skipping...')
                    continue
            if not args.skip_extract:
                extract_archives(season, raw_dir)
        
        # Select ROIs
        selected = select_rois(season, args.rois_per_season)
        print(f'  Selected ROIs: {selected}')
        
        # Process each ROI
        prefix = SEASON_MAP[season]
        clear_base = raw_dir / f'ROIs{prefix}_{season}_s2'
        cloudy_base = raw_dir / f'ROIs{prefix}_{season}_s2_cloudy'
        
        if not clear_base.exists() or not cloudy_base.exists():
            print(f'  Raw data not found for {season}, skipping...')
            continue
        
        for split_tag, roi_name in selected:
            roi_clear = clear_base / roi_name
            roi_cloudy = cloudy_base / roi_name.replace('s2_', 's2_cloudy_')
            
            if not roi_clear.exists() or not roi_cloudy.exists():
                print(f'  {roi_name}: missing folder, skipping')
                continue
            
            print(f'  Processing {roi_name} -> {split_tag}')
            crops = process_roi(roi_clear, roi_cloudy, cloud_detector, season, roi_name.replace('s2_', ''))
            
            for c in crops:
                c['metadata']['split'] = split_tag
            all_splits[split_tag].extend(crops)
            print(f'    -> {len(crops)} crops')
        
        # Clean up raw for non-winter seasons to save space
        if season != 'winter':
            shutil.rmtree(clear_base, ignore_errors=True)
            shutil.rmtree(cloudy_base, ignore_errors=True)
            print(f'  {season} raw cleaned up')
    
    # Save all splits
    for split_name, crops in all_splits.items():
        if crops:
            save_processed_data(crops, out_dir / split_name, split_name, metadata_csv)
            print(f'Saved {len(crops)} crops to {split_name}/')
        else:
            print(f'WARNING: No crops for {split_name}')
    
    # Partition info
    partition_info = {}
    for split in ['train', 'val', 'test']:
        split_dir = out_dir / split
        rois = set()
        for f in split_dir.glob('*.npz'):
            try:
                rois.add(str(np.load(f)['roi']))
            except:
                pass
        partition_info[split] = sorted(list(rois))
    
    with open(out_dir / 'partition_info.json', 'w') as f:
        json.dump(partition_info, f, indent=2)
    
    print(f'\n=== DONE ===')
    print(f'Output: {out_dir}')
    for k, v in partition_info.items():
        print(f'  {k}: {len(v)} ROIs - {v}')

if __name__ == '__main__':
    main()