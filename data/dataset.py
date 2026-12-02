#!/usr/bin/env python3
"""
EcoRestore Gen Dataset Classes
===============================

PyTorch Dataset for cloud removal with conditional diffusion.
Supports both controlled and realistic evaluation protocols.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2


class EcoRestoreDataset(Dataset):
    """
    Dataset for EcoRestore Gen.
    
    Returns:
        - image: Clear/reference image (C, H, W) in [0, 1]
        - cloudy_image: Cloudy image (C, H, W) in [0, 1]
        - cloud_mask: Binary cloud mask (1, H, W) where 1=cloud
        - metadata: Dict with crop info
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        crop_size: int = 128,
        augment: bool = True,
        protocol: str = 'controlled',  # 'controlled' or 'realistic'
        cloud_coverage_range: Tuple[float, float] = (0.0, 1.0),
        return_metadata: bool = False
    ):
        self.data_dir = Path(data_dir) / split
        self.split = split
        self.crop_size = crop_size
        self.augment = augment and split == 'train'
        self.protocol = protocol
        self.cloud_coverage_range = cloud_coverage_range
        self.return_metadata = return_metadata
        
        # Load metadata index
        metadata_path = self.data_dir / f"{split}_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
        else:
            # Fallback: scan NPZ files
            self.metadata = self._scan_npz_files()
        
        # Filter by cloud coverage
        self.metadata = [
            m for m in self.metadata
            if cloud_coverage_range[0] <= m.get('cloud_coverage', 0) <= cloud_coverage_range[1]
        ]
        
        # Augmentation pipeline
        if self.augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
            ], additional_targets={'cloudy': 'image', 'mask': 'mask'})
        else:
            self.transform = None
        
        self.to_tensor = ToTensorV2()
    
    def _scan_npz_files(self) -> List[Dict]:
        """Scan directory for NPZ files and extract metadata."""
        metadata = []
        for npz_file in sorted(self.data_dir.glob("*.npz")):
            try:
                data = np.load(npz_file)
                meta = {k: data[k].item() if data[k].ndim == 0 else data[k] 
                       for k in data.keys() if k not in ['image', 'mask']}
                meta['filepath'] = str(npz_file)
                metadata.append(meta)
            except Exception as e:
                print(f"Error reading {npz_file}: {e}")
        return metadata
    
    def __len__(self) -> int:
        return len(self.metadata)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        meta = self.metadata[idx]
        
        # Load data
        if 'filepath' in meta:
            filepath = meta['filepath']
        else:
            filepath = self.data_dir / f"{self.split}_{idx:06d}.npz"
        
        data = np.load(filepath)
        image = data['image'].astype(np.float32)  # (H, W, C) clear/reference
        cloud_mask = data['mask'].astype(np.float32)  # (H, W)
        
        # Generate cloudy image based on protocol
        if self.protocol == 'controlled':
            # Controlled: overlay real cloud on clear image
            # For controlled protocol, we need a clear reference and a cloud pattern
            # Here we simulate by using the cloud_mask as opacity
            cloudy_image = self._apply_cloud_mask(image, cloud_mask)
        else:
            # Realistic: the image IS the cloudy image, we need a separate clear reference
            # This assumes we have paired data (cloudy, clear) - for realistic protocol
            # For now, treat loaded image as cloudy and generate synthetic clear
            cloudy_image = image
            # In realistic protocol, clear reference would come from different date
            # This is a placeholder - actual implementation needs paired data
            image = self._inpaint_clouds_simple(cloudy_image, cloud_mask)
        
        # Apply augmentations
        if self.transform:
            transformed = self.transform(image=image, cloudy=cloudy_image, mask=cloud_mask)
            image = transformed['image']
            cloudy_image = transformed['cloudy']
            cloud_mask = transformed['mask']
        
        # Convert to tensors
        image = self.to_tensor(image=image)['image']  # (C, H, W)
        cloudy_image = self.to_tensor(image=cloudy_image)['image']
        cloud_mask = torch.from_numpy(cloud_mask).unsqueeze(0).float()  # (1, H, W)
        
        # Ensure correct range [0, 1]
        image = torch.clamp(image, 0, 1)
        cloudy_image = torch.clamp(cloudy_image, 0, 1)
        cloud_mask = torch.clamp(cloud_mask, 0, 1)
        
        result = {
            'clear': image,
            'cloudy': cloudy_image,
            'mask': cloud_mask,
        }
        
        if self.return_metadata:
            result['metadata'] = meta
        
        return result
    
    def _apply_cloud_mask(self, clear_image: np.ndarray, cloud_mask: np.ndarray) -> np.ndarray:
        """
        Apply cloud mask to clear image to simulate cloudy observation.
        Cloud = white/bright, with some transparency.
        """
        h, w = cloud_mask.shape
        cloudy = clear_image.copy()
        
        # Cloud color (bright, slightly bluish)
        cloud_color = np.array([0.9, 0.9, 1.0], dtype=np.float32)
        
        # Apply with varying opacity based on mask
        for c in range(3):
            cloudy[:, :, c] = (
                clear_image[:, :, c] * (1 - cloud_mask) + 
                cloud_color[c] * cloud_mask * (0.7 + 0.3 * np.random.rand(h, w))
            )
        
        # Add some noise to cloudy regions
        noise = np.random.normal(0, 0.02, (h, w, 3)).astype(np.float32)
        cloudy = cloudy + noise * cloud_mask[:, :, np.newaxis]
        
        return np.clip(cloudy, 0, 1)
    
    def _inpaint_clouds_simple(self, cloudy_image: np.ndarray, cloud_mask: np.ndarray) -> np.ndarray:
        """Simple inpainting for realistic protocol placeholder."""
        # Use OpenCV inpainting or simple interpolation
        # This is a placeholder - replace with actual paired data
        from scipy import ndimage
        clear = cloudy_image.copy()
        for c in range(3):
            channel = clear[:, :, c]
            masked = np.ma.array(channel, mask=cloud_mask.astype(bool))
            # Simple interpolation
            clear[:, :, c] = ndimage.gaussian_filter(channel, sigma=2)
        return clear


class ControlledProtocolDataset(EcoRestoreDataset):
    """
    Controlled evaluation protocol: 
    - Clear reference + real cloud mask/opacity from other tiles
    - Ground truth is exact
    """
    def __init__(self, data_dir: str, split: str = 'test', **kwargs):
        super().__init__(data_dir, split, protocol='controlled', **kwargs)
        # Load separate cloud patterns for overlay
        self.cloud_patterns = self._load_cloud_patterns()
    
    def _load_cloud_patterns(self) -> List[np.ndarray]:
        """Load cloud patterns from other tiles for controlled protocol."""
        # In practice, extract cloud patterns from training tiles
        # For now, return empty - will be populated during data prep
        return []
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Get clear reference
        result = super().__getitem__(idx)
        
        # Overlay with real cloud pattern (if available)
        if len(self.cloud_patterns) > 0:
            pattern_idx = np.random.randint(len(self.cloud_patterns))
            cloud_pattern = self.cloud_patterns[pattern_idx]
            # Resize pattern to match
            if cloud_pattern.shape[:2] != result['clear'].shape[1:]:
                cloud_pattern = self._resize_pattern(cloud_pattern, result['clear'].shape[1:])
            result['cloudy'] = self._apply_cloud_pattern(result['clear'], cloud_pattern)
            result['mask'] = (cloud_pattern > 0.5).float().unsqueeze(0)
        
        return result
    
    def _resize_pattern(self, pattern: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        import cv2
        return cv2.resize(pattern, target_shape[::-1], interpolation=cv2.INTER_LINEAR)
    
    def _apply_cloud_pattern(self, clear: torch.Tensor, pattern: np.ndarray) -> torch.Tensor:
        clear_np = clear.permute(1, 2, 0).numpy()
        cloudy = clear_np * (1 - pattern[:, :, np.newaxis]) + pattern[:, :, np.newaxis]
        return torch.from_numpy(np.clip(cloudy, 0, 1)).permute(2, 0, 1).float()


class RealisticProtocolDataset(EcoRestoreDataset):
    """
    Realistic evaluation protocol:
    - Real cloudy/clear pairs from different dates
    - Ground truth has temporal changes
    """
    def __init__(self, data_dir: str, split: str = 'test', paired_data_path: str = None, **kwargs):
        super().__init__(data_dir, split, protocol='realistic', **kwargs)
        self.paired_data = self._load_paired_data(paired_data_path) if paired_data_path else {}
    
    def _load_paired_data(self, path: str) -> Dict:
        """Load paired cloudy/clear data from JSON or directory."""
        # Expected format: {cloudy_tile: clear_tile, ...}
        with open(path, 'r') as f:
            return json.load(f)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # For realistic protocol, we need actual paired data
        # This is a placeholder implementation
        return super().__getitem__(idx)


def get_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test dataloaders from config."""
    data_config = config['data']
    train_config = config['training']
    hardware_config = config['hardware']
    
    # Training dataset
    train_dataset = EcoRestoreDataset(
        data_dir=data_config['processed_dir'],
        split='train',
        crop_size=data_config['crop_size'],
        augment=True,
        protocol='controlled',
        cloud_coverage_range=(0.0, 1.0)
    )
    
    # Validation dataset
    val_dataset = EcoRestoreDataset(
        data_dir=data_config['processed_dir'],
        split='val',
        crop_size=data_config['crop_size'],
        augment=False,
        protocol='controlled',
        cloud_coverage_range=(0.0, 1.0)
    )
    
    # Test dataset (controlled protocol)
    test_dataset = ControlledProtocolDataset(
        data_dir=data_config['processed_dir'],
        split='test',
        crop_size=data_config['crop_size'],
        augment=False,
        protocol='controlled',
        cloud_coverage_range=(0.0, 1.0)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config['batch_size'],
        shuffle=True,
        num_workers=train_config['num_workers'],
        pin_memory=train_config['pin_memory'],
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config['batch_size'],
        shuffle=False,
        num_workers=train_config['num_workers'],
        pin_memory=train_config['pin_memory']
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=train_config['batch_size'],
        shuffle=False,
        num_workers=train_config['num_workers'],
        pin_memory=train_config['pin_memory']
    )
    
    return train_loader, val_loader, test_loader


def get_coverage_dataloaders(config: dict) -> Dict[str, DataLoader]:
    """Create dataloaders for each cloud coverage bin."""
    data_config = config['data']
    train_config = config['training']
    
    loaders = {}
    for i, (low, high) in enumerate(data_config['cloud_coverage_bins']):
        name = f"coverage_{int(low*100)}_{int(high*100)}"
        dataset = EcoRestoreDataset(
            data_dir=data_config['processed_dir'],
            split='test',
            crop_size=data_config['crop_size'],
            augment=False,
            protocol='controlled',
            cloud_coverage_range=(low, high)
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=train_config['batch_size'],
            shuffle=False,
            num_workers=train_config['num_workers'],
            pin_memory=train_config['pin_memory']
        )
    return loaders


if __name__ == "__main__":
    # Test dataset
    import yaml
    config = yaml.safe_load(open("configs/config.yaml"))
    
    dataset = EcoRestoreDataset(
        data_dir=config['data']['processed_dir'],
        split='train',
        crop_size=config['data']['crop_size']
    )
    print(f"Dataset size: {len(dataset)}")
    
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"Clear shape: {sample['clear'].shape}")
        print(f"Cloudy shape: {sample['cloudy'].shape}")
        print(f"Mask shape: {sample['mask'].shape}")
        print(f"Clear range: [{sample['clear'].min():.3f}, {sample['clear'].max():.3f}]")
        print(f"Cloudy range: [{sample['cloudy'].min():.3f}, {sample['cloudy'].max():.3f}]")
        print(f"Mask range: [{sample['mask'].min():.3f}, {sample['mask'].max():.3f}]")