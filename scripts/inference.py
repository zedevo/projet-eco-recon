#!/usr/bin/env python3
"""
EcoRestore Gen Inference Script
================================

Run inference on new cloudy satellite images.
"""

import os
import sys
import argparse
import yaml
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

import torch
import torch.nn.functional as F

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.ddpm import UNetModel, GaussianDiffusion, create_model, create_diffusion


def load_checkpoint(model: UNetModel, checkpoint_path: str, device: torch.device, use_ema: bool = True):
    """Load model checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if use_ema and 'ema_state' in checkpoint:
        ema_state = checkpoint['ema_state']
        for name, param in model.named_parameters():
            if param.requires_grad and name in ema_state['shadow']:
                param.data.copy_(ema_state['shadow'][name])
        print("Loaded EMA weights")
    else:
        model.load_state_dict(checkpoint['model_state'])
        print("Loaded model weights")
    
    return checkpoint


def normalize_image(image: np.ndarray, clip_range: List[float] = [0, 10000]) -> np.ndarray:
    """Normalize Sentinel-2 reflectance to [0, 1]."""
    image = np.clip(image, clip_range[0], clip_range[1])
    image = (image - clip_range[0]) / (clip_range[1] - clip_range[0])
    return image.astype(np.float32)


def denormalize_image(image: np.ndarray, clip_range: List[float] = [0, 10000]) -> np.ndarray:
    """Denormalize from [0, 1] to original range."""
    image = image * (clip_range[1] - clip_range[0]) + clip_range[0]
    return image.astype(np.uint16)


def generate_cloud_mask(image: np.ndarray, threshold: float = 0.2) -> np.ndarray:
    """Simple threshold-based cloud detection."""
    brightness = np.mean(image, axis=2)
    mask = (brightness > threshold).astype(np.float32)
    return mask


def sliding_window_inference(
    model: UNetModel,
    diffusion: GaussianDiffusion,
    image: np.ndarray,
    cloud_mask: np.ndarray,
    crop_size: int = 128,
    stride: int = 64,
    device: torch.device = torch.device('cuda'),
    ddim_steps: int = 250,
) -> np.ndarray:
    """Run inference on large image using sliding window."""
    h, w, c = image.shape
    output = np.zeros_like(image)
    count = np.zeros((h, w), dtype=np.float32)
    
    # Normalize to [-1, 1] for model
    image_norm = image * 2 - 1
    cloudy_tensor = torch.from_numpy(image_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    mask_tensor = torch.from_numpy(cloud_mask).unsqueeze(0).unsqueeze(0).float().to(device)
    
    with torch.no_grad():
        for y in tqdm(range(0, h - crop_size + 1, stride), desc="Inference rows"):
            for x in range(0, w - crop_size + 1, stride):
                # Extract crops
                crop_cloudy = cloudy_tensor[:, :, y:y+crop_size, x:x+crop_size]
                crop_mask = mask_tensor[:, :, y:y+crop_size, x:x+crop_size]
                
                # Skip if no clouds in this crop
                if crop_mask.mean() < 0.01:
                    continue
                
                # Run DDIM sampling
                shape = (1, model.config.out_channels, crop_size, crop_size)
                sample = diffusion.ddim_sample_loop(
                    shape, cloud_mask=crop_mask, cloudy_image=crop_cloudy,
                    ddim_steps=ddim_steps, eta=0.0, progress=False
                )
                
                # Denormalize to [0, 1]
                sample = (sample + 1) / 2
                sample = sample.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # (H, W, C)
                sample = np.clip(sample, 0, 1)
                
                # Accumulate with overlap handling
                output[y:y+crop_size, x:x+crop_size] += sample
                count[y:y+crop_size, x:x+crop_size] += 1
    
    # Average overlapping regions
    count[count == 0] = 1
    output = output / count[:, :, np.newaxis]
    
    # For non-cloud regions, keep original
    non_cloud = (cloud_mask <= 0.5)[:, :, np.newaxis]
    output[non_cloud] = image[non_cloud]
    
    return output


def process_single_image(
    input_path: str,
    output_path: str,
    model: UNetModel,
    diffusion: GaussianDiffusion,
    config: dict,
    device: torch.device,
    cloud_mask_path: Optional[str] = None,
):
    """Process a single GeoTIFF image."""
    crop_size = config['data']['crop_size']
    stride = config['data'].get('stride', crop_size // 2)
    clip_range = config['data']['reflectance_clip']
    cloud_threshold = config['data']['cloud_threshold']
    ddim_steps = config['evaluation']['ddim_steps']
    
    print(f"Processing {input_path}...")
    
    with rasterio.open(input_path) as src:
        # Read RGB bands (assuming B4, B3, B2 = bands 1, 2, 3)
        image = src.read([1, 2, 3])  # Adjust if needed
        image = np.transpose(image, (1, 2, 0))  # (C, H, W) -> (H, W, C)
        profile = src.profile
        
        # Normalize
        image_norm = normalize_image(image, clip_range)
        
        # Generate or load cloud mask
        if cloud_mask_path and Path(cloud_mask_path).exists():
            with rasterio.open(cloud_mask_path) as msrc:
                cloud_mask = msrc.read(1).astype(np.float32)
                cloud_mask = (cloud_mask > 0.5).astype(np.float32)
        else:
            cloud_mask = generate_cloud_mask(image_norm, cloud_threshold)
        
        print(f"Image shape: {image.shape}, Cloud coverage: {cloud_mask.mean()*100:.1f}%")
        
        # Run inference
        restored = sliding_window_inference(
            model, diffusion, image_norm, cloud_mask,
            crop_size=crop_size, stride=stride,
            device=device, ddim_steps=ddim_steps
        )
        
        # Denormalize for saving
        restored_dn = denormalize_image(restored, clip_range)
        
        # Save
        profile.update(dtype=rasterio.uint16, count=3, compress='lzw')
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(restored_dn.transpose(2, 0, 1))
        
        # Also save cloud mask
        mask_path = output_path.replace('.tif', '_cloudmask.tif')
        profile.update(dtype=rasterio.uint8, count=1)
        with rasterio.open(mask_path, 'w', **profile) as dst:
            dst.write((cloud_mask * 255).astype(np.uint8), 1)
        
        print(f"Saved restored image to {output_path}")
        print(f"Saved cloud mask to {mask_path}")


def main():
    parser = argparse.ArgumentParser(description="Run inference on satellite images")
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--variant', type=str, choices=['A', 'B', 'C'], required=True)
    parser.add_argument('--input', type=str, required=True, help='Input GeoTIFF file or directory')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--cloud-mask', type=str, default=None, help='Cloud mask file (optional)')
    parser.add_argument('--ddim-steps', type=int, default=250)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    config['evaluation']['ddim_steps'] = args.ddim_steps
    device = torch.device(args.device)
    
    # Create model
    model_config = config['model']
    if args.variant == 'A':
        model_config['condition_on_mask'] = False
        model_config['condition_on_image'] = True
    elif args.variant == 'B':
        model_config['condition_on_mask'] = True
        model_config['condition_on_image'] = True
    elif args.variant == 'C':
        model_config['condition_on_mask'] = True
        model_config['condition_on_image'] = True
    
    model = create_model(config).to(device)
    diffusion = create_diffusion(config, model)
    
    # Load checkpoint
    load_checkpoint(model, args.checkpoint, device, use_ema=True)
    model.eval()
    
    # Process input
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if input_path.is_file():
        output_file = output_dir / f"restored_{input_path.name}"
        process_single_image(
            str(input_path), str(output_file), model, diffusion, config, device,
            cloud_mask_path=args.cloud_mask
        )
    else:
        # Process all TIFFs in directory
        for tif_file in input_path.glob("*.tif*"):
            output_file = output_dir / f"restored_{tif_file.name}"
            process_single_image(
                str(tif_file), str(output_file), model, diffusion, config, device,
                cloud_mask_path=args.cloud_mask
            )


if __name__ == "__main__":
    main()