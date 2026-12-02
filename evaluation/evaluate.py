#!/usr/bin/env python3
"""
EcoRestore Gen Evaluation Script
=================================

Evaluates trained models on both controlled and realistic protocols.
Computes metrics: PSNR, SSIM, LPIPS, preservation error, classifier agreement, diversity, uncertainty.
"""

import os
import sys
import argparse
import yaml
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import lpips

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.ddpm import UNetModel, GaussianDiffusion, create_model, create_diffusion
from data.dataset import EcoRestoreDataset, ControlledProtocolDataset, RealisticProtocolDataset, get_coverage_dataloaders


@dataclass
class EvaluationConfig:
    batch_size: int = 16
    num_samples: int = 5  # For uncertainty estimation
    ddim_steps: int = 250
    ddim_eta: float = 0.0
    device: str = "cuda"
    save_images: bool = True
    output_dir: str = "./evaluation_results"


class Evaluator:
    def __init__(self, config: dict, checkpoint_path: str, variant: str):
        self.config = config
        self.variant = variant
        self.device = torch.device(config['hardware']['device'])
        self.eval_config = EvaluationConfig(**config.get('evaluation', {}))
        
        # Setup output directory
        self.output_dir = Path(self.eval_config.output_dir) / f"variant_{variant}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load model
        self._load_model(checkpoint_path)
        
        # Initialize LPIPS
        self.lpips_fn = lpips.LPIPS(net='alex').to(self.device)
        
        # Load EuroSAT classifier for downstream evaluation
        self._load_eurosat_classifier()
    
    def _load_model(self, checkpoint_path: str):
        """Load trained model from checkpoint."""
        self.model = create_model(self.config).to(self.device)
        self.diffusion = create_diffusion(self.config, self.model)
        
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load EMA weights if available
        if 'ema_state' in checkpoint:
            ema_state = checkpoint['ema_state']
            # Apply EMA shadow weights
            for name, param in self.model.named_parameters():
                if param.requires_grad and name in ema_state['shadow']:
                    param.data.copy_(ema_state['shadow'][name])
        else:
            self.model.load_state_dict(checkpoint['model_state'])
        
        self.model.eval()
        print(f"Model loaded (step: {checkpoint.get('step', 'unknown')})")
    
    def _load_eurosat_classifier(self):
        """Load EuroSAT land cover classifier."""
        eurosat_config = self.config.get('evaluation', {}).get('eurosat', {})
        classifier_path = eurosat_config.get('model_path', './checkpoints/eurosat_classifier.pth')
        
        # For now, use a simple ResNet trained on EuroSAT
        # In practice, you'd load a pre-trained EuroSAT classifier
        self.eurosat_classifier = None
        if Path(classifier_path).exists():
            import torchvision.models as models
            self.eurosat_classifier = models.resnet18(pretrained=False)
            self.eurosat_classifier.fc = nn.Linear(self.eurosat_classifier.fc.in_features, 10)
            self.eurosat_classifier.load_state_dict(torch.load(classifier_path, map_location=self.device))
            self.eurosat_classifier.to(self.device).eval()
            print("EuroSAT classifier loaded")
        else:
            print(f"EuroSAT classifier not found at {classifier_path}, skipping downstream evaluation")
    
    @torch.no_grad()
    def evaluate_batch(self, clear: torch.Tensor, cloudy: torch.Tensor, mask: torch.Tensor) -> Dict:
        """Evaluate a single batch."""
        batch_size = clear.shape[0]
        
        # Generate multiple samples for uncertainty/diversity
        all_samples = []
        for _ in range(self.eval_config.num_samples):
            shape = (batch_size, self.model.config.out_channels, 
                     self.model.config.image_size, self.model.config.image_size)
            samples = self.diffusion.ddim_sample_loop(
                shape, cloud_mask=mask, cloudy_image=cloudy,
                ddim_steps=self.eval_config.ddim_steps,
                eta=self.eval_config.ddim_eta,
                progress=False
            )
            all_samples.append(samples)
        
        # Stack samples: (num_samples, B, C, H, W)
        all_samples = torch.stack(all_samples, dim=0)
        
        # Mean prediction
        mean_pred = all_samples.mean(dim=0)
        
        # Denormalize from [-1, 1] to [0, 1]
        clear_np = ((clear + 1) / 2).clamp(0, 1).cpu().numpy()
        cloudy_np = ((cloudy + 1) / 2).clamp(0, 1).cpu().numpy()
        mask_np = mask.clamp(0, 1).cpu().numpy()
        pred_np = ((mean_pred + 1) / 2).clamp(0, 1).cpu().numpy()
        samples_np = ((all_samples + 1) / 2).clamp(0, 1).cpu().numpy()
        
        # Compute metrics per image
        metrics = {
            'psnr': [],
            'ssim': [],
            'lpips': [],
            'preservation_error': [],
            'classifier_agreement': [],
            'diversity': [],
            'uncertainty': [],
        }
        
        for i in range(batch_size):
            # Cloud region metrics
            cloud_region = mask_np[i, 0] > 0.5
            clear_region = mask_np[i, 0] <= 0.5
            
            # PSNR/SSIM in cloudy regions
            if cloud_region.any():
                pred_cloud = pred_np[i][:, cloud_region]
                clear_cloud = clear_np[i][:, cloud_region]
                
                # PSNR
                mse = np.mean((pred_cloud - clear_cloud) ** 2)
                if mse > 0:
                    metrics['psnr'].append(20 * np.log10(1.0 / np.sqrt(mse)))
                else:
                    metrics['psnr'].append(100.0)
                
                # SSIM (per channel, then average)
                ssim_vals = []
                for c in range(3):
                    ssim_vals.append(ssim(
                        clear_cloud[c], pred_cloud[c], 
                        data_range=1.0, channel_axis=None
                    ))
                metrics['ssim'].append(np.mean(ssim_vals))
                
                # LPIPS
                pred_tensor = torch.from_numpy(pred_np[i:i+1]).to(self.device)
                clear_tensor = torch.from_numpy(clear_np[i:i+1]).to(self.device)
                lpips_val = self.lpips_fn(pred_tensor * 2 - 1, clear_tensor * 2 - 1).item()
                metrics['lpips'].append(lpips_val)
            else:
                metrics['psnr'].append(np.nan)
                metrics['ssim'].append(np.nan)
                metrics['lpips'].append(np.nan)
            
            # Preservation error (outside clouds)
            if clear_region.any():
                pred_clear = pred_np[i][:, clear_region]
                clear_clear = clear_np[i][:, clear_region]
                pres_error = np.mean(np.abs(pred_clear - clear_clear))
                metrics['preservation_error'].append(pres_error)
            else:
                metrics['preservation_error'].append(np.nan)
            
            # Classifier agreement (downstream task)
            if self.eurosat_classifier is not None:
                # Resize to 64x64 for EuroSAT classifier
                import torchvision.transforms.functional as TF
                pred_resized = TF.resize(torch.from_numpy(pred_np[i:i+1]), (64, 64))
                clear_resized = TF.resize(torch.from_numpy(clear_np[i:i+1]), (64, 64))
                
                pred_logits = self.eurosat_classifier(pred_resized.to(self.device))
                clear_logits = self.eurosat_classifier(clear_resized.to(self.device))
                
                pred_class = pred_logits.argmax(dim=1)
                clear_class = clear_logits.argmax(dim=1)
                agreement = (pred_class == clear_class).float().mean().item()
                metrics['classifier_agreement'].append(agreement)
            else:
                metrics['classifier_agreement'].append(np.nan)
            
            # Diversity (LPIPS between samples)
            if self.eval_config.num_samples > 1:
                sample_lpips = []
                for s1 in range(self.eval_config.num_samples):
                    for s2 in range(s1 + 1, self.eval_config.num_samples):
                        samp1 = torch.from_numpy(samples_np[s1, i:i+1]).to(self.device)
                        samp2 = torch.from_numpy(samples_np[s2, i:i+1]).to(self.device)
                        sample_lpips.append(self.lpips_fn(samp1 * 2 - 1, samp2 * 2 - 1).item())
                metrics['diversity'].append(np.mean(sample_lpips) if sample_lpips else np.nan)
            else:
                metrics['diversity'].append(np.nan)
            
            # Uncertainty (pixel-wise variance across samples)
            if self.eval_config.num_samples > 1:
                pixel_var = np.var(samples_np[:, i], axis=0)  # (C, H, W)
                # Average variance in cloud regions
                if cloud_region.any():
                    cloud_var = np.mean(pixel_var[:, cloud_region])
                    metrics['uncertainty'].append(cloud_var)
                else:
                    metrics['uncertainty'].append(np.nan)
            else:
                metrics['uncertainty'].append(np.nan)
        
        return metrics
    
    def evaluate_dataset(self, dataloader: DataLoader, protocol: str) -> Dict:
        """Evaluate on a full dataset."""
        all_metrics = {k: [] for k in ['psnr', 'ssim', 'lpips', 'preservation_error', 
                                        'classifier_agreement', 'diversity', 'uncertainty']}
        
        for batch in tqdm(dataloader, desc=f"Evaluating {protocol}"):
            clear = batch['clear'].to(self.device)
            cloudy = batch['cloudy'].to(self.device)
            mask = batch['mask'].to(self.device)
            
            batch_metrics = self.evaluate_batch(clear, cloudy, mask)
            
            for k, v in batch_metrics.items():
                all_metrics[k].extend(v)
        
        # Aggregate (ignore NaN)
        results = {}
        for k, v in all_metrics.items():
            v_array = np.array(v)
            valid = v_array[~np.isnan(v_array)]
            if len(valid) > 0:
                results[f'{k}_mean'] = float(np.mean(valid))
                results[f'{k}_std'] = float(np.std(valid))
                results[f'{k}_median'] = float(np.median(valid))
            else:
                results[f'{k}_mean'] = np.nan
                results[f'{k}_std'] = np.nan
                results[f'{k}_median'] = np.nan
        
        return results
    
    def evaluate_by_coverage(self) -> Dict:
        """Evaluate separately for each cloud coverage bin."""
        coverage_loaders = get_coverage_dataloaders(self.config)
        results = {}
        
        for name, loader in coverage_loaders.items():
            print(f"\nEvaluating {name}...")
            results[name] = self.evaluate_dataset(loader, name)
        
        return results
    
    def run_full_evaluation(self) -> Dict:
        """Run complete evaluation: controlled, realistic, and by coverage."""
        all_results = {}
        
        # Controlled protocol
        print("\n=== Controlled Protocol Evaluation ===")
        all_results['controlled'] = self.evaluate_dataset(self.test_loader, 'controlled')
        
        # Realistic protocol (if available)
        # Would need RealisticProtocolDataset with paired data
        
        # By coverage
        print("\n=== Coverage Analysis ===")
        all_results['by_coverage'] = self.evaluate_by_coverage()
        
        # Save results
        output_file = self.output_dir / "evaluation_results.json"
        with open(output_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {output_file}")
        
        # Print summary
        self._print_summary(all_results)
        
        return all_results
    
    def _print_summary(self, results: Dict):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        for protocol, metrics in results.items():
            if protocol == 'by_coverage':
                continue
            print(f"\n{protocol.upper()}:")
            for k, v in metrics.items():
                if 'mean' in k:
                    print(f"  {k}: {v:.4f}")
        
        print("\nBY COVERAGE:")
        for cov_name, metrics in results.get('by_coverage', {}).items():
            print(f"  {cov_name}:")
            for k, v in metrics.items():
                if 'mean' in k:
                    print(f"    {k}: {v:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate EcoRestore Gen model")
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--variant', type=str, choices=['A', 'B', 'C'], required=True)
    parser.add_argument('--output', type=str, default='./evaluation_results')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    config['evaluation']['output_dir'] = args.output
    
    # Set seed
    torch.manual_seed(config['hardware']['seed'])
    np.random.seed(config['hardware']['seed'])
    
    evaluator = Evaluator(config, args.checkpoint, args.variant)
    evaluator.run_full_evaluation()


if __name__ == "__main__":
    main()