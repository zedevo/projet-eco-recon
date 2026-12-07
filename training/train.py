#!/usr/bin/env python3
"""
EcoRestore Gen Training Script
===============================

Trains conditional DDPM for cloud removal with three variants:
- A: Basic conditional DDPM
- B: + Explicit spatial conditioning by cloud mask
- C: + Preservation loss outside clouds

Features:
- Mixed precision training
- EMA (Exponential Moving Average)
- Checkpointing with resume support
- WandB logging (optional)
- Gradient accumulation
- Cosine LR schedule with warmup
"""

import os
import sys
import argparse
import yaml
import json
import time
import numpy as np
import math
from pathlib import Path
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.ddpm import UNetModel, ModelConfig, GaussianDiffusion, create_model, create_diffusion
from data.dataset import get_dataloaders, EcoRestoreDataset


@dataclass
class TrainState:
    step: int = 0
    epoch: int = 0
    best_val_loss: float = float('inf')
    model_state: dict = None
    ema_state: dict = None
    optimizer_state: dict = None
    scaler_state: dict = None
    config: dict = None


class EMA:
    """Exponential Moving Average for model weights."""
    
    def __init__(self, model: nn.Module, decay: float = 0.9999, start_step: int = 0):
        self.decay = decay
        self.start_step = start_step
        self.shadow = {}
        self.backup = {}
        self.step = 0
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, model: nn.Module):
        self.step += 1
        if self.step < self.start_step:
            return
        
        decay = min(self.decay, (1 + self.step) / (10 + self.step))
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(decay).add_(param.data, alpha=1 - decay)
    
    def apply_shadow(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])
    
    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}
    
    def state_dict(self) -> dict:
        return {
            'decay': self.decay,
            'start_step': self.start_step,
            'step': self.step,
            'shadow': {k: v.clone() for k, v in self.shadow.items()},
        }
    
    def load_state_dict(self, state: dict):
        self.decay = state['decay']
        self.start_step = state['start_step']
        self.step = state['step']
        self.shadow = state['shadow']


class Trainer:
    def __init__(self, config: dict, variant: str = 'A'):
        self.config = config
        self.variant = variant  # 'A', 'B', or 'C'
        self.device = torch.device(config['hardware']['device'])
        
        # Setup variant-specific config
        self._setup_variant_config()
        
        # Initialize model, diffusion, data
        self._setup_model()
        self._setup_data()
        self._setup_optimizer()
        self._setup_logging()
        
        # Training state
        self.state = TrainState()
        self.scaler = GradScaler(enabled=config['training']['mixed_precision'])
        
        # Resume if checkpoint provided
        if config['training']['resume_from']:
            self.load_checkpoint(config['training']['resume_from'])
    
    def _setup_variant_config(self):
        """Configure model based on variant."""
        model_config = self.config['model']
        
        if self.variant == 'A':
            # Basic conditional DDPM
            model_config['condition_on_mask'] = False
            model_config['condition_on_image'] = True
            self.use_preservation_loss = False
            self.preservation_weight = 0.0
        elif self.variant == 'B':
            # + Explicit spatial conditioning by mask
            model_config['condition_on_mask'] = True
            model_config['condition_on_image'] = True
            self.use_preservation_loss = False
            self.preservation_weight = 0.0
        elif self.variant == 'C':
            # + Preservation loss outside clouds
            model_config['condition_on_mask'] = True
            model_config['condition_on_image'] = True
            self.use_preservation_loss = True
            self.preservation_weight = model_config.get('preservation_loss_weight', 1.0)
        else:
            raise ValueError(f"Unknown variant: {self.variant}")
        
        print(f"Variant {self.variant}: mask_conditioning={model_config['condition_on_mask']}, "
              f"image_conditioning={model_config['condition_on_image']}, "
              f"preservation_loss={self.use_preservation_loss}")
    
    def _setup_model(self):
        self.model = create_model(self.config).to(self.device)
        self.diffusion = create_diffusion(self.config, self.model)
        
        # EMA model
        ema_config = self.config['training']
        self.ema = EMA(
            self.model,
            decay=ema_config['ema_rate'],
            start_step=ema_config['ema_start_step']
        )
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model parameters: {total_params/1e6:.2f}M total, {trainable_params/1e6:.2f}M trainable")
    
    def _setup_data(self):
        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(self.config)
        print(f"Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}")
    
    def _setup_optimizer(self):
        train_config = self.config['training']
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=float(train_config['learning_rate']),
            weight_decay=train_config['weight_decay'],
            betas=(train_config['beta1'], train_config['beta2']),
            eps=float(train_config['eps']),
        )
        
        # LR scheduler
        total_steps = train_config['total_steps']
        warmup_steps = train_config['warmup_steps']
        min_lr = float(train_config['min_lr'])
        
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            if train_config['lr_schedule'] == 'cosine':
                return min_lr / train_config['learning_rate'] + \
                       (1 - min_lr / train_config['learning_rate']) * 0.5 * (1 + math.cos(math.pi * progress))
            elif train_config['lr_schedule'] == 'linear':
                return max(min_lr / train_config['learning_rate'], 1 - progress)
            return 1.0
        
                self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def _setup_logging(self):
        self.log_dir = Path(self.config['logging']['log_dir'])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoint_dir = Path(self.config['training']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_wandb = self.config['logging']['use_wandb']
        if self.use_wandb:
            import wandb
            wandb.init(
                project=self.config['logging']['wandb_project'],
                entity=self.config['logging']['wandb_entity'],
                config=self.config,
                name=f"EcoRestore_Gen_variant_{self.variant}"
            )
        
        self.log_interval = self.config['training']['log_interval']
        self.eval_interval = self.config['training']['eval_interval']
        self.save_interval = self.config['training']['save_interval']
        self.sample_interval = self.config['training']['sample_interval']
    
    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Single training step."""
        self.model.train()
        
        clear = batch['clear'].to(self.device)
        cloudy = batch['cloudy'].to(self.device)
        mask = batch['mask'].to(self.device)
        
        batch_size = clear.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, self.diffusion.num_timesteps, (batch_size,), device=self.device)
        
        # Forward with mixed precision
        with autocast(enabled=self.config['training']['mixed_precision']):
            losses = self.diffusion.training_losses(
                clear, t, mask, cloudy,
                preservation_weight=self.preservation_weight,
                use_preservation_loss=self.use_preservation_loss
            )
            loss = losses['total'].mean()
        
        # Backward
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        
        # Gradient clipping
        if self.config['training']['gradient_clip'] > 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config['training']['gradient_clip']
            )
        
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        
        # EMA update
        self.ema.update(self.model)
        
        # Prepare loss dict for logging
        loss_dict = {k: v.mean().item() for k, v in losses.items()}
        loss_dict['lr'] = self.scheduler.get_last_lr()[0]
        
        return loss_dict
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validation loop."""
        self.model.eval()
        self.ema.apply_shadow(self.model)
        
        val_losses = []
        
        for batch in tqdm(self.val_loader, desc="Validation", leave=False):
            clear = batch['clear'].to(self.device)
            cloudy = batch['cloudy'].to(self.device)
            mask = batch['mask'].to(self.device)
            
            batch_size = clear.shape[0]
            t = torch.randint(0, self.diffusion.num_timesteps, (batch_size,), device=self.device)
            
            with autocast(enabled=self.config['training']['mixed_precision']):
                losses = self.diffusion.training_losses(
                    clear, t, mask, cloudy,
                    preservation_weight=self.preservation_weight,
                    use_preservation_loss=self.use_preservation_loss
                )
                val_losses.append(losses['total'].mean().item())
        
        self.ema.restore(self.model)
        
        return {'val_loss': np.mean(val_losses)}
    
    @torch.no_grad()
    def sample_images(self, num_samples: int = 4) -> Dict[str, torch.Tensor]:
        """Generate sample images for logging."""
        self.model.eval()
        self.ema.apply_shadow(self.model)
        
        # Get a batch from test set
        batch = next(iter(self.test_loader))
        clear = batch['clear'][:num_samples].to(self.device)
        cloudy = batch['cloudy'][:num_samples].to(self.device)
        mask = batch['mask'][:num_samples].to(self.device)
        
        # Sample using DDIM
        shape = (num_samples, self.model.config.out_channels, 
                 self.model.config.image_size, self.model.config.image_size)
        
        samples = self.diffusion.ddim_sample_loop(
            shape, cloud_mask=mask, cloudy_image=cloudy,
            ddim_steps=self.config['evaluation']['ddim_steps'],
            eta=self.config['evaluation']['ddim_eta'],
            progress=False
        )
        
        self.ema.restore(self.model)
        
        # Denormalize from [-1, 1] to [0, 1] for logging
        samples = (samples + 1) / 2
        clear = (clear + 1) / 2
        cloudy = (cloudy + 1) / 2
        
        return {
            'clear': clear.cpu(),
            'cloudy': cloudy.cpu(),
            'mask': mask.cpu(),
            'restored': samples.cpu(),
        }
    
    def save_checkpoint(self, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'step': self.state.step,
            'epoch': self.state.epoch,
            'model_state': self.model.state_dict(),
            'ema_state': self.ema.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'scaler_state': self.scaler.state_dict(),
            'config': self.config,
            'variant': self.variant,
            'best_val_loss': self.state.best_val_loss,
        }
        
        # Save latest
        latest_path = self.checkpoint_dir / f"variant_{self.variant}_latest.pth"
        torch.save(checkpoint, latest_path)
        
        # Save numbered checkpoint
        if self.state.step % self.save_interval == 0:
            step_path = self.checkpoint_dir / f"variant_{self.variant}_step_{self.state.step}.pth"
            torch.save(checkpoint, step_path)
        
        # Save best
        if is_best:
            best_path = self.checkpoint_dir / f"variant_{self.variant}_best.pth"
            torch.save(checkpoint, best_path)
            print(f"Saved best model at step {self.state.step}")
        
        # Cleanup old checkpoints
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Keep only last N checkpoints."""
        keep_last = self.config['training']['keep_last_n']
        checkpoints = sorted(self.checkpoint_dir.glob(f"variant_{self.variant}_step_*.pth"))
        for ckpt in checkpoints[:-keep_last]:
            ckpt.unlink()
    
    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        print(f"Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state'])
        self.ema.load_state_dict(checkpoint['ema_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state'])
        self.scaler.load_state_dict(checkpoint['scaler_state'])
        
        self.state.step = checkpoint['step']
        self.state.epoch = checkpoint['epoch']
        self.state.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        print(f"Resumed from step {self.state.step}, epoch {self.state.epoch}")
    
    def log_metrics(self, metrics: Dict, prefix: str = "train"):
        """Log metrics to console and WandB."""
        # Console
        metric_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        print(f"[{prefix}] Step {self.state.step} | {metric_str}")
        
        # WandB
        if self.use_wandb:
            import wandb
            wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=self.state.step)
    
    def train(self):
        """Main training loop."""
        print(f"Starting training for variant {self.variant}")
        print(f"Total steps: {self.config['training']['total_steps']}")
        
        total_steps = self.config['training']['total_steps']
        
        while self.state.step < total_steps:
            self.state.epoch += 1
            
            for batch in tqdm(self.train_loader, desc=f"Epoch {self.state.epoch}", leave=False):
                # Training step
                losses = self.train_step(batch)
                self.state.step += 1
                
                # Logging
                if self.state.step % self.log_interval == 0:
                    self.log_metrics(losses, "train")
                
                # Validation
                if self.state.step % self.eval_interval == 0:
                    val_metrics = self.validate()
                    self.log_metrics(val_metrics, "val")
                    
                    # Save best
                    is_best = val_metrics['val_loss'] < self.state.best_val_loss
                    if is_best:
                        self.state.best_val_loss = val_metrics['val_loss']
                    self.save_checkpoint(is_best)
                
                # Sampling
                if self.state.step % self.sample_interval == 0:
                    samples = self.sample_images()
                    if self.use_wandb:
                        import wandb
                        import torchvision.utils as vutils
                        
                        # Create grid
                        grid = vutils.make_grid(
                            torch.cat([samples['cloudy'], samples['restored'], samples['clear']], dim=0),
                            nrow=4, normalize=True
                        )
                        wandb.log({"samples": wandb.Image(grid)}, step=self.state.step)
                
                # Check if done
                if self.state.step >= total_steps:
                    break
        
        # Final save
        self.save_checkpoint()
        print("Training complete!")


def main():
    parser = argparse.ArgumentParser(description="Train EcoRestore Gen")
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--variant', type=str, choices=['A', 'B', 'C'], default='A')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    if args.resume:
        config['training']['resume_from'] = args.resume
    
    # Set seed
    torch.manual_seed(config['hardware']['seed'])
    torch.cuda.manual_seed_all(config['hardware']['seed'])
    import numpy as np
    np.random.seed(config['hardware']['seed'])
    
    # Create trainer and train
    trainer = Trainer(config, variant=args.variant)
    trainer.train()


if __name__ == "__main__":
    main()