#!/usr/bin/env python3
"""
EcoRestore Gen Model Architecture
==================================

Conditional DDPM (Denoising Diffusion Probabilistic Model) for cloud removal.
Supports three variants:
- A: Basic conditional DDPM on RGB tiles
- B: + Explicit spatial conditioning by cloud mask
- C: + Preservation loss outside clouds
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class ModelConfig:
    image_size: int = 128
    in_channels: int = 3
    out_channels: int = 3
    base_channels: int = 128
    channel_mult: List[int] = None
    num_res_blocks: int = 2
    attention_resolutions: List[int] = None
    dropout: float = 0.1
    use_scale_shift_norm: bool = True
    resblock_updown: bool = True
    use_fp16: bool = False
    condition_on_mask: bool = True
    mask_channels: int = 1
    condition_on_image: bool = True
    learn_sigma: bool = False
    
    def __post_init__(self):
        if self.channel_mult is None:
            self.channel_mult = [1, 2, 4, 8]
        if self.attention_resolutions is None:
            self.attention_resolutions = [16, 8]


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


def normalization(channels: int) -> nn.GroupNorm:
    return GroupNorm32(32, channels)


def conv_nd(dims: int, *args, **kwargs) -> nn.Module:
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"Unsupported dimensions: {dims}")


def avg_pool_nd(dims: int, *args, **kwargs) -> nn.Module:
    if dims == 1:
        return nn.AvgPool1d(*args, **kwargs)
    elif dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    elif dims == 3:
        return nn.AvgPool3d(*args, **kwargs)
    raise ValueError(f"Unsupported dimensions: {dims}")


def zero_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.detach().zero_()
    return module


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 1):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.norm = normalization(channels)
        self.qkv = conv_nd(2, channels, channels * 3, 1)
        self.proj = zero_module(conv_nd(2, channels, channels, 1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, *spatial = x.shape
        x_in = x
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(b, 3 * c, -1)
        q, k, v = qkv.chunk(3, dim=1)
        
        scale = 1 / math.sqrt(math.sqrt(c // self.num_heads))
        q = q * scale
        k = k * scale
        
        q = q.reshape(b * self.num_heads, -1, q.shape[2])
        k = k.reshape(b * self.num_heads, -1, k.shape[2])
        v = v.reshape(b * self.num_heads, -1, v.shape[2])
        
        attn = torch.einsum("bct,bcs->bts", q, k)
        attn = attn.softmax(dim=-1)
        
        out = torch.einsum("bts,bcs->bct", attn, v)
        out = out.reshape(b, c, *spatial)
        out = self.proj(out)
        return (x_in + out).reshape(b, c, *spatial)


class ResBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: int = None,
        use_scale_shift_norm: bool = False,
        up: bool = False,
        down: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_scale_shift_norm = use_scale_shift_norm
        
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(2, channels, self.out_channels, 3, padding=1),
        )
        
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels if use_scale_shift_norm else self.out_channels),
        )
        
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(conv_nd(2, self.out_channels, self.out_channels, 3, padding=1)),
        )
        
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = conv_nd(2, channels, self.out_channels, 1)
        
        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False)
            self.x_upd = Upsample(channels, False)
        elif down:
            self.h_upd = Downsample(channels, False)
            self.x_upd = Downsample(channels, False)
        else:
            self.h_upd = self.x_upd = nn.Identity()
    
    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.updown:
            h = self.in_layers[:-1](x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = self.in_layers[-1](h)
        else:
            h = self.in_layers(x)
        
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = emb_out.chunk(2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        
        return self.skip_connection(x) + h


class Upsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool):
        super().__init__()
        self.channels = channels
        self.use_conv = use_conv
        if use_conv:
            self.conv = conv_nd(2, channels, channels, 3, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool):
        super().__init__()
        self.channels = channels
        self.use_conv = use_conv
        if use_conv:
            self.conv = conv_nd(2, channels, channels, 3, stride=2, padding=1)
        else:
            self.pool = avg_pool_nd(2, 2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_conv:
            return self.conv(x)
        return self.pool(x)


class UNetModel(nn.Module):
    """
    U-Net model for conditional diffusion.
    Supports conditioning on cloud mask and partial observation.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Input channels: image + condition (mask + partial observation)
        in_ch = config.in_channels
        if config.condition_on_mask:
            in_ch += config.mask_channels
        if config.condition_on_image:
            in_ch += config.in_channels  # partial/cloudy observation
        
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels * 2 if config.learn_sigma else config.out_channels
        self.base_channels = config.base_channels
        
        time_embed_dim = config.base_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(config.base_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        
        # Input projection
        self.input_blocks = nn.ModuleList([
            conv_nd(2, in_ch, config.base_channels, 3, padding=1)
        ])
        
        # Downsampling path
        ch = config.base_channels
        input_block_chans = [ch]
        ds = 1
        
        for level, mult in enumerate(config.channel_mult):
            for _ in range(config.num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        config.dropout,
                        out_channels=config.base_channels * mult,
                        use_scale_shift_norm=config.use_scale_shift_norm,
                    )
                ]
                ch = config.base_channels * mult
                if ds in config.attention_resolutions:
                    layers.append(AttentionBlock(ch))
                self.input_blocks.append(nn.Sequential(*layers))
                input_block_chans.append(ch)
            
            if level != len(config.channel_mult) - 1:
                self.input_blocks.append(
                    nn.Sequential(Downsample(ch, config.resblock_updown))
                )
                input_block_chans.append(ch)
                ds *= 2
        
        # Middle block
        self.middle_block = nn.Sequential(
            ResBlock(ch, time_embed_dim, config.dropout, use_scale_shift_norm=config.use_scale_shift_norm),
            AttentionBlock(ch),
            ResBlock(ch, time_embed_dim, config.dropout, use_scale_shift_norm=config.use_scale_shift_norm),
        )
        
        # Upsampling path
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(config.channel_mult))[::-1]:
            for i in range(config.num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        config.dropout,
                        out_channels=config.base_channels * mult,
                        use_scale_shift_norm=config.use_scale_shift_norm,
                    )
                ]
                ch = config.base_channels * mult
                if ds in config.attention_resolutions:
                    layers.append(AttentionBlock(ch))
                if level > 0 and i == config.num_res_blocks:
                    layers.append(Upsample(ch, config.resblock_updown))
                    ds //= 2
                self.output_blocks.append(nn.Sequential(*layers))
        
        # Output projection
        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(2, config.base_channels, self.out_channels, 3, padding=1)),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        cloud_mask: Optional[torch.Tensor] = None,
        cloudy_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Noisy image (B, C, H, W)
            timesteps: Diffusion timesteps (B,)
            cloud_mask: Binary cloud mask (B, 1, H, W) - 1 = cloud
            cloudy_image: Partial observation (B, C, H, W)
        """
        # Build conditional input
        cond_inputs = [x]
        if self.config.condition_on_mask and cloud_mask is not None:
            cond_inputs.append(cloud_mask)
        if self.config.condition_on_image and cloudy_image is not None:
            cond_inputs.append(cloudy_image)
        
        h = torch.cat(cond_inputs, dim=1)
        
        # Time embedding
        emb = self.time_embed(timestep_embedding(timesteps, self.config.base_channels))
        
        # Downsampling
        hs = []
        for module in self.input_blocks:
            if not isinstance(module, nn.Sequential):
                h = module(h)
            # Handle ResBlock which needs emb
            if isinstance(module, nn.Sequential):
                for layer in module:
                    if isinstance(layer, ResBlock):
                        h = layer(h, emb)
                    else:
                        h = layer(h)
            hs.append(h)
        
        # Middle
        for layer in self.middle_block:
            if isinstance(layer, ResBlock):
                h = layer(h, emb)
            else:
                h = layer(h)
        
        # Upsampling
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            for layer in module:
                if isinstance(layer, ResBlock):
                    h = layer(h, emb)
                else:
                    h = layer(h)
        
        return self.out(h)


def create_model(config_dict: dict) -> UNetModel:
    """Factory function to create model from config dict."""
    import dataclasses
    valid_fields = {f.name for f in dataclasses.fields(ModelConfig)}
    model_kwargs = {k: v for k, v in config_dict.get('model', {}).items() if k in valid_fields}
    model_config = ModelConfig(**model_kwargs)
    return UNetModel(model_config)


# Diffusion utilities
def get_named_beta_schedule(schedule_name: str, num_diffusion_timesteps: int) -> np.ndarray:
    """Get beta schedule for diffusion."""
    if schedule_name == "linear":
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise ValueError(f"Unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps: int, alpha_bar: callable) -> np.ndarray:
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), 0.999))
    return np.array(betas, dtype=np.float64)


class GaussianDiffusion:
    """Gaussian Diffusion process for DDPM."""
    
    def __init__(
        self,
        model: UNetModel,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        loss_type: str = "mse",
        device: str = "cpu",
    ):
        self.model = model
        self.num_timesteps = num_timesteps
        self.loss_type = loss_type
        self.device = device
        
        betas = get_named_beta_schedule(beta_schedule, num_timesteps)
        betas = torch.from_numpy(betas).float().to(device)
        
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1.0 - betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(self.alphas, dim=0))
        self.register_buffer("alphas_cumprod_prev", F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0))
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(self.alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - self.alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / self.alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / self.alphas_cumprod - 1))
        
        # Posterior
        posterior_variance = betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer("posterior_mean_coef1", betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))
        self.register_buffer("posterior_mean_coef2", (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod))
    
    def register_buffer(self, name: str, tensor: torch.Tensor):
        setattr(self, name, tensor)
    
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """Forward diffusion: q(x_t | x_0)"""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def q_posterior_mean_variance(self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        """Posterior q(x_{t-1} | x_t, x_0)"""
        posterior_mean = (
            self.posterior_mean_coef1[t].view(-1, 1, 1, 1) * x_start +
            self.posterior_mean_coef2[t].view(-1, 1, 1, 1) * x_t
        )
        posterior_variance = self.posterior_variance[t].view(-1, 1, 1, 1)
        posterior_log_variance = self.posterior_log_variance_clipped[t].view(-1, 1, 1, 1)
        return posterior_mean, posterior_variance, posterior_log_variance
    
    def p_mean_variance(self, x_t: torch.Tensor, t: torch.Tensor, cloud_mask: torch.Tensor = None, cloudy_image: torch.Tensor = None):
        """Model prediction for reverse process"""
        model_output = self.model(x_t, t, cloud_mask, cloudy_image)
        
        if self.model.config.learn_sigma:
            model_output, model_var_values = torch.chunk(model_output, 2, dim=1)
            min_log = self.posterior_log_variance_clipped[t].view(-1, 1, 1, 1)
            max_log = torch.log(self.betas[t]).view(-1, 1, 1, 1)
            frac = (model_var_values + 1) / 2
            model_log_variance = frac * max_log + (1 - frac) * min_log
            model_variance = torch.exp(model_log_variance)
        else:
            model_variance = self.posterior_variance[t].view(-1, 1, 1, 1)
            model_log_variance = self.posterior_log_variance_clipped[t].view(-1, 1, 1, 1)
        
        # Predict x_0
        pred_xstart = (
            self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1) * x_t -
            self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1) * model_output
        )
        pred_xstart = pred_xstart.clamp(-1, 1)
        
        model_mean, _, _ = self.q_posterior_mean_variance(pred_xstart, x_t, t)
        return model_mean, model_variance, model_log_variance, pred_xstart
    
    def p_sample(self, x_t: torch.Tensor, t: torch.Tensor, cloud_mask: torch.Tensor = None, cloudy_image: torch.Tensor = None):
        """Single denoising step"""
        model_mean, _, model_log_variance, _ = self.p_mean_variance(x_t, t, cloud_mask, cloudy_image)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().view(-1, 1, 1, 1)
        return model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
    
    def p_sample_loop(self, shape: tuple, cloud_mask: torch.Tensor = None, cloudy_image: torch.Tensor = None, progress: bool = True):
        """Full sampling loop"""
        device = self.device
        img = torch.randn(shape, device=device)
        
        indices = list(range(self.num_timesteps))[::-1]
        if progress:
            from tqdm import tqdm
            indices = tqdm(indices, desc="Sampling")
        
        for i in indices:
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            img = self.p_sample(img, t, cloud_mask, cloudy_image)
        
        return img
    
    def ddim_sample_loop(self, shape: tuple, cloud_mask: torch.Tensor = None, cloudy_image: torch.Tensor = None, 
                         ddim_steps: int = 250, eta: float = 0.0, progress: bool = True):
        """DDIM sampling for faster inference"""
        device = self.device
        img = torch.randn(shape, device=device)
        
        # DDIM timestep sequence
        c = max(1, self.num_timesteps // ddim_steps)
        ddim_timesteps = list(range(0, self.num_timesteps, c))[::-1]
        ddim_timesteps_prev = ddim_timesteps[1:] + [-1]
        
        if progress:
            from tqdm import tqdm
            ddim_timesteps = tqdm(ddim_timesteps, desc="DDIM Sampling")
        
        for i, (t, t_prev) in enumerate(zip(ddim_timesteps, ddim_timesteps_prev)):
            t_tensor = torch.full((shape[0],), t, device=device, dtype=torch.long)
            t_prev_tensor = torch.full((shape[0],), max(t_prev, 0), device=device, dtype=torch.long)
            
            # Predict x_0
            model_output = self.model(img, t_tensor, cloud_mask, cloudy_image)
            if self.model.config.learn_sigma:
                model_output = model_output[:, :self.model.config.out_channels]
            
            alpha_t = self.alphas_cumprod[t]
            alpha_prev = self.alphas_cumprod[max(t_prev, 0)] if t_prev >= 0 else torch.tensor(1.0, device=device)
            
            pred_x0 = (img - torch.sqrt(1 - alpha_t) * model_output) / torch.sqrt(alpha_t)
            pred_x0 = pred_x0.clamp(-1, 1)
            
            # DDIM update
            if t_prev >= 0:
                sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev))
                dir_xt = torch.sqrt(1 - alpha_prev - sigma ** 2) * model_output
                noise = torch.randn_like(img) if t > 0 else torch.zeros_like(img)
                img = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + sigma * noise
            else:
                img = pred_x0
        
        return img
    
    def training_losses(self, x_start: torch.Tensor, t: torch.Tensor, cloud_mask: torch.Tensor = None, cloudy_image: torch.Tensor = None, 
                        preservation_weight: float = 0.0, use_preservation_loss: bool = False):
        """Compute training losses"""
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)
        
        model_output = self.model(x_t, t, cloud_mask, cloudy_image)
        
        if self.model.config.learn_sigma:
            model_output = model_output[:, :self.model.config.out_channels]
        
        # Standard diffusion loss
        if self.loss_type == "mse":
            loss = F.mse_loss(model_output, noise, reduction="none").mean(dim=[1, 2, 3])
        elif self.loss_type == "l1":
            loss = F.l1_loss(model_output, noise, reduction="none").mean(dim=[1, 2, 3])
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        losses = {"diffusion": loss}
        
        # Preservation loss (Variant C): enforce consistency outside clouds
        if use_preservation_loss and preservation_weight > 0 and cloud_mask is not None:
            # Predict x_0
            pred_x0 = (
                self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1) * x_t -
                self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1) * model_output
            ).clamp(-1, 1)
            
            # Loss only on non-cloud regions
            non_cloud_mask = 1.0 - cloud_mask
            preservation_loss = F.l1_loss(pred_x0 * non_cloud_mask, x_start * non_cloud_mask, reduction="none")
            preservation_loss = preservation_loss.mean(dim=[1, 2, 3]) / (non_cloud_mask.mean(dim=[1, 2, 3]) + 1e-8)
            losses["preservation"] = preservation_weight * preservation_loss
            losses["total"] = loss + losses["preservation"]
        else:
            losses["total"] = loss
        
        return losses


def create_diffusion(config_dict: dict, model: UNetModel) -> GaussianDiffusion:
    """Factory function to create diffusion from config."""
    diffusion_config = config_dict.get('model', {})
    training_config = config_dict.get('training', {})
    
    return GaussianDiffusion(
        model=model,
        num_timesteps=diffusion_config.get('diffusion_steps', 1000),
        beta_schedule=diffusion_config.get('noise_schedule', 'cosine'),
        loss_type=diffusion_config.get('loss_type', 'mse'),
        device=config_dict.get('hardware', {}).get('device', 'cuda') if __import__('torch').cuda.is_available() else 'cpu',
    )


if __name__ == "__main__":
    # Test model creation
    config = {
        'model': {
            'image_size': 128,
            'in_channels': 3,
            'out_channels': 3,
            'base_channels': 128,
            'channel_mult': [1, 2, 4, 8],
            'num_res_blocks': 2,
            'attention_resolutions': [16, 8],
            'dropout': 0.1,
            'use_scale_shift_norm': True,
            'resblock_updown': True,
            'condition_on_mask': True,
            'condition_on_image': True,
        }
    }
    
    model = create_model(config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Test forward
    x = torch.randn(2, 3, 128, 128)
    t = torch.randint(0, 1000, (2,))
    mask = torch.randint(0, 2, (2, 1, 128, 128)).float()
    cloudy = torch.randn(2, 3, 128, 128)
    
    out = model(x, t, mask, cloudy)
    print(f"Output shape: {out.shape}")