"""
Synthetic Data Generation for L-AMRG-SSL
StyleGAN2-based synthetic brain MRI generation with quality validation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import numpy as np
import math
from pathlib import Path
import json

class StyleGANGenerator(nn.Module):
    """StyleGAN2-based generator for synthetic brain MRI."""
    
    def __init__(
        self,
        latent_dim: int = 512,
        num_layers: int = 8,
        img_size: int = 256,
        img_channels: int = 4,  # T1, T1CE, T2, FLAIR
        style_mixing_prob: float = 0.9
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.img_size = img_size
        self.img_channels = img_channels
        self.style_mixing_prob = style_mixing_prob
        
        # Mapping network
        self.mapping = MappingNetwork(latent_dim, num_layers)
        
        # Synthesis network
        self.synthesis = SynthesisNetwork(latent_dim, img_size, img_channels)
        
        self.logger = logging.getLogger(__name__)
    
    def forward(
        self,
        z: torch.Tensor,
        truncation_psi: float = 1.0,
        truncation_cutoff: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate synthetic images.
        
        Args:
            z: Latent codes [B, latent_dim]
            truncation_psi: Truncation strength
            truncation_cutoff: Layer to apply truncation up to
            
        Returns:
            Dictionary with generated images and intermediate results
        """
        
        batch_size = z.size(0)
        
        # Style mixing
        if self.training and torch.rand(1).item() < self.style_mixing_prob:
            z2 = torch.randn_like(z)
            mixing_cutoff = torch.randint(1, self.num_layers, (1,)).item()
        else:
            z2 = None
            mixing_cutoff = None
        
        # Map to style codes
        w = self.mapping(z)
        if z2 is not None:
            w2 = self.mapping(z2)
        else:
            w2 = None
        
        # Apply truncation
        if truncation_psi < 1.0:
            w_avg = self.mapping.w_avg.unsqueeze(0).repeat(batch_size, 1)
            if truncation_cutoff is None:
                truncation_cutoff = self.num_layers
            
            w[:, :truncation_cutoff] = w_avg[:, :truncation_cutoff] + truncation_psi * (
                w[:, :truncation_cutoff] - w_avg[:, :truncation_cutoff]
            )
        
        # Generate images
        images = self.synthesis(w, w2, mixing_cutoff)
        
        return {
            'images': images,
            'w_codes': w,
            'z_codes': z
        }
    
    def generate_random(
        self,
        batch_size: int,
        device: torch.device,
        truncation_psi: float = 0.7
    ) -> torch.Tensor:
        """Generate random synthetic images."""
        
        z = torch.randn(batch_size, self.latent_dim, device=device)
        
        with torch.no_grad():
            outputs = self.forward(z, truncation_psi=truncation_psi)
        
        return outputs['images']

class MappingNetwork(nn.Module):
    """Mapping network to convert noise to style codes."""
    
    def __init__(self, latent_dim: int, num_layers: int):
        super().__init__()
        
        # Mapping layers
        layers = []
        for i in range(8):  # Standard is 8 layers
            layers.extend([
                nn.Linear(latent_dim, latent_dim),
                nn.LeakyReLU(0.2, inplace=True)
            ])
        
        self.mapping = nn.Sequential(*layers)
        
        # Running average of w for truncation
        self.register_buffer('w_avg', torch.zeros(latent_dim))
        self.w_avg_beta = 0.995
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Map noise to style codes."""
        
        w = self.mapping(z)
        
        # Update running average
        if self.training:
            with torch.no_grad():
                w_mean = w.mean(dim=0)
                self.w_avg.lerp_(w_mean, 1 - self.w_avg_beta)
        
        return w

class SynthesisNetwork(nn.Module):
    """Synthesis network for image generation."""
    
    def __init__(self, latent_dim: int, img_size: int, img_channels: int):
        super().__init__()
        
        self.img_size = img_size
        self.img_channels = img_channels
        
        # Calculate number of layers based on image size
        self.num_layers = int(math.log2(img_size)) - 1  # Start from 4x4
        
        # Initial constant
        self.const = nn.Parameter(torch.randn(1, 512, 4, 4, 4))
        
        # Style blocks
        self.blocks = nn.ModuleList()
        in_channels = 512
        
        for i in range(self.num_layers):
            out_channels = min(512, 512 // (2 ** (i // 2)))
            
            self.blocks.append(
                StyleBlock3D(
                    in_channels, out_channels, latent_dim,
                    upsample=(i > 0), is_last=(i == self.num_layers - 1),
                    img_channels=img_channels if i == self.num_layers - 1 else None
                )
            )
            
            in_channels = out_channels
    
    def forward(
        self,
        w: torch.Tensor,
        w2: Optional[torch.Tensor] = None,
        mixing_cutoff: Optional[int] = None
    ) -> torch.Tensor:
        """Synthesize images from style codes."""
        
        batch_size = w.size(0)
        
        # Start with constant
        x = self.const.repeat(batch_size, 1, 1, 1, 1)
        
        # Pass through style blocks
        for i, block in enumerate(self.blocks):
            # Choose style code (for style mixing)
            if w2 is not None and mixing_cutoff is not None and i >= mixing_cutoff:
                style = w2[:, i]
            else:
                style = w[:, i] if w.dim() > 2 else w
            
            x = block(x, style)
        
        return x

class StyleBlock3D(nn.Module):
    """3D Style block for medical imaging."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        style_dim: int,
        upsample: bool = True,
        is_last: bool = False,
        img_channels: Optional[int] = None
    ):
        super().__init__()
        
        self.upsample = upsample
        self.is_last = is_last
        
        if upsample:
            self.upsample_layer = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        
        # Convolution layers
        self.conv1 = ModulatedConv3D(in_channels, out_channels, 3, style_dim)
        
        if not is_last:
            self.conv2 = ModulatedConv3D(out_channels, out_channels, 3, style_dim)
        
        # To RGB (for final layer)
        if is_last and img_channels:
            self.to_rgb = ModulatedConv3D(out_channels, img_channels, 1, style_dim, demodulate=False)
    
    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """Forward pass through style block."""
        
        if self.upsample:
            x = self.upsample_layer(x)
        
        x = self.conv1(x, style)
        
        if not self.is_last:
            x = self.conv2(x, style)
        else:
            # Convert to final image
            x = self.to_rgb(x, style)
            x = torch.tanh(x)  # Normalize to [-1, 1]
        
        return x

class ModulatedConv3D(nn.Module):
    """Modulated 3D convolution with style modulation."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        style_dim: int,
        demodulate: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.demodulate = demodulate
        
        # Convolution weight
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        
        # Style modulation
        self.modulation = nn.Linear(style_dim, in_channels, bias=True)
        
        # Noise input
        self.noise_strength = nn.Parameter(torch.zeros(1))
        
        # Initialize weights
        nn.init.kaiming_normal_(self.weight)
        nn.init.constant_(self.modulation.bias, 1)
    
    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """Forward pass with style modulation."""
        
        batch_size, in_c, d, h, w = x.shape
        
        # Style modulation
        style_mod = self.modulation(style).view(batch_size, 1, in_c, 1, 1, 1)
        
        # Modulate weights
        weight = self.weight * style_mod  # [B, out_c, in_c, k, k, k]
        
        # Demodulation
        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4, 5]) + 1e-8)
            weight = weight * demod.view(batch_size, self.out_channels, 1, 1, 1, 1)
        
        # Reshape for group convolution
        x = x.view(1, batch_size * in_c, d, h, w)
        weight = weight.view(batch_size * self.out_channels, in_c, self.kernel_size, self.kernel_size, self.kernel_size)
        
        # Apply convolution
        x = F.conv3d(x, weight, padding=self.kernel_size // 2, groups=batch_size)
        x = x.view(batch_size, self.out_channels, x.size(2), x.size(3), x.size(4))
        
        # Add noise
        if self.training:
            noise = torch.randn(batch_size, 1, x.size(2), x.size(3), x.size(4), device=x.device)
            x = x + noise * self.noise_strength
        
        return x

class QualityValidator(nn.Module):
    """Quality validation for synthetic medical images."""
    
    def __init__(self, feature_dim: int = 256):
        super().__init__()
        
        # Feature extractor for quality assessment
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(4, 32, 3, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(128, feature_dim)
        )
        
        # Quality heads
        self.quality_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.realism_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Validate quality of synthetic images.
        
        Args:
            images: Synthetic images [B, 4, D, H, W]
            
        Returns:
            Dictionary with quality scores
        """
        
        features = self.feature_extractor(images)
        
        quality_score = self.quality_head(features)
        realism_score = self.realism_head(features)
        
        return {
            'quality_score': quality_score,
            'realism_score': realism_score,
            'features': features
        }

class AnatomicalRealism(nn.Module):
    """Anatomical realism checker for brain MRI."""
    
    def __init__(self):
        super().__init__()
        
        # Brain region segmentation network (simplified)
        self.segmenter = nn.Sequential(
            nn.Conv3d(4, 16, 3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(16, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(32, 8, 1),  # 8 anatomical regions
            nn.Softmax(dim=1)
        )
        
        # Expected region proportions (rough estimates)
        self.register_buffer('expected_proportions', torch.tensor([
            0.15,  # Background
            0.25,  # Gray matter
            0.20,  # White matter
            0.05,  # CSF
            0.10,  # Ventricles
            0.10,  # Skull
            0.10,  # Other tissues
            0.05   # Pathological regions
        ]))
    
    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Check anatomical realism of synthetic brain MRI.
        
        Args:
            images: Brain MRI images [B, 4, D, H, W]
            
        Returns:
            Dictionary with realism metrics
        """
        
        # Segment brain regions
        segmentation = self.segmenter(images)  # [B, 8, D, H, W]
        
        # Calculate region proportions
        proportions = segmentation.mean(dim=[2, 3, 4])  # [B, 8]
        
        # Compare with expected proportions
        proportion_diff = torch.abs(proportions - self.expected_proportions.unsqueeze(0))
        anatomical_score = 1.0 - proportion_diff.mean(dim=1)  # [B]
        
        # Check for unrealistic artifacts
        intensity_range = images.max(dim=[2, 3, 4])[0] - images.min(dim=[2, 3, 4])[0]
        intensity_score = torch.sigmoid(2.0 - intensity_range.mean(dim=1))  # Penalize extreme ranges
        
        # Overall realism score
        realism_score = (anatomical_score + intensity_score) / 2.0
        
        return {
            'realism_score': realism_score,
            'anatomical_score': anatomical_score,
            'intensity_score': intensity_score,
            'region_proportions': proportions,
            'segmentation': segmentation
        }

class SyntheticDataGenerator:
    """Main synthetic data generation controller."""
    
    def __init__(
        self,
        generator_checkpoint: Optional[str] = None,
        device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        quality_threshold: float = 0.8
    ):
        self.device = device
        self.quality_threshold = quality_threshold
        self.logger = logging.getLogger(__name__)
        
        # Initialize generator
        self.generator = StyleGANGenerator()
        
        # Load checkpoint if provided
        if generator_checkpoint and Path(generator_checkpoint).exists():
            self.load_generator(generator_checkpoint)
        else:
            self.logger.warning("No generator checkpoint provided. Using randomly initialized generator.")
        
        # Quality validators
        self.quality_validator = QualityValidator()
        self.anatomical_checker = AnatomicalRealism()
        
        # Move to device
        self.generator.to(device)
        self.quality_validator.to(device)
        self.anatomical_checker.to(device)
    
    def generate_batch(
        self,
        batch_size: int,
        truncation_psi: float = 0.7,
        validate_quality: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Generate a batch of synthetic brain MRI images.
        
        Args:
            batch_size: Number of images to generate
            truncation_psi: Truncation strength for diversity control
            validate_quality: Whether to validate image quality
            
        Returns:
            Dictionary with synthetic images and quality metrics
        """
        
        self.generator.eval()
        
        with torch.no_grad():
            # Generate images
            synthetic_images = self.generator.generate_random(
                batch_size, self.device, truncation_psi
            )
            
            results = {'images': synthetic_images}
            
            if validate_quality:
                # Quality validation
                quality_results = self.quality_validator(synthetic_images)
                anatomical_results = self.anatomical_checker(synthetic_images)
                
                # Filter high-quality images
                quality_mask = (
                    (quality_results['quality_score'] > self.quality_threshold) &
                    (anatomical_results['realism_score'] > self.quality_threshold)
                ).squeeze()
                
                if quality_mask.sum() > 0:
                    results.update({
                        'quality_scores': quality_results['quality_score'][quality_mask],
                        'realism_scores': anatomical_results['realism_score'][quality_mask],
                        'filtered_images': synthetic_images[quality_mask],
                        'quality_rate': quality_mask.float().mean()
                    })
                else:
                    self.logger.warning("No images passed quality threshold")
                    results.update({
                        'quality_scores': quality_results['quality_score'],
                        'realism_scores': anatomical_results['realism_score'],
                        'filtered_images': torch.empty(0, *synthetic_images.shape[1:], device=self.device),
                        'quality_rate': torch.tensor(0.0)
                    })
        
        return results
    
    def load_generator(self, checkpoint_path: str):
        """Load generator from checkpoint."""
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            if 'generator_state_dict' in checkpoint:
                self.generator.load_state_dict(checkpoint['generator_state_dict'])
            else:
                self.generator.load_state_dict(checkpoint)
            
            self.logger.info(f"Loaded generator from {checkpoint_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to load generator: {e}")
    
    def save_generator(self, checkpoint_path: str):
        """Save generator checkpoint."""
        
        checkpoint = {
            'generator_state_dict': self.generator.state_dict(),
            'quality_threshold': self.quality_threshold
        }
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Saved generator to {checkpoint_path}")
    
    def generate_dataset(
        self,
        num_samples: int,
        output_dir: str,
        batch_size: int = 16,
        truncation_psi: float = 0.7
    ) -> Dict[str, Any]:
        """
        Generate a complete synthetic dataset.
        
        Args:
            num_samples: Total number of samples to generate
            output_dir: Directory to save the dataset
            batch_size: Batch size for generation
            truncation_psi: Truncation strength
            
        Returns:
            Dataset generation statistics
        """
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        generated_samples = 0
        quality_samples = 0
        batch_idx = 0
        
        dataset_info = {
            'num_samples': num_samples,
            'truncation_psi': truncation_psi,
            'quality_threshold': self.quality_threshold,
            'batches': []
        }
        
        while generated_samples < num_samples:
            current_batch_size = min(batch_size, num_samples - generated_samples)
            
            # Generate batch
            batch_results = self.generate_batch(
                current_batch_size, truncation_psi, validate_quality=True
            )
            
            # Save high-quality samples
            quality_images = batch_results['filtered_images']
            
            if quality_images.size(0) > 0:
                batch_path = output_path / f"batch_{batch_idx:04d}.pt"
                torch.save(quality_images.cpu(), batch_path)
                
                batch_info = {
                    'batch_id': batch_idx,
                    'num_samples': quality_images.size(0),
                    'quality_rate': batch_results['quality_rate'].item(),
                    'avg_quality_score': batch_results['quality_scores'].mean().item(),
                    'avg_realism_score': batch_results['realism_scores'].mean().item()
                }
                
                dataset_info['batches'].append(batch_info)
                quality_samples += quality_images.size(0)
                
                self.logger.info(f"Batch {batch_idx}: {quality_images.size(0)} quality samples")
            
            generated_samples += current_batch_size
            batch_idx += 1
        
        # Save dataset info
        info_path = output_path / "dataset_info.json"
        with open(info_path, 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        final_stats = {
            'total_generated': generated_samples,
            'quality_samples': quality_samples,
            'overall_quality_rate': quality_samples / generated_samples,
            'num_batches': batch_idx
        }
        
        self.logger.info(f"Dataset generation complete: {quality_samples}/{generated_samples} quality samples")
        
        return final_stats

# Utility functions
def load_synthetic_generator(checkpoint_path: str, device: Optional[torch.device] = None) -> SyntheticDataGenerator:
    """Load synthetic data generator from checkpoint."""
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    return SyntheticDataGenerator(checkpoint_path, device)

def create_synthetic_dataset_config(
    num_samples: int = 1000,
    quality_threshold: float = 0.8,
    truncation_psi: float = 0.7,
    batch_size: int = 16
) -> Dict[str, Any]:
    """Create configuration for synthetic dataset generation."""
    
    return {
        'num_samples': num_samples,
        'quality_threshold': quality_threshold,
        'truncation_psi': truncation_psi,
        'batch_size': batch_size,
        'validation_enabled': True,
        'anatomical_checking': True
    }
