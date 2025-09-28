"""
Encoder modules for L-AMRG-SSL Framework
Lightweight and efficient encoders for medical imaging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import math

class DepthwiseSeparableConv3D(nn.Module):
    """3D Depthwise Separable Convolution for memory efficiency."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        stride: Union[int, Tuple[int, int, int]] = 1,
        padding: Union[int, Tuple[int, int, int]] = 1,
        bias: bool = False
    ):
        super().__init__()
        
        # Depthwise convolution
        self.depthwise = nn.Conv3d(
            in_channels, in_channels, kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=bias
        )
        
        # Pointwise convolution
        self.pointwise = nn.Conv3d(in_channels, out_channels, 1, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class InvertedResidualBlock3D(nn.Module):
    """3D Inverted Residual Block (MobileNetV2 style) for efficient feature extraction."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Union[int, Tuple[int, int, int]] = 1,
        expansion_factor: int = 6,
        use_residual: bool = True,
        activation: str = "relu6"
    ):
        super().__init__()
        
        self.stride = stride
        self.use_residual = use_residual and stride == 1 and in_channels == out_channels
        hidden_dim = in_channels * expansion_factor
        
        # Activation function
        if activation == "relu6":
            act_fn = nn.ReLU6
        elif activation == "swish":
            act_fn = nn.SiLU
        else:
            act_fn = nn.ReLU
        
        layers = []
        
        # Expansion phase (1x1 conv)
        if expansion_factor != 1:
            layers.extend([
                nn.Conv3d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm3d(hidden_dim),
                act_fn(inplace=True)
            ])
        
        # Depthwise phase
        layers.extend([
            DepthwiseSeparableConv3D(
                hidden_dim if expansion_factor != 1 else in_channels,
                hidden_dim if expansion_factor != 1 else in_channels,
                kernel_size=3,
                stride=stride,
                padding=1
            ),
            nn.BatchNorm3d(hidden_dim if expansion_factor != 1 else in_channels),
            act_fn(inplace=True)
        ])
        
        # Projection phase (1x1 conv)
        layers.extend([
            nn.Conv3d(hidden_dim if expansion_factor != 1 else in_channels, out_channels, 1, bias=False),
            nn.BatchNorm3d(out_channels)
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        else:
            return self.conv(x)

class MobileNetEncoder3D(nn.Module):
    """
    3D MobileNet-inspired encoder for memory-efficient feature extraction.
    Optimized for medical imaging with <2GB VRAM target.
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 32,
        expansion_factor: int = 6,
        num_blocks: List[int] = [1, 2, 3, 4, 3, 3, 1],
        strides: List[int] = [1, 2, 2, 2, 1, 2, 1],
        width_multiplier: float = 1.0,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.dropout_rate = dropout_rate
        
        # Adjust channels based on width multiplier
        def _make_divisible(v: float, divisor: int = 8) -> int:
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        # Initial convolution
        input_channel = _make_divisible(base_channels * width_multiplier)
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, input_channel, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(input_channel),
            nn.ReLU6(inplace=True)
        )
        
        # Inverted residual blocks
        self.blocks = nn.ModuleList()
        
        # Channel progression
        channels = [
            _make_divisible(32 * width_multiplier),
            _make_divisible(16 * width_multiplier),
            _make_divisible(24 * width_multiplier),
            _make_divisible(32 * width_multiplier),
            _make_divisible(64 * width_multiplier),
            _make_divisible(96 * width_multiplier),
            _make_divisible(160 * width_multiplier)
        ]
        
        for i, (num_block, stride) in enumerate(zip(num_blocks, strides)):
            out_channel = channels[i]
            
            for j in range(num_block):
                block_stride = stride if j == 0 else 1
                self.blocks.append(
                    InvertedResidualBlock3D(
                        input_channel, 
                        out_channel,
                        stride=block_stride,
                        expansion_factor=expansion_factor
                    )
                )
                input_channel = out_channel
        
        # Feature dimensions
        self.feature_channels = input_channel
        
        # Adaptive pooling for consistent output
        self.adaptive_pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        # Dropout for regularization
        if dropout_rate > 0:
            self.dropout = nn.Dropout3d(dropout_rate)
        else:
            self.dropout = nn.Identity()
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass returning features at multiple scales.
        
        Args:
            x: Input tensor [B, C, D, H, W]
            
        Returns:
            Dict with features and intermediate activations
        """
        
        # Stem
        x = self.stem(x)
        
        # Store intermediate features
        intermediate_features = []
        
        # Pass through blocks
        for i, block in enumerate(self.blocks):
            x = block(x)
            
            # Store features at key points
            if i in [1, 3, 6]:  # After certain blocks
                intermediate_features.append(x)
        
        # Apply dropout
        x = self.dropout(x)
        
        # Global features through adaptive pooling
        pooled_features = self.adaptive_pool(x)
        
        return {
            'features': x,  # Final feature maps
            'pooled_features': pooled_features,  # Spatially pooled
            'intermediate_features': intermediate_features,
            'feature_dim': self.feature_channels
        }
    
    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return self.feature_channels

class ResolutionEncoder(nn.Module):
    """Resolution-specific encoder that adapts to different spatial scales."""
    
    def __init__(
        self,
        in_channels: int,
        target_resolution: int,
        base_channels: int = 32,
        depth_multiplier: float = 1.0
    ):
        super().__init__()
        
        self.target_resolution = target_resolution
        
        # Adjust depth based on resolution
        if target_resolution <= 32:
            num_layers = max(2, int(3 * depth_multiplier))
        elif target_resolution <= 64:
            num_layers = max(3, int(4 * depth_multiplier))
        else:
            num_layers = max(4, int(5 * depth_multiplier))
        
        # Build encoder layers
        layers = []
        current_channels = in_channels
        
        for i in range(num_layers):
            out_channels = base_channels * (2 ** min(i, 3))  # Cap at 8x base
            
            layers.append(InvertedResidualBlock3D(
                current_channels,
                out_channels,
                stride=2 if i < num_layers - 1 else 1,  # Downsample until last layer
                expansion_factor=4 if target_resolution <= 32 else 6
            ))
            
            current_channels = out_channels
        
        self.encoder = nn.Sequential(*layers)
        self.feature_channels = current_channels
        
        # Resolution-specific pooling
        if target_resolution <= 32:
            pool_size = (2, 2, 2)
        elif target_resolution <= 64:
            pool_size = (3, 3, 3)
        else:
            pool_size = (4, 4, 4)
            
        self.adaptive_pool = nn.AdaptiveAvgPool3d(pool_size)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through resolution-specific encoder."""
        
        features = self.encoder(x)
        pooled = self.adaptive_pool(features)
        
        return {
            'features': features,
            'pooled_features': pooled,
            'feature_dim': self.feature_channels
        }
    
    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return self.feature_channels

class EfficientEncoder(nn.Module):
    """EfficientNet-inspired encoder with compound scaling."""
    
    def __init__(
        self,
        in_channels: int = 4,
        width_coefficient: float = 1.0,
        depth_coefficient: float = 1.0,
        resolution_coefficient: float = 1.0,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        
        # Base configuration
        base_channels = 32
        
        # Compound scaling
        def round_filters(filters: int) -> int:
            """Round number of filters based on width multiplier."""
            multiplier = width_coefficient
            if not multiplier:
                return filters
            divisor = 8
            filters *= multiplier
            new_filters = max(divisor, int(filters + divisor / 2) // divisor * divisor)
            if new_filters < 0.9 * filters:
                new_filters += divisor
            return int(new_filters)
        
        def round_repeats(repeats: int) -> int:
            """Round number of repeats based on depth multiplier."""
            return int(math.ceil(depth_coefficient * repeats))
        
        # Stem
        out_channels = round_filters(base_channels)
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.SiLU(inplace=True)
        )
        
        # MBConv blocks configuration
        blocks_config = [
            # expansion, channels, repeats, stride
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 40, 2, 2],
            [6, 80, 3, 2],
            [6, 112, 3, 1],
            [6, 192, 4, 2],
        ]
        
        # Build blocks
        self.blocks = nn.ModuleList()
        in_ch = out_channels
        
        for expansion, channels, repeats, stride in blocks_config:
            out_ch = round_filters(channels)
            repeats = round_repeats(repeats)
            
            for i in range(repeats):
                self.blocks.append(InvertedResidualBlock3D(
                    in_ch, 
                    out_ch,
                    stride=stride if i == 0 else 1,
                    expansion_factor=expansion
                ))
                in_ch = out_ch
        
        self.feature_channels = in_ch
        
        # Head
        self.head_conv = nn.Sequential(
            nn.Conv3d(in_ch, round_filters(1280), 1, bias=False),
            nn.BatchNorm3d(round_filters(1280)),
            nn.SiLU(inplace=True)
        )
        
        self.feature_channels = round_filters(1280)
        
        # Adaptive pooling
        self.adaptive_pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        
        # Dropout
        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)
        else:
            self.dropout = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through EfficientNet-style encoder."""
        
        # Stem
        x = self.stem(x)
        
        # Blocks with intermediate features
        intermediate_features = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in [1, 3, 5]:  # Collect features at different scales
                intermediate_features.append(x)
        
        # Head
        x = self.head_conv(x)
        x = self.dropout(x)
        
        # Global pooling
        pooled = self.adaptive_pool(x)
        
        return {
            'features': x,
            'pooled_features': pooled,
            'intermediate_features': intermediate_features,
            'feature_dim': self.feature_channels
        }
    
    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return self.feature_channels

class AttentionGatedEncoder(nn.Module):
    """Encoder with attention gating for medical imaging."""
    
    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 32,
        num_attention_blocks: int = 3
    ):
        super().__init__()
        
        self.encoder = MobileNetEncoder3D(
            in_channels=in_channels,
            base_channels=base_channels
        )
        
        # Attention blocks
        self.attention_blocks = nn.ModuleList()
        feature_dim = self.encoder.get_feature_dim()
        
        for _ in range(num_attention_blocks):
            self.attention_blocks.append(
                nn.MultiheadAttention(
                    feature_dim, 
                    num_heads=8, 
                    dropout=0.1, 
                    batch_first=True
                )
            )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with attention."""
        
        # Get base features
        encoder_outputs = self.encoder(x)
        features = encoder_outputs['features']  # [B, C, D, H, W]
        
        # Reshape for attention: [B, D*H*W, C]
        B, C, D, H, W = features.shape
        features_flat = features.permute(0, 2, 3, 4, 1).reshape(B, D*H*W, C)
        
        # Apply attention blocks
        attended_features = features_flat
        for attention_block in self.attention_blocks:
            attended_features, _ = attention_block(
                attended_features, attended_features, attended_features
            )
        
        # Reshape back: [B, C, D, H, W]
        attended_features = attended_features.reshape(B, D, H, W, C).permute(0, 4, 1, 2, 3)
        
        # Global pooling
        pooled = self.encoder.adaptive_pool(attended_features)
        
        return {
            'features': attended_features,
            'pooled_features': pooled,
            'intermediate_features': encoder_outputs['intermediate_features'],
            'feature_dim': self.encoder.get_feature_dim()
        }
    
    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return self.encoder.get_feature_dim()

# Factory function for creating encoders
def create_encoder(
    encoder_type: str,
    in_channels: int = 4,
    **kwargs
) -> nn.Module:
    """
    Factory function to create different types of encoders.
    
    Args:
        encoder_type: Type of encoder ('mobilenet', 'resolution', 'efficient', 'attention')
        in_channels: Number of input channels
        **kwargs: Additional parameters for specific encoders
        
    Returns:
        Encoder module
    """
    
    encoders = {
        'mobilenet': MobileNetEncoder3D,
        'resolution': ResolutionEncoder,
        'efficient': EfficientEncoder,
        'attention': AttentionGatedEncoder
    }
    
    if encoder_type not in encoders:
        available = list(encoders.keys())
        raise ValueError(f"Unknown encoder type: {encoder_type}. Available: {available}")
    
    encoder_class = encoders[encoder_type]
    return encoder_class(in_channels=in_channels, **kwargs)

# Utility functions
def count_encoder_parameters(encoder: nn.Module) -> Dict[str, int]:
    """Count parameters in encoder."""
    
    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }

def get_encoder_memory_usage(encoder: nn.Module, input_shape: Tuple[int, ...]) -> float:
    """Estimate encoder memory usage in MB."""
    
    # Create dummy input
    dummy_input = torch.randn(input_shape)
    
    # Forward pass to estimate memory
    encoder.eval()
    with torch.no_grad():
        _ = encoder(dummy_input)
    
    # Rough estimation based on parameters and activations
    param_memory = sum(p.numel() * 4 for p in encoder.parameters()) / (1024**2)  # 4 bytes per float32
    
    return param_memory
