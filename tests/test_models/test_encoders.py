"""
Tests for model encoders.
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

# Import test helpers
from tests.test_helpers import assert_tensor_shape, assert_model_output_shapes, parametrize_device, assert_device_equal

# Mock encoder classes for testing
class MockMobileNetEncoder3D(torch.nn.Module):
    """Mock MobileNet encoder for testing."""
    
    def __init__(self, in_channels=4, base_channels=32, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.feature_channels = base_channels * 4
        self.dropout_rate = kwargs.get('dropout_rate', 0.1)
        
        self.conv = torch.nn.Conv3d(in_channels, base_channels, 3, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool3d((4, 4, 4))
        
    def forward(self, x):
        features = self.conv(x)
        pooled = self.pool(features)
        
        return {
            'features': features,
            'pooled_features': pooled,
            'intermediate_features': [features]
        }
    
    def get_feature_dim(self):
        return self.feature_channels

class TestMockEncoders:
    """Test mock encoder implementations."""
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_mock_encoder_init(self):
        """Test mock encoder initialization."""
        encoder = MockMobileNetEncoder3D(
            in_channels=4,
            base_channels=32
        )
        
        assert encoder.in_channels == 4
        assert encoder.feature_channels == 128  # base_channels * 4
        assert encoder.dropout_rate == 0.1
    
    @pytest.mark.models
    @pytest.mark.unit
    @parametrize_device()
    def test_mock_encoder_forward(self, device):
        """Test mock encoder forward pass."""
        encoder = MockMobileNetEncoder3D(in_channels=4, base_channels=16)
        encoder.to(device)
        
        batch_size = 2
        input_tensor = torch.randn(batch_size, 4, 32, 32, 32).to(device)
        
        outputs = encoder(input_tensor)
        
        # Check outputs structure
        assert isinstance(outputs, dict)
        assert 'features' in outputs
        assert 'pooled_features' in outputs
        assert 'intermediate_features' in outputs
        
        # Check shapes
        features = outputs['features']
        assert features.dim() == 5  # [B, C, D, H, W]
        assert features.size(0) == batch_size
        
        pooled = outputs['pooled_features']
        assert pooled.dim() == 5
        assert pooled.shape[-3:] == (4, 4, 4)
        
        # Check device (fixed assertion)
        assert_device_equal(features.device, device)
        assert_device_equal(pooled.device, device)
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_mock_encoder_different_sizes(self):
        """Test encoder with different input sizes."""
        encoder = MockMobileNetEncoder3D(in_channels=4, base_channels=16)
        
        input_sizes = [(16, 16, 16), (32, 32, 32), (64, 64, 64)]
        
        for size in input_sizes:
            input_tensor = torch.randn(1, 4, *size)
            outputs = encoder(input_tensor)
            
            # Should handle different sizes
            assert 'features' in outputs
            assert outputs['features'].size(0) == 1
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_mock_encoder_feature_dim(self):
        """Test feature dimension getter."""
        encoder = MockMobileNetEncoder3D(in_channels=4, base_channels=32)
        
        feature_dim = encoder.get_feature_dim()
        assert isinstance(feature_dim, int)
        assert feature_dim == 128  # 32 * 4

class TestEncoderUtilities:
    """Test encoder utility functions."""
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_parameter_counting(self):
        """Test parameter counting for encoders."""
        encoder = MockMobileNetEncoder3D(in_channels=4, base_channels=16)
        
        # Count parameters manually
        total_params = sum(p.numel() for p in encoder.parameters())
        trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params <= total_params
        assert trainable_params > 0  # All should be trainable by default

class TestEncoderIntegration:
    """Integration tests for encoders."""
    
    @pytest.mark.models
    @pytest.mark.integration
    def test_encoder_gradient_flow(self):
        """Test gradient flow through encoder."""
        encoder = MockMobileNetEncoder3D(in_channels=4, base_channels=16)
        
        input_tensor = torch.randn(1, 4, 32, 32, 32, requires_grad=True)
        
        outputs = encoder(input_tensor)
        loss = outputs['features'].sum()
        loss.backward()
        
        # Check gradients exist
        assert input_tensor.grad is not None
        assert torch.any(input_tensor.grad != 0)
    
    @pytest.mark.models
    @pytest.mark.integration
    @pytest.mark.gpu
    def test_encoder_gpu_compatibility(self, device):
        """Test encoder GPU compatibility."""
        if device.type != 'cuda':
            pytest.skip("GPU test skipped on CPU")
        
        encoder = MockMobileNetEncoder3D(in_channels=4, base_channels=16)
        encoder.to(device)
        
        input_tensor = torch.randn(2, 4, 32, 32, 32).to(device)
        
        outputs = encoder(input_tensor)
        
        # Check outputs are on GPU (fixed assertion)
        assert_device_equal(outputs['features'].device, device)
        assert_device_equal(outputs['pooled_features'].device, device)
