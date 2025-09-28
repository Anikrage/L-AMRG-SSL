"""
Test helper functions and utilities.
"""

import torch
import numpy as np
from typing import Dict, Any, List, Tuple
import tempfile
import json
import sys
from pathlib import Path
import pytest

def assert_tensor_shape(tensor: torch.Tensor, expected_shape: Tuple[int, ...], message: str = ""):
    """Assert tensor has expected shape."""
    assert tensor.shape == expected_shape, f"Expected shape {expected_shape}, got {tensor.shape}. {message}"

def assert_tensor_range(tensor: torch.Tensor, min_val: float, max_val: float, message: str = ""):
    """Assert tensor values are in expected range."""
    actual_min = tensor.min().item()
    actual_max = tensor.max().item()
    assert min_val <= actual_min and actual_max <= max_val, \
        f"Expected range [{min_val}, {max_val}], got [{actual_min}, {actual_max}]. {message}"

def assert_model_output_shapes(outputs: Dict[str, torch.Tensor], expected_shapes: Dict[str, Tuple[int, ...]], message: str = ""):
    """Assert model outputs have expected shapes."""
    for key, expected_shape in expected_shapes.items():
        assert key in outputs, f"Missing output key: {key}. {message}"
        assert_tensor_shape(outputs[key], expected_shape, f"Output '{key}': {message}")

def create_temp_file(content: Any, suffix: str = ".json") -> str:
    """Create temporary file with content."""
    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix=suffix, delete=False)
    
    if suffix == ".json":
        json.dump(content, temp_file)
    else:
        temp_file.write(str(content))
    
    temp_file.close()
    return temp_file.name

def compare_configs(config1: Dict[str, Any], config2: Dict[str, Any], tolerance: float = 1e-6) -> bool:
    """Compare two configuration dictionaries."""
    
    if set(config1.keys()) != set(config2.keys()):
        return False
    
    for key in config1.keys():
        val1, val2 = config1[key], config2[key]
        
        if isinstance(val1, dict) and isinstance(val2, dict):
            if not compare_configs(val1, val2, tolerance):
                return False
        elif isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
            if abs(val1 - val2) > tolerance:
                return False
        elif val1 != val2:
            return False
    
    return True

def mock_model_forward(input_shape: Tuple[int, ...], output_shapes: Dict[str, Tuple[int, ...]]) -> Dict[str, torch.Tensor]:
    """Create mock model output."""
    return {key: torch.randn(shape) for key, shape in output_shapes.items()}

class MockDataset:
    """Mock dataset for testing."""
    
    def __init__(self, size: int = 10, sample_shape: Tuple[int, ...] = (4, 32, 32, 32)):
        self.size = size
        self.sample_shape = sample_shape
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return {
            'image': torch.randn(self.sample_shape),
            'label': torch.randint(0, 4, (1,)).item(),
            'subject_id': f'mock_{idx:03d}',
            'valid': True
        }

class MockModel(torch.nn.Module):
    """Mock model for testing."""
    
    def __init__(self, input_channels: int = 4, num_classes: int = 4):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.conv = torch.nn.Conv3d(input_channels, 64, 3, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool3d(1)
        self.fc = torch.nn.Linear(64, num_classes)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x).flatten(1)
        logits = self.fc(x)
        
        return {
            'predictions': torch.softmax(logits, dim=1),
            'logits': logits,
            'confidence': torch.max(torch.softmax(logits, dim=1), dim=1)[0],
            'uncertainty': 1.0 - torch.max(torch.softmax(logits, dim=1), dim=1)[0],
            'predicted_classes': torch.argmax(logits, dim=1)
        }

def skip_if_no_gpu(func):
    """Decorator to skip tests if no GPU available."""
    def wrapper(*args, **kwargs):
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
        return func(*args, **kwargs)
    
    return wrapper

def parametrize_device():
    """Parametrize tests for CPU and GPU if available."""
    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))
    
    return pytest.mark.parametrize('device', devices)

def assert_device_equal(tensor_device, expected_device):
    """Assert device equality handling both string and device objects."""
    if isinstance(expected_device, str):
        assert tensor_device.type == expected_device
    elif isinstance(expected_device, torch.device):
        assert tensor_device.type == expected_device.type
    else:
        assert tensor_device == expected_device
