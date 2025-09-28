"""
Basic transform tests.
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

class MockToTensor:
    """Mock ToTensor transform."""
    
    def __init__(self, keys=None):
        self.keys = keys or ['image', 'label']
    
    def __call__(self, sample):
        for key in self.keys:
            if key in sample:
                value = sample[key]
                if isinstance(value, np.ndarray):
                    sample[key] = torch.from_numpy(value).float()
                elif isinstance(value, (int, float)):
                    sample[key] = torch.tensor(value).long() if key == 'label' else torch.tensor(value).float()
        return sample

class MockNormalize:
    """Mock normalization transform."""
    
    def __init__(self, method="z_score"):
        self.method = method
    
    def __call__(self, sample):
        if 'image' in sample:
            image = sample['image']
            if torch.is_tensor(image):
                # Simple z-score normalization
                mean = image.mean()
                std = image.std()
                if std > 0:
                    sample['image'] = (image - mean) / std
        return sample

class TestBasicTransforms:
    """Test basic transform functionality."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_mock_to_tensor(self):
        """Test mock ToTensor transform.""" 
        transform = MockToTensor()
        
        sample = {
            'image': np.random.randn(4, 16, 16, 16).astype(np.float32),
            'label': 2
        }
        
        transformed = transform(sample)
        
        assert torch.is_tensor(transformed['image'])
        assert torch.is_tensor(transformed['label'])
        assert transformed['image'].shape == (4, 16, 16, 16)
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_mock_normalize(self):
        """Test mock normalization transform."""
        transform = MockNormalize(method="z_score")
        
        # Create sample with known statistics
        image = torch.randn(1, 16, 16, 16) * 10 + 50
        sample = {'image': image}
        
        transformed = transform(sample)
        
        # Check normalization (approximately)
        normalized_image = transformed['image']
        assert abs(normalized_image.mean().item()) < 1.0  # Should be close to 0
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_transform_composition(self):
        """Test composing transforms."""
        
        class MockCompose:
            def __init__(self, transforms):
                self.transforms = transforms
            
            def __call__(self, sample):
                for transform in self.transforms:
                    sample = transform(sample)
                return sample
        
        transforms = MockCompose([
            MockToTensor(),
            MockNormalize()
        ])
        
        sample = {
            'image': np.random.randn(2, 8, 8, 8).astype(np.float32),
            'label': 1
        }
        
        transformed = transforms(sample)
        
        # Should apply both transforms
        assert torch.is_tensor(transformed['image'])
        assert torch.is_tensor(transformed['label'])
