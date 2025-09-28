"""
Basic dataset tests to verify dataset functionality.
"""

import pytest
import torch
import numpy as np
import tempfile
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tests.test_helpers import MockDataset

class TestMockDataset:
    """Test mock dataset functionality."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_mock_dataset_creation(self):
        """Test creating mock dataset."""
        dataset = MockDataset(size=10, sample_shape=(4, 16, 16, 16))
        
        assert len(dataset) == 10
        assert dataset.size == 10
        assert dataset.sample_shape == (4, 16, 16, 16)
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_mock_dataset_getitem(self):
        """Test getting items from mock dataset."""
        dataset = MockDataset(size=5)
        
        sample = dataset[0]
        
        assert 'image' in sample
        assert 'label' in sample
        assert 'subject_id' in sample
        assert 'valid' in sample
        
        # Check types and shapes
        assert torch.is_tensor(sample['image'])
        assert isinstance(sample['label'], int)
        assert isinstance(sample['subject_id'], str)
        assert sample['valid'] == True
        
        # Check image shape
        assert sample['image'].shape == (4, 32, 32, 32)  # Default shape
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_mock_dataset_iteration(self):
        """Test iterating through mock dataset."""
        dataset = MockDataset(size=3)
        
        samples = []
        for i in range(len(dataset)):
            sample = dataset[i]
            samples.append(sample)
        
        assert len(samples) == 3
        
        # Check each sample
        for i, sample in enumerate(samples):
            assert sample['subject_id'] == f'mock_{i:03d}'
            assert 'image' in sample

class TestDatasetHelpers:
    """Test dataset helper functions."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_batch_collation(self):
        """Test batch collation functionality."""
        # Create mock batch
        batch = [
            {
                'image': torch.randn(4, 16, 16, 16),
                'label': torch.tensor(0),
                'subject_id': 'test_001',
                'valid': True
            },
            {
                'image': torch.randn(4, 16, 16, 16), 
                'label': torch.tensor(1),
                'subject_id': 'test_002',
                'valid': True
            }
        ]
        
        # Manual collation for testing
        collated = {}
        
        # Stack tensors
        images = torch.stack([sample['image'] for sample in batch])
        labels = torch.stack([sample['label'] for sample in batch])
        
        collated['image'] = images
        collated['label'] = labels
        collated['subject_id'] = [sample['subject_id'] for sample in batch]
        collated['valid'] = torch.tensor([sample['valid'] for sample in batch])
        
        # Check collated batch
        assert collated['image'].shape == (2, 4, 16, 16, 16)
        assert collated['label'].shape == (2,)
        assert len(collated['subject_id']) == 2
        assert collated['valid'].shape == (2,)
