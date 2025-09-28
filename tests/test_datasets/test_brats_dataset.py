"""
Tests for BraTS dataset implementations.
"""

import pytest
import torch
import numpy as np
import tempfile
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.datasets.brats_dataset import (
    BraTSDataset, BraTSClassificationDataset, BraTSSegmentationDataset,
    create_brats_dataset, get_brats_splits
)
from ..test_utils import MockDataset

class TestBraTSDataset:
    """Test base BraTS dataset."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_init_classification(self, test_data_dir):
        """Test classification dataset initialization."""
        dataset = BraTSDataset(
            data_dir=str(test_data_dir),
            task="classification",
            split="train"
        )
        
        assert dataset.task == "classification"
        assert dataset.split == "train" 
        assert len(dataset) > 0
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_init_segmentation(self, test_data_dir):
        """Test segmentation dataset initialization."""
        dataset = BraTSDataset(
            data_dir=str(test_data_dir),
            task="segmentation",
            split="train"
        )
        
        assert dataset.task == "segmentation"
        assert len(dataset) > 0
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_getitem_classification(self, test_data_dir):
        """Test getting classification sample."""
        dataset = BraTSDataset(
            data_dir=str(test_data_dir),
            task="classification",
            split="train"
        )
        
        sample = dataset[0]
        
        assert 'image' in sample
        assert 'label' in sample
        assert 'subject_id' in sample
        assert 'valid' in sample
        
        # Check image shape [C, D, H, W]
        image = sample['image']
        assert image.ndim == 4
        assert image.shape[0] == 4  # 4 modalities
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_getitem_segmentation(self, test_data_dir):
        """Test getting segmentation sample."""
        dataset = BraTSDataset(
            data_dir=str(test_data_dir),
            task="segmentation", 
            split="train"
        )
        
        sample = dataset[0]
        
        assert 'image' in sample
        assert 'segmentation' in sample
        assert 'subject_id' in sample
        
        # Check segmentation shape
        segmentation = sample['segmentation']
        assert segmentation.ndim >= 3
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_label_extraction(self, test_data_dir):
        """Test classification label extraction."""
        dataset = BraTSDataset(
            data_dir=str(test_data_dir),
            task="classification",
            split="train"
        )
        
        # Labels should be valid integers
        for i in range(min(len(dataset), 3)):
            sample = dataset[i]
            label = sample['label']
            
            if torch.is_tensor(label):
                label = label.item()
            
            assert isinstance(label, int)
            assert 0 <= label < 4  # Valid tumor class

class TestBraTSClassificationDataset:
    """Test BraTS classification dataset."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_class_properties(self, test_data_dir):
        """Test class-specific properties."""
        dataset = BraTSClassificationDataset(
            data_dir=str(test_data_dir),
            split="train"
        )
        
        assert hasattr(dataset, 'class_names')
        assert hasattr(dataset, 'num_classes')
        assert len(dataset.class_names) == dataset.num_classes
        assert dataset.num_classes == 4
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_class_weights(self, test_data_dir):
        """Test class weight computation."""
        dataset = BraTSClassificationDataset(
            data_dir=str(test_data_dir),
            split="train"
        )
        
        if len(dataset) > 0:
            weights = dataset.get_class_weights()
            
            assert torch.is_tensor(weights)
            assert weights.shape[0] == dataset.num_classes
            assert torch.all(weights >= 0)
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_class_distribution(self, test_data_dir):
        """Test class distribution analysis."""
        dataset = BraTSClassificationDataset(
            data_dir=str(test_data_dir),
            split="train"
        )
        
        if len(dataset) > 0:
            distribution = dataset.get_class_distribution()
            
            assert isinstance(distribution, dict)
            assert len(distribution) == dataset.num_classes
            
            # All counts should be non-negative
            for count in distribution.values():
                assert count >= 0

class TestBraTSSegmentationDataset:
    """Test BraTS segmentation dataset."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_segmentation_classes(self, test_data_dir):
        """Test segmentation class definitions."""
        dataset = BraTSSegmentationDataset(
            data_dir=str(test_data_dir),
            split="train"
        )
        
        assert hasattr(dataset, 'seg_classes')
        assert hasattr(dataset, 'num_classes')
        assert len(dataset.seg_classes) == dataset.num_classes
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_segmentation_sample(self, test_data_dir):
        """Test segmentation sample structure."""
        dataset = BraTSSegmentationDataset(
            data_dir=str(test_data_dir),
            split="train"
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            
            assert 'image' in sample
            assert 'segmentation' in sample or 'label' in sample  # Fallback to dummy
            
            if 'segmentation' in sample:
                seg = sample['segmentation']
                image = sample['image']
                
                # Segmentation should have compatible spatial dimensions
                if torch.is_tensor(seg) and torch.is_tensor(image):
                    # Check spatial dimensions match
                    seg_spatial = seg.shape[-3:] if seg.dim() >= 3 else seg.shape
                    img_spatial = image.shape[-3:] if image.dim() >= 3 else image.shape
                    assert seg_spatial == img_spatial

class TestDatasetFactory:
    """Test dataset factory functions."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_create_brats_dataset(self, test_data_dir):
        """Test dataset factory function."""
        
        # Test classification
        dataset_cls = create_brats_dataset(
            data_dir=str(test_data_dir),
            task="classification",
            split="train"
        )
        
        assert isinstance(dataset_cls, BraTSClassificationDataset)
        
        # Test segmentation
        dataset_seg = create_brats_dataset(
            data_dir=str(test_data_dir),
            task="segmentation",
            split="train"
        )
        
        assert isinstance(dataset_seg, BraTSSegmentationDataset)
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_get_brats_splits(self, test_data_dir):
        """Test split generation."""
        
        splits = get_brats_splits(
            data_dir=str(test_data_dir),
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            random_seed=42
        )
        
        assert 'train' in splits
        assert 'val' in splits
        assert 'test' in splits
        
        # Check all subjects are accounted for
        all_subjects = splits['train'] + splits['val'] + splits['test']
        assert len(all_subjects) == len(set(all_subjects))  # No duplicates

class TestDatasetTransforms:
    """Test dataset with transforms."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_dataset_with_transforms(self, test_data_dir):
        """Test dataset with applied transforms."""
        
        from src.datasets.transforms import Compose, ToTensor, Normalize
        
        transform = Compose([
            ToTensor(),
            Normalize(method="z_score")
        ])
        
        dataset = BraTSClassificationDataset(
            data_dir=str(test_data_dir),
            split="train",
            transform=transform
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            
            # Should be tensors after transform
            assert torch.is_tensor(sample['image'])
            if 'label' in sample:
                assert torch.is_tensor(sample['label'])
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_dataset_without_transforms(self, test_data_dir):
        """Test dataset without transforms."""
        
        dataset = BraTSClassificationDataset(
            data_dir=str(test_data_dir),
            split="train",
            transform=None
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            
            # May be numpy arrays without transforms
            image = sample['image']
            assert isinstance(image, (np.ndarray, torch.Tensor))

class TestDatasetEdgeCases:
    """Test dataset edge cases and error handling."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_empty_directory(self):
        """Test dataset with empty directory."""
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create empty train directory
            train_dir = Path(temp_dir) / "train"
            train_dir.mkdir()
            
            with pytest.raises(ValueError, match="No valid BraTS samples"):
                BraTSDataset(
                    data_dir=temp_dir,
                    task="classification",
                    split="train"
                )
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_invalid_sample_handling(self, test_data_dir):
        """Test handling of invalid samples."""
        
        dataset = BraTSClassificationDataset(
            data_dir=str(test_data_dir),
            split="train"
        )
        
        # Mock a failing sample load
        with patch.object(dataset, '_load_sample', side_effect=Exception("Mock error")):
            sample = dataset[0]
            
            # Should return dummy sample
            assert 'valid' in sample
            assert sample['valid'] == False
    
    @pytest.mark.datasets
    @pytest.mark.integration
    @pytest.mark.slow
    def test_caching_functionality(self, test_data_dir):
        """Test preprocessing caching."""
        
        with tempfile.TemporaryDirectory() as cache_dir:
            dataset = BraTSClassificationDataset(
                data_dir=str(test_data_dir),
                split="train",
                cache_preprocessed=True,
                cache_dir=cache_dir
            )
            
            if len(dataset) > 0:
                # First access (should cache)
                sample1 = dataset[0]
                
                # Second access (should use cache)
                sample2 = dataset[0]
                
                # Should be equivalent
                if torch.is_tensor(sample1['image']) and torch.is_tensor(sample2['image']):
                    assert torch.allclose(sample1['image'], sample2['image'], atol=1e-6)
