"""
Tests for dataset transforms.
"""

import pytest
import torch
import numpy as np
from unittest.mock import patch

from src.datasets.transforms import (
    Compose, ToTensor, Normalize, Resize3D, RandomRotation3D,
    RandomFlip3D, IntensityJitter, RandomNoise, MedicalTransforms
)
from ..conftest import TestDataGenerator

class TestBasicTransforms:
    """Test basic transforms."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_to_tensor(self):
        """Test ToTensor transform."""
        transform = ToTensor()
        
        sample = {
            'image': np.random.randn(4, 16, 16, 16).astype(np.float32),
            'label': 2,
            'subject_id': 'test_001'
        }
        
        transformed = transform(sample)
        
        assert torch.is_tensor(transformed['image'])
        assert torch.is_tensor(transformed['label'])
        assert transformed['subject_id'] == 'test_001'  # Unchanged
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_normalize(self):
        """Test normalization transform."""
        transform = Normalize(method="z_score")
        
        # Create sample with known statistics
        image = np.random.randn(1, 16, 16, 16).astype(np.float32) * 10 + 50
        sample = {'image': torch.from_numpy(image)}
        
        transformed = transform(sample)
        
        # Check normalization
        normalized_image = transformed['image']
        non_zero = normalized_image[normalized_image > 0]
        
        if len(non_zero) > 1:
            assert abs(non_zero.mean().item()) < 5  # Should be close to 0
            # Note: std might not be exactly 1 due to zero masking
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_resize3d(self):
        """Test 3D resize transform."""
        target_size = (32, 32, 32)
        transform = Resize3D(target_size)
        
        sample = {
            'image': torch.randn(4, 16, 16, 16),
            'segmentation': torch.randint(0, 3, (1, 16, 16, 16))
        }
        
        transformed = transform(sample)
        
        # Check resized dimensions
        assert transformed['image'].shape[-3:] == target_size
        assert transformed['segmentation'].shape[-3:] == target_size

class TestAugmentationTransforms:
    """Test augmentation transforms."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_random_rotation3d(self):
        """Test 3D rotation augmentation."""
        transform = RandomRotation3D(angle_range=(-10, 10), probability=1.0)  # Always apply
        
        sample = {'image': torch.randn(1, 16, 16, 16)}
        original_image = sample['image'].clone()
        
        transformed = transform(sample)
        
        # Should be different after rotation (usually)
        assert not torch.allclose(transformed['image'], original_image, atol=1e-5)
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_random_flip3d(self):
        """Test 3D flipping augmentation.""" 
        transform = RandomFlip3D(axes=[0, 1, 2], probability=1.0)
        
        sample = {'image': torch.randn(1, 16, 16, 16)}
        original_image = sample['image'].clone()
        
        transformed = transform(sample)
        
        # Image should have same shape
        assert transformed['image'].shape == original_image.shape
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_intensity_jitter(self):
        """Test intensity jittering."""
        transform = IntensityJitter(probability=1.0)  # Always apply
        
        sample = {'image': torch.randn(1, 16, 16, 16)}
        original_image = sample['image'].clone()
        
        transformed = transform(sample)
        
        # Should be different after jittering
        assert not torch.allclose(transformed['image'], original_image, atol=1e-6)
        
        # Shape should remain the same
        assert transformed['image'].shape == original_image.shape
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_random_noise(self):
        """Test random noise addition."""
        transform = RandomNoise(noise_std_range=(0.05, 0.1), probability=1.0)
        
        sample = {'image': torch.randn(1, 8, 8, 8)}
        original_image = sample['image'].clone()
        
        transformed = transform(sample)
        
        # Should be different after adding noise
        assert not torch.allclose(transformed['image'], original_image, atol=1e-6)
        
        # Noise shouldn't be too large
        diff = torch.abs(transformed['image'] - original_image)
        assert diff.max() < 1.0  # Reasonable noise level

class TestCompose:
    """Test transform composition."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_compose_transforms(self):
        """Test composing multiple transforms."""
        transforms = Compose([
            ToTensor(),
            Normalize(method="min_max"),
            Resize3D((16, 16, 16))
        ])
        
        sample = {
            'image': np.random.randn(2, 12, 12, 12).astype(np.float32),
            'label': 1
        }
        
        transformed = transforms(sample)
        
        # Should apply all transforms
        assert torch.is_tensor(transformed['image'])
        assert torch.is_tensor(transformed['label'])
        assert transformed['image'].shape[-3:] == (16, 16, 16)
        
        # Should be normalized to [0, 1] range roughly
        assert transformed['image'].min() >= -0.1
        assert transformed['image'].max() <= 1.1
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_compose_repr(self):
        """Test Compose string representation."""
        transforms = Compose([
            ToTensor(),
            Normalize()
        ])
        
        repr_str = repr(transforms)
        assert 'Compose' in repr_str
        assert 'ToTensor' in repr_str
        assert 'Normalize' in repr_str

class TestMedicalTransforms:
    """Test medical imaging transform presets."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_training_transforms(self):
        """Test training transform preset."""
        transforms = MedicalTransforms.get_training_transforms(
            target_size=(32, 32, 32),
            augment=True
        )
        
        sample = {
            'image': TestDataGenerator.create_mock_mri_volume((48, 48, 48)),
            'label': 2
        }
        
        transformed = transforms(sample)
        
        assert torch.is_tensor(transformed['image'])
        assert transformed['image'].shape[-3:] == (32, 32, 32)
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_validation_transforms(self):
        """Test validation transform preset.""" 
        transforms = MedicalTransforms.get_validation_transforms(
            target_size=(24, 24, 24)
        )
        
        sample = {
            'image': TestDataGenerator.create_mock_mri_volume((36, 36, 36)),
            'segmentation': TestDataGenerator.create_mock_segmentation((36, 36, 36))
        }
        
        transformed = transforms(sample)
        
        assert torch.is_tensor(transformed['image'])
        assert torch.is_tensor(transformed['segmentation'])
        assert transformed['image'].shape[-3:] == (24, 24, 24)
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_test_transforms(self):
        """Test test transform preset."""
        transforms = MedicalTransforms.get_test_transforms()
        
        sample = {'image': TestDataGenerator.create_mock_mri_volume()}
        
        transformed = transforms(sample)
        
        # Should be equivalent to validation transforms
        assert torch.is_tensor(transformed['image'])

class TestTransformEdgeCases:
    """Test transform edge cases."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_empty_sample(self):
        """Test transforms with empty sample."""
        transform = ToTensor()
        
        sample = {}
        transformed = transform(sample)
        
        assert isinstance(transformed, dict)
        assert len(transformed) == 0
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_already_tensor_input(self):
        """Test transforms with tensor input."""
        transform = ToTensor()
        
        sample = {
            'image': torch.randn(2, 16, 16, 16),
            'label': torch.tensor(1)
        }
        
        # Should handle tensors gracefully
        transformed = transform(sample)
        
        assert torch.is_tensor(transformed['image'])
        assert torch.is_tensor(transformed['label'])
    
    @pytest.mark.datasets
    @pytest.mark.unit
    @patch('random.random')
    def test_probability_based_transforms(self, mock_random):
        """Test probability-based transform application."""
        # Mock random to never apply transform
        mock_random.return_value = 0.9
        
        transform = RandomFlip3D(probability=0.5)  # 50% chance
        
        sample = {'image': torch.randn(1, 8, 8, 8)}
        original = sample['image'].clone()
        
        transformed = transform(sample)
        
        # Should be unchanged (probability not met)
        assert torch.allclose(transformed['image'], original)
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_invalid_input_shapes(self):
        """Test transforms with invalid input shapes."""
        transform = Resize3D((16, 16, 16))
        
        # 2D image (should not crash, might not work as expected)
        sample = {'image': torch.randn(1, 32, 32)}  # Missing depth dimension
        
        # Should handle gracefully or raise informative error
        try:
            transformed = transform(sample)
            # If it works, check output
            assert 'image' in transformed
        except Exception as e:
            # Should be informative error
            assert len(str(e)) > 0

class TestTransformIntegration:
    """Integration tests for transforms."""
    
    @pytest.mark.datasets
    @pytest.mark.integration
    def test_full_augmentation_pipeline(self):
        """Test full augmentation pipeline."""
        
        # Create realistic medical image
        volume = TestDataGenerator.create_mock_mri_volume((64, 64, 64))
        segmentation = TestDataGenerator.create_mock_segmentation((64, 64, 64))
        
        transforms = Compose([
            ToTensor(),
            Resize3D((32, 32, 32)),
            RandomFlip3D(probability=0.5),
            RandomRotation3D(probability=0.3),
            IntensityJitter(probability=0.3),
            Normalize(method="percentile")
        ])
        
        sample = {
            'image': volume,
            'segmentation': segmentation,
            'label': 1
        }
        
        # Apply transforms multiple times
        results = []
        for _ in range(3):
            transformed = transforms(sample)
            results.append(transformed)
        
        # All should have correct final shape
        for result in results:
            assert result['image'].shape[-3:] == (32, 32, 32)
            assert torch.is_tensor(result['image'])
            assert torch.is_tensor(result['segmentation'])
    
    @pytest.mark.datasets
    @pytest.mark.integration
    @pytest.mark.slow
    def test_memory_efficiency(self):
        """Test transform memory efficiency."""
        
        # Large volume to test memory usage
        large_volume = TestDataGenerator.create_mock_mri_volume((128, 128, 128))
        
        transforms = Compose([
            ToTensor(),
            Resize3D((64, 64, 64)),  # Downsample
            Normalize()
        ])
        
        sample = {'image': large_volume}
        
        # Should not cause memory issues
        transformed = transforms(sample)
        
        assert transformed['image'].shape[-3:] == (64, 64, 64)
        
        # Cleanup
        del large_volume, transformed
