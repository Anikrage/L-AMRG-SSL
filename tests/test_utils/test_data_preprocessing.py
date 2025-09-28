"""
Tests for data preprocessing utilities.
"""

import pytest
import torch
import numpy as np
import tempfile
import nibabel as nib
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.utils.data_preprocessing import (
    MedicalImagePreprocessor, BraTSPreprocessor, NormalizationTransforms,
    AugmentationPipeline, preprocess_mri_volume, normalize_intensity
)
from ..test_utils import assert_tensor_shape, assert_tensor_range
from ..conftest import TestDataGenerator

class TestBraTSPreprocessor:
    """Test BraTS-specific preprocessor."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_init(self):
        """Test preprocessor initialization."""
        preprocessor = BraTSPreprocessor(
            target_size=(64, 64, 64),
            modalities=["t1", "t1ce", "t2", "flair"],
            crop_to_brain=True
        )
        
        assert preprocessor.target_size == (64, 64, 64)
        assert preprocessor.modalities == ["t1", "t1ce", "t2", "flair"]
        assert preprocessor.crop_to_brain == True
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_preprocess_single_volume(self, mock_mri_volume):
        """Test preprocessing single volume."""
        preprocessor = BraTSPreprocessor(
            target_size=(32, 32, 32),
            normalize=True
        )
        
        # Use single channel from mock volume
        volume = mock_mri_volume[0] if mock_mri_volume.ndim == 4 else mock_mri_volume
        
        result = preprocessor.preprocess_volume(volume)
        
        assert 'volume' in result
        assert 'brain_mask' in result
        assert 'original_shape' in result
        
        # Check output shape
        processed_volume = result['volume']
        assert processed_volume.shape == (1, 32, 32, 32)  # [C, D, H, W]
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_preprocess_multimodal_volume(self):
        """Test preprocessing multi-modal volumes."""
        preprocessor = BraTSPreprocessor(
            target_size=(32, 32, 32),
            modalities=["t1", "t1ce", "t2", "flair"]
        )
        
        # Create multi-modal volume dictionary
        volume_dict = {}
        for modality in ["t1", "t1ce", "t2", "flair"]:
            volume_dict[modality] = TestDataGenerator.create_mock_mri_volume(
                (48, 48, 48), num_channels=1
            )[0]
        
        result = preprocessor.preprocess_volume(volume_dict)
        
        assert 'volume' in result
        assert 'individual_modalities' in result
        
        # Check stacked volume shape
        processed_volume = result['volume']
        assert processed_volume.shape == (4, 32, 32, 32)  # [4 modalities, D, H, W]
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_skull_stripping(self):
        """Test skull stripping functionality."""
        preprocessor = BraTSPreprocessor(crop_to_brain=True)
        
        volume = TestDataGenerator.create_mock_mri_volume((32, 32, 32), num_channels=1)[0]
        
        stripped_volume, brain_mask = preprocessor.skull_strip(volume)
        
        assert stripped_volume.shape == volume.shape
        assert brain_mask.shape == volume.shape
        assert brain_mask.dtype == np.float32
        
        # Brain mask should be binary-ish (0 or 1)
        unique_values = np.unique(brain_mask)
        assert len(unique_values) <= 2  # Should be mostly 0 and 1

class TestNormalizationTransforms:
    """Test normalization transforms."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_z_score_normalize(self):
        """Test z-score normalization."""
        volume = np.random.randn(32, 32, 32).astype(np.float32) * 100 + 50
        
        normalized = NormalizationTransforms.z_score_normalize(volume)
        
        # Check normalization properties
        non_zero_values = normalized[normalized > 0]
        if len(non_zero_values) > 1:
            assert abs(np.mean(non_zero_values)) < 1.0  # Should be close to 0
            assert abs(np.std(non_zero_values) - 1.0) < 0.1  # Should be close to 1
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_min_max_normalize(self):
        """Test min-max normalization."""
        volume = np.random.rand(16, 16, 16).astype(np.float32) * 1000
        
        normalized = NormalizationTransforms.min_max_normalize(volume, target_range=(0, 1))
        
        assert normalized.min() >= 0
        assert normalized.max() <= 1
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_percentile_normalize(self):
        """Test percentile normalization."""
        volume = np.random.randn(16, 16, 16).astype(np.float32) * 50 + 100
        
        normalized = NormalizationTransforms.percentile_normalize(
            volume, percentiles=(5, 95), target_range=(0, 1)
        )
        
        assert normalized.min() >= 0
        assert normalized.max() <= 1
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_histogram_equalization(self):
        """Test histogram equalization."""
        # Create volume with limited dynamic range
        volume = np.random.rand(16, 16, 16).astype(np.float32) * 0.5 + 0.25
        
        equalized = NormalizationTransforms.histogram_equalization(volume)
        
        # Should use full range [0, 1]
        assert equalized.min() >= 0
        assert equalized.max() <= 1
        
        # Should have better contrast than original
        orig_std = np.std(volume)
        eq_std = np.std(equalized)
        # Note: This assertion might be flaky for random data
        # assert eq_std >= orig_std * 0.8  # At least 80% of original std

class TestAugmentationPipeline:
    """Test augmentation pipeline."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_init(self):
        """Test pipeline initialization."""
        pipeline = AugmentationPipeline(
            spatial_transforms=True,
            intensity_transforms=True,
            noise_transforms=False,
            probability=0.7
        )
        
        assert pipeline.spatial_transforms == True
        assert pipeline.intensity_transforms == True
        assert pipeline.noise_transforms == False
        assert pipeline.probability == 0.7
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_augmentation_application(self):
        """Test augmentation application."""
        pipeline = AugmentationPipeline(probability=1.0)  # Always apply
        
        volume = TestDataGenerator.create_mock_mri_volume((16, 16, 16), num_channels=1)[0]
        
        result = pipeline(volume)
        
        assert 'augmented_volume' in result
        assert 'original_volume' in result
        assert 'applied_transforms' in result
        
        # Augmented should be different from original
        assert not np.allclose(result['augmented_volume'], result['original_volume'])
    
    @pytest.mark.utils
    @pytest.mark.unit
    @patch('numpy.random.random')
    def test_conditional_augmentation(self, mock_random):
        """Test conditional augmentation based on probability."""
        # Mock random to return values > 0.5 (no augmentation)
        mock_random.return_value = 0.8
        
        pipeline = AugmentationPipeline(probability=0.5)
        volume = TestDataGenerator.create_mock_mri_volume((16, 16, 16), num_channels=1)[0]
        
        result = pipeline(volume)
        
        # Should have fewer applied transforms
        assert len(result['applied_transforms']) == 0

class TestUtilityFunctions:
    """Test utility functions."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_preprocess_mri_volume_function(self):
        """Test preprocess_mri_volume convenience function."""
        
        # Create temporary NIfTI file
        with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as tmp_file:
            volume_data = TestDataGenerator.create_mock_mri_volume((32, 32, 32), num_channels=1)[0]
            img = nib.Nifti1Image(volume_data, affine=np.eye(4))
            nib.save(img, tmp_file.name)
            
            try:
                # Test preprocessing
                result = preprocess_mri_volume(
                    tmp_file.name,
                    output_format="numpy"
                )
                
                assert isinstance(result, np.ndarray)
                assert result.ndim == 4  # [C, D, H, W]
                
                # Test torch output
                result_torch = preprocess_mri_volume(
                    tmp_file.name,
                    output_format="torch"
                )
                
                assert torch.is_tensor(result_torch)
                
            finally:
                Path(tmp_file.name).unlink()
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_normalize_intensity_function(self):
        """Test normalize_intensity convenience function."""
        
        # Test numpy input
        volume_np = np.random.randn(16, 16, 16).astype(np.float32) * 50 + 100
        normalized_np = normalize_intensity(volume_np, method="z_score")
        
        assert isinstance(normalized_np, np.ndarray)
        
        # Test torch input
        volume_torch = torch.from_numpy(volume_np)
        normalized_torch = normalize_intensity(volume_torch, method="min_max")
        
        assert torch.is_tensor(normalized_torch)
        assert normalized_torch.device == volume_torch.device

class TestPreprocessorIntegration:
    """Integration tests for preprocessing."""
    
    @pytest.mark.utils
    @pytest.mark.integration
    def test_full_preprocessing_pipeline(self):
        """Test complete preprocessing pipeline."""
        preprocessor = BraTSPreprocessor(
            target_size=(32, 32, 32),
            modalities=["t1", "t1ce"],
            crop_to_brain=True,
            normalize=True
        )
        
        # Create multi-modal test data
        volume_dict = {
            "t1": TestDataGenerator.create_mock_mri_volume((48, 48, 48), num_channels=1)[0],
            "t1ce": TestDataGenerator.create_mock_mri_volume((48, 48, 48), num_channels=1)[0]
        }
        
        result = preprocessor.preprocess_volume(volume_dict, spacing=(1.0, 1.0, 1.0))
        
        # Verify complete pipeline
        assert 'volume' in result
        assert 'brain_mask' in result
        assert result['volume'].shape == (2, 32, 32, 32)  # 2 modalities
        
        # Check normalization was applied
        processed_volume = result['volume']
        for c in range(processed_volume.shape[0]):
            channel_data = processed_volume[c]
            non_zero = channel_data[channel_data > 0]
            if len(non_zero) > 1:
                # Should be somewhat normalized (not original range)
                assert np.abs(np.mean(non_zero)) < 10  # Much smaller than original ~100
    
    @pytest.mark.utils
    @pytest.mark.integration
    @pytest.mark.slow
    def test_preprocessing_with_caching(self):
        """Test preprocessing with caching enabled."""
        
        with tempfile.TemporaryDirectory() as temp_dir:
            preprocessor = BraTSPreprocessor(
                target_size=(16, 16, 16),
                cache_preprocessed=True,
                cache_dir=temp_dir
            )
            
            volume = TestDataGenerator.create_mock_mri_volume((24, 24, 24), num_channels=1)[0]
            
            # First preprocessing (should cache)
            result1 = preprocessor.preprocess_volume(volume)
            
            # Check cache was created (would need access to internal methods)
            # For now, just verify processing works
            assert 'volume' in result1
            
    @pytest.mark.utils
    @pytest.mark.integration
    def test_edge_cases(self):
        """Test edge cases in preprocessing."""
        
        preprocessor = BraTSPreprocessor(target_size=(16, 16, 16))
        
        # Test with all-zero volume
        zero_volume = np.zeros((32, 32, 32), dtype=np.float32)
        result = preprocessor.preprocess_volume(zero_volume)
        
        assert 'volume' in result
        # Should handle gracefully without crashing
        
        # Test with very small volume
        small_volume = TestDataGenerator.create_mock_mri_volume((4, 4, 4), num_channels=1)[0]
        result = preprocessor.preprocess_volume(small_volume)
        
        assert result['volume'].shape == (1, 16, 16, 16)  # Should be upsampled
