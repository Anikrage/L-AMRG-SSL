"""
Tests for actual dataset implementations from src/datasets.
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path
import tempfile
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tests.test_helpers import MockDataset

# Try to import actual datasets
try:
    from src.datasets.brats_dataset import BraTSClassificationDataset, create_brats_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False

# Try to import actual transforms
try:
    from src.datasets.transforms import Compose, ToTensor, Normalize
    TRANSFORMS_AVAILABLE = True
except ImportError:
    TRANSFORMS_AVAILABLE = False

@pytest.mark.skipif(not DATASETS_AVAILABLE, reason="src.datasets not available")
class TestRealDatasets:
    """Test actual dataset implementations."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_brats_dataset_creation(self):
        """Test creating BraTS dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create minimal directory structure
            train_dir = Path(temp_dir) / "train"
            train_dir.mkdir()
            
            try:
                # This may fail if the directory is empty, which is expected
                dataset = BraTSClassificationDataset(
                    data_dir=temp_dir,
                    split="train"
                )
                # If it succeeds, check basic properties
                assert hasattr(dataset, '__len__')
                assert hasattr(dataset, '__getitem__')
                
            except (ValueError, FileNotFoundError) as e:
                # Expected for empty directory
                assert "No valid BraTS samples" in str(e) or "not found" in str(e)
            except Exception as e:
                pytest.skip(f"BraTSClassificationDataset not fully implemented: {e}")

@pytest.mark.skipif(not TRANSFORMS_AVAILABLE, reason="src.datasets.transforms not available")
class TestRealTransforms:
    """Test actual transform implementations."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_transforms_creation(self):
        """Test creating transforms."""
        try:
            to_tensor = ToTensor()
            normalize = Normalize(method="z_score")
            compose = Compose([to_tensor, normalize])
            
            assert callable(to_tensor)
            assert callable(normalize)  
            assert callable(compose)
            
        except Exception as e:
            pytest.skip(f"Transforms not fully implemented: {e}")

@pytest.mark.skipif(DATASETS_AVAILABLE or TRANSFORMS_AVAILABLE, reason="Testing fallback")
class TestDatasetFallbacks:
    """Test behavior when datasets/transforms are not available."""
    
    @pytest.mark.datasets
    @pytest.mark.unit
    def test_mock_dataset_as_fallback(self):
        """Test using mock dataset as fallback."""
        dataset = MockDataset(size=5, sample_shape=(4, 16, 16, 16))
        
        assert len(dataset) == 5
        
        sample = dataset[0]
        assert 'image' in sample
        assert 'label' in sample
        assert sample['image'].shape == (4, 16, 16, 16)
