"""
Pytest configuration and fixtures for L-AMRG-SSL tests.
"""

import pytest
import torch
import numpy as np
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Tuple, List
import json
import sys

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import nibabel as nib
    NIB_AVAILABLE = True
except ImportError:
    NIB_AVAILABLE = False

# Test data generators
class TestDataGenerator:
    """Generate synthetic test data for medical imaging."""
    
    @staticmethod
    def create_mock_mri_volume(
        shape: Tuple[int, int, int] = (64, 64, 64),
        num_channels: int = 4,
        add_noise: bool = True
    ) -> np.ndarray:
        """Create mock MRI volume data."""
        
        if num_channels > 1:
            volume = np.zeros((num_channels,) + shape, dtype=np.float32)
            
            # Create different patterns for each modality
            for c in range(num_channels):
                # Base pattern
                x, y, z = np.meshgrid(
                    np.linspace(-1, 1, shape[0]),
                    np.linspace(-1, 1, shape[1]), 
                    np.linspace(-1, 1, shape[2]),
                    indexing='ij'
                )
                
                # Different modality patterns
                if c == 0:  # T1-like
                    volume[c] = np.exp(-(x**2 + y**2 + z**2))
                elif c == 1:  # T1CE-like
                    volume[c] = np.exp(-(x**2 + y**2 + z**2)) * 1.2
                elif c == 2:  # T2-like
                    volume[c] = np.exp(-((x-0.2)**2 + (y-0.2)**2 + z**2))
                else:  # FLAIR-like
                    volume[c] = np.exp(-((x+0.1)**2 + (y+0.1)**2 + z**2)) * 0.8
                
                # Add some structure
                volume[c] += 0.3 * np.sin(3*x) * np.cos(3*y) * np.sin(2*z)
                
                # Add noise if requested
                if add_noise:
                    volume[c] += np.random.normal(0, 0.05, shape)
                
                # Ensure positive values
                volume[c] = np.maximum(volume[c], 0)
        else:
            # Single channel
            x, y, z = np.meshgrid(
                np.linspace(-1, 1, shape[0]),
                np.linspace(-1, 1, shape[1]),
                np.linspace(-1, 1, shape[2]), 
                indexing='ij'
            )
            volume = np.exp(-(x**2 + y**2 + z**2))
            
            if add_noise:
                volume += np.random.normal(0, 0.05, shape)
            
            volume = np.maximum(volume, 0).astype(np.float32)
        
        return volume
    
    @staticmethod
    def create_mock_segmentation(
        shape: Tuple[int, int, int] = (64, 64, 64),
        num_classes: int = 4
    ) -> np.ndarray:
        """Create mock segmentation mask."""
        
        segmentation = np.zeros(shape, dtype=np.int32)
        
        # Create some geometric regions
        center = np.array(shape) // 2
        
        # Class 1: Central sphere
        x, y, z = np.meshgrid(
            np.arange(shape[0]) - center[0],
            np.arange(shape[1]) - center[1],
            np.arange(shape[2]) - center[2],
            indexing='ij'
        )
        
        # Different sized regions for different classes
        radius1 = min(shape) // 6
        radius2 = min(shape) // 4
        radius3 = min(shape) // 3
        
        mask1 = (x**2 + y**2 + z**2) <= radius1**2
        mask2 = ((x**2 + y**2 + z**2) <= radius2**2) & ((x**2 + y**2 + z**2) > radius1**2)
        mask3 = ((x**2 + y**2 + z**2) <= radius3**2) & ((x**2 + y**2 + z**2) > radius2**2)
        
        segmentation[mask1] = 1
        segmentation[mask2] = 2
        if num_classes > 3:
            segmentation[mask3] = 3
        
        return segmentation

@pytest.fixture(scope="session")
def test_data_dir():
    """Create temporary directory with test data."""
    temp_dir = tempfile.mkdtemp(prefix="lamrgssl_test_")
    data_dir = Path(temp_dir)
    
    # Create BraTS-like directory structure
    for split in ['train', 'val', 'test']:
        split_dir = data_dir / split
        split_dir.mkdir(parents=True)
        
        # Create a few mock subjects
        for subject_idx in range(3):
            subject_id = f"BraTS2023_{subject_idx:03d}"
            subject_dir = split_dir / subject_id
            subject_dir.mkdir()
            
            # Create mock NIfTI files for each modality
            modalities = ['t1', 't1ce', 't2', 'flair']
            volume_shape = (64, 64, 64)
            
            for modality in modalities:
                # Create mock volume
                volume_data = TestDataGenerator.create_mock_mri_volume(
                    volume_shape, num_channels=1
                )[0]  # Single channel
                
                # Create NIfTI file if nibabel is available
                if NIB_AVAILABLE:
                    img = nib.Nifti1Image(volume_data, affine=np.eye(4))
                    nib.save(img, subject_dir / f"{subject_id}_{modality}.nii.gz")
                else:
                    # Save as numpy file if nibabel not available
                    np.save(subject_dir / f"{subject_id}_{modality}.npy", volume_data)
            
            # Create mock segmentation
            if split == 'train' and NIB_AVAILABLE:  # Only training has segmentations
                seg_data = TestDataGenerator.create_mock_segmentation(volume_shape)
                seg_img = nib.Nifti1Image(seg_data, affine=np.eye(4))
                nib.save(seg_img, subject_dir / f"{subject_id}_seg.nii.gz")
            elif split == 'train':
                seg_data = TestDataGenerator.create_mock_segmentation(volume_shape)
                np.save(subject_dir / f"{subject_id}_seg.npy", seg_data)
            
            # Create metadata
            metadata = {
                'subject_id': subject_id,
                'tumor_type': ['glioma', 'meningioma', 'pituitary'][subject_idx % 3],
                'label': subject_idx % 3,
                'modalities': modalities
            }
            
            with open(subject_dir / 'metadata.json', 'w') as f:
                json.dump(metadata, f)
    
    yield data_dir
    
    # Cleanup
    shutil.rmtree(temp_dir)

@pytest.fixture
def mock_mri_volume():
    """Create mock MRI volume."""
    return TestDataGenerator.create_mock_mri_volume()

@pytest.fixture
def mock_segmentation():
    """Create mock segmentation."""
    return TestDataGenerator.create_mock_segmentation()

@pytest.fixture
def mock_batch():
    """Create mock batch data."""
    batch_size = 2
    return {
        'image': torch.randn(batch_size, 4, 32, 32, 32),
        'label': torch.randint(0, 4, (batch_size,)),
        'subject_id': ['test_001', 'test_002'],
        'valid': torch.tensor([True, True])
    }

@pytest.fixture
def mock_graph_data():
    """Create mock graph data."""
    num_nodes = 100
    num_edges = 200
    feature_dim = 64
    
    return {
        'node_features': torch.randn(num_nodes, feature_dim),
        'edge_index': torch.randint(0, num_nodes, (2, num_edges)),
        'edge_features': torch.randn(num_edges, 2),
        'num_nodes': num_nodes,
        'num_edges': num_edges
    }

@pytest.fixture
def device():
    """Get available device for testing."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@pytest.fixture
def model_config():
    """Create test model configuration."""
    return {
        'input_channels': 4,
        'num_classes': 4,
        'base_channels': 32,
        'num_layers': 3,
        'dropout_rate': 0.1,
        'use_attention': True,
        'memory_efficient': True
    }

# Custom pytest markers
def pytest_configure(config):
    """Configure pytest with custom markers."""
    
    markers = [
        "unit: marks tests as unit tests",
        "integration: marks tests as integration tests", 
        "gpu: marks tests as requiring GPU",
        "slow: marks tests as slow running",
        "models: marks tests as model tests",
        "utils: marks tests as utility tests", 
        "config: marks tests as configuration tests",
        "datasets: marks tests as dataset tests"
    ]
    
    for marker in markers:
        config.addinivalue_line("markers", marker)

def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers automatically."""
    
    for item in items:
        # Add markers based on file path
        if "test_models" in str(item.fspath):
            item.add_marker(pytest.mark.models)
        elif "test_utils" in str(item.fspath):
            item.add_marker(pytest.mark.utils)
        elif "test_config" in str(item.fspath):
            item.add_marker(pytest.mark.config)
        elif "test_datasets" in str(item.fspath):
            item.add_marker(pytest.mark.datasets)
        
        # Add GPU marker for tests requiring CUDA
        if hasattr(item, 'function') and item.function.__name__.startswith('test_gpu'):
            item.add_marker(pytest.mark.gpu)
        
        # Add slow marker for integration tests
        if "integration" in item.name:
            item.add_marker(pytest.mark.slow)

# Skip GPU tests if CUDA not available
def pytest_runtest_setup(item):
    """Setup for individual test runs."""
    
    if item.get_closest_marker("gpu"):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
