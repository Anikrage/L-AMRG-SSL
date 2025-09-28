"""
Datasets Module for L-AMRG-SSL Framework
Medical imaging datasets with specialized transforms and data loading.
"""

# Import main dataset classes
from .brats_dataset import (
    BraTSDataset,
    BraTSClassificationDataset,
    BraTSSegmentationDataset,
    BraTSMultiModalDataset
)

# Import dataset factory
from .dataset_factory import (
    DatasetFactory,
    create_dataset,
    get_available_datasets,
    register_dataset
)

# Import transforms
from .transforms import (
    MedicalTransforms,
    Compose,
    ToTensor,
    Normalize,
    Resize3D,
    RandomRotation3D,
    RandomFlip3D,
    IntensityJitter,
    RandomNoise,
    ElasticDeformation,
    BiasFieldCorrection,
    CropToNonZero,
    PadToSize,
    RandomCrop3D
)

__all__ = [
    # BraTS datasets
    'BraTSDataset',
    'BraTSClassificationDataset', 
    'BraTSSegmentationDataset',
    'BraTSMultiModalDataset',
    
    # Dataset factory
    'DatasetFactory',
    'create_dataset',
    'get_available_datasets',
    'register_dataset',
    
    # Transforms
    'MedicalTransforms',
    'Compose',
    'ToTensor',
    'Normalize',
    'Resize3D',
    'RandomRotation3D',
    'RandomFlip3D',
    'IntensityJitter',
    'RandomNoise', 
    'ElasticDeformation',
    'BiasFieldCorrection',
    'CropToNonZero',
    'PadToSize',
    'RandomCrop3D'
]

# Version info
__version__ = "1.0.0"
__author__ = "Anik Halder"
