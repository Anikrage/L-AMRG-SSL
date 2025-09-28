"""
Data Configuration for L-AMRG-SSL Framework
Defines configurations for different datasets and data processing pipelines.
"""

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
import logging

@dataclass
class BaseDataConfig:
    """Base configuration for data processing."""
    
    # Basic dataset info
    name: str = "base"
    description: str = "Base data configuration"
    num_classes: int = 4
    input_channels: int = 4
    
    # Data paths
    data_root: str = "./data"
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"
    
    # Data splits
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Image properties
    image_size: Tuple[int, int, int] = (240, 240, 155)  # Standard BraTS size
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    
    # Normalization
    normalize: bool = True
    normalization_method: str = "z_score"  # z_score, min_max, percentile
    clip_values: Optional[Tuple[float, float]] = None
    
    # Preprocessing
    preprocessing_steps: List[str] = field(default_factory=lambda: [
        "skull_stripping",
        "bias_correction", 
        "intensity_normalization",
        "resampling"
    ])
    
    # Augmentation
    augmentation_enabled: bool = True
    augmentation_probability: float = 0.8
    
    # Caching and performance
    cache_preprocessed: bool = True
    cache_dir: str = "./cache"
    num_workers: int = 4
    prefetch_factor: int = 2
    pin_memory: bool = True

@dataclass
class BraTSConfig(BaseDataConfig):
    """Configuration for BraTS (Brain Tumor Segmentation) dataset."""
    
    name: str = "brats"
    description: str = "BraTS 2024 Brain Tumor Segmentation Challenge Dataset"
    
    # BraTS specific properties
    brats_year: str = "2024"
    task: str = "segmentation"  # segmentation, classification
    
    # BraTS data structure
    modalities: List[str] = field(default_factory=lambda: ["t1", "t1ce", "t2", "flair"])
    input_channels: int = 4  # One channel per modality
    
    # BraTS labels (for segmentation)
    label_mapping: Dict[int, str] = field(default_factory=lambda: {
        0: "background",
        1: "necrotic_core",
        2: "peritumoral_edema", 
        3: "enhancing_tumor"
    })
    
    # For classification task
    tumor_types: List[str] = field(default_factory=lambda: [
        "glioma",
        "meningioma", 
        "pituitary",
        "healthy"
    ])
    num_classes: int = 4
    
    # BraTS specific preprocessing
    preprocessing_steps: List[str] = field(default_factory=lambda: [
        "load_nifti",
        "validate_modalities",
        "co_registration",
        "skull_stripping",
        "bias_correction",
        "intensity_normalization",
        "crop_to_brain",
        "resample_to_target"
    ])
    
    # BraTS augmentation
    augmentation_config: Dict[str, Any] = field(default_factory=lambda: {
        "spatial_transforms": {
            "rotation": {"range": (-15, 15), "probability": 0.5},
            "scaling": {"range": (0.9, 1.1), "probability": 0.5},
            "translation": {"range": (-10, 10), "probability": 0.3},
            "elastic_deformation": {"alpha": 100, "sigma": 10, "probability": 0.2}
        },
        "intensity_transforms": {
            "gaussian_noise": {"std": 0.1, "probability": 0.3},
            "brightness": {"range": (-0.2, 0.2), "probability": 0.3},
            "contrast": {"range": (0.8, 1.2), "probability": 0.3},
            "gamma": {"range": (0.8, 1.2), "probability": 0.3}
        },
        "medical_specific": {
            "bias_field": {"coefficients": 0.2, "probability": 0.2},
            "motion_artifacts": {"severity": "mild", "probability": 0.1},
            "ghosting": {"intensity": 0.1, "probability": 0.1}
        }
    })
    
    # Data validation
    validate_data: bool = True
    validation_checks: List[str] = field(default_factory=lambda: [
        "check_modalities_exist",
        "check_image_dimensions",
        "check_intensity_ranges",
        "check_label_consistency"
    ])

@dataclass
class KaggleConfig(BaseDataConfig):
    """Configuration for Kaggle brain tumor datasets."""
    
    name: str = "kaggle_brain_tumor"
    description: str = "Kaggle Brain Tumor Classification Dataset"
    
    # Kaggle dataset specific
    dataset_variant: str = "brain_tumor_classification"  # or "brain_tumor_mri"
    
    # Classes for classification
    num_classes: int = 4
    class_names: List[str] = field(default_factory=lambda: [
        "glioma",
        "meningioma",
        "pituitary", 
        "no_tumor"
    ])
    
    # Input format (often 2D slices)
    input_format: str = "2d_slices"  # 2d_slices, 3d_volumes
    input_channels: int = 1  # Usually grayscale
    image_size: Tuple[int, int] = (224, 224)  # 2D image size
    
    # Data organization
    data_structure: str = "class_folders"  # class_folders, csv_labels
    
    # Preprocessing for Kaggle data
    preprocessing_steps: List[str] = field(default_factory=lambda: [
        "load_image",
        "convert_to_grayscale",
        "resize_image",
        "normalize_intensity",
        "histogram_equalization"
    ])
    
    # Augmentation for 2D images
    augmentation_config: Dict[str, Any] = field(default_factory=lambda: {
        "rotation": {"range": (-30, 30), "probability": 0.6},
        "horizontal_flip": {"probability": 0.5},
        "vertical_flip": {"probability": 0.2},
        "zoom": {"range": (0.8, 1.2), "probability": 0.4},
        "shear": {"range": (-10, 10), "probability": 0.3},
        "brightness": {"range": (-0.3, 0.3), "probability": 0.4},
        "contrast": {"range": (0.7, 1.3), "probability": 0.4}
    })

@dataclass
class SyntheticDataConfig(BaseDataConfig):
    """Configuration for synthetic data generation and integration."""
    
    name: str = "synthetic_brain_mri"
    description: str = "StyleGAN2-generated synthetic brain MRI data"
    
    # Generation settings
    generator_model: str = "stylegan2"
    generator_checkpoint: Optional[str] = None
    
    # Synthesis parameters
    num_synthetic_samples: int = 1000
    truncation_psi: float = 0.7
    noise_variance: float = 1.0
    
    # Quality control
    quality_assessment: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
        "method": "graph_based_validation",
        "quality_threshold": 0.8,
        "anatomical_realism_check": True,
        "artifact_detection": True
    })
    
    # Synthetic data mixing
    synthetic_mixing_ratio: float = 0.3  # 30% synthetic in training
    domain_adaptation: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
        "method": "adversarial_adaptation",
        "adaptation_weight": 0.1
    })
    
    # Privacy and ethics
    privacy_preserving: bool = True
    remove_identifiable_features: bool = True
    anonymization_level: str = "high"  # low, medium, high
    
    # Integration with real data
    real_synthetic_balance: str = "adaptive"  # fixed, adaptive, curriculum
    curriculum_schedule: Dict[str, Any] = field(default_factory=lambda: {
        "start_synthetic_ratio": 0.1,
        "end_synthetic_ratio": 0.3,
        "progression_epochs": 20
    })

@dataclass
class DataConfig:
    """Complete data configuration combining multiple datasets."""
    
    # Primary dataset configuration
    primary_dataset: str = "brats"  # brats, kaggle, synthetic
    
    # Dataset configurations
    brats_config: BraTSConfig = field(default_factory=BraTSConfig)
    kaggle_config: KaggleConfig = field(default_factory=KaggleConfig) 
    synthetic_config: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    
    # Multi-dataset settings
    use_multiple_datasets: bool = False
    dataset_weights: Dict[str, float] = field(default_factory=lambda: {
        "brats": 0.7,
        "kaggle": 0.2,
        "synthetic": 0.1
    })
    
    # Cross-dataset validation
    cross_dataset_validation: bool = False
    validation_datasets: List[str] = field(default_factory=lambda: ["brats"])
    
    # Data loading settings
    batch_size: int = 8
    shuffle: bool = True
    drop_last: bool = True
    
    # Memory and performance
    pin_memory: bool = True
    persistent_workers: bool = True
    
    # Advanced data settings
    class_balancing: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
        "method": "weighted_sampling",  # weighted_sampling, oversampling, focal_loss
        "class_weights": None  # Auto-computed if None
    })
    
    # Data validation and monitoring
    data_validation: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
        "check_data_distribution": True,
        "monitor_data_drift": True,
        "log_data_statistics": True
    })
    
    def get_dataset_config(self, dataset_name: str) -> BaseDataConfig:
        """Get configuration for specific dataset."""
        config_mapping = {
            "brats": self.brats_config,
            "kaggle": self.kaggle_config,
            "synthetic": self.synthetic_config
        }
        
        if dataset_name not in config_mapping:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        return config_mapping[dataset_name]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def save(self, filepath: str):
        """Save configuration to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    @classmethod
    def load(cls, filepath: str) -> 'DataConfig':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**data)

# Predefined data configurations
def get_brats_only_config() -> DataConfig:
    """Get BraTS-only data configuration."""
    config = DataConfig()
    config.primary_dataset = "brats"
    config.use_multiple_datasets = False
    return config

def get_kaggle_only_config() -> DataConfig:
    """Get Kaggle-only data configuration."""
    config = DataConfig()
    config.primary_dataset = "kaggle"
    config.use_multiple_datasets = False
    return config

def get_multi_dataset_config() -> DataConfig:
    """Get multi-dataset configuration."""
    config = DataConfig()
    config.use_multiple_datasets = True
    config.cross_dataset_validation = True
    config.validation_datasets = ["brats", "kaggle"]
    return config

def get_synthetic_enhanced_config() -> DataConfig:
    """Get synthetic data enhanced configuration."""
    config = DataConfig()
    config.primary_dataset = "brats"
    config.synthetic_config.synthetic_mixing_ratio = 0.4
    config.dataset_weights = {
        "brats": 0.6,
        "synthetic": 0.4
    }
    return config

def get_lightweight_data_config() -> DataConfig:
    """Get memory-optimized data configuration."""
    config = DataConfig()
    config.batch_size = 4
    config.brats_config.cache_preprocessed = False
    config.brats_config.num_workers = 2
    config.synthetic_config.num_synthetic_samples = 500
    return config

# Factory functions
def create_data_config(
    dataset_type: str = "brats",
    batch_size: int = 8,
    use_synthetic: bool = True,
    synthetic_ratio: float = 0.3,
    **overrides
) -> DataConfig:
    """Create custom data configuration."""
    
    # Base configurations
    base_configs = {
        "brats": get_brats_only_config,
        "kaggle": get_kaggle_only_config,
        "multi": get_multi_dataset_config,
        "synthetic": get_synthetic_enhanced_config,
        "lightweight": get_lightweight_data_config
    }
    
    if dataset_type not in base_configs:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    config = base_configs[dataset_type]()
    
    # Apply parameters
    config.batch_size = batch_size
    
    if use_synthetic:
        config.synthetic_config.synthetic_mixing_ratio = synthetic_ratio
    
    # Apply custom overrides
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            logging.warning(f"Unknown data config parameter: {key}")
    
    return config

def get_data_config(config_name: str = "brats") -> DataConfig:
    """Get data configuration by name."""
    configs = {
        "brats": get_brats_only_config,
        "kaggle": get_kaggle_only_config,
        "multi": get_multi_dataset_config,
        "synthetic": get_synthetic_enhanced_config,
        "lightweight": get_lightweight_data_config
    }
    
    if config_name not in configs:
        available = list(configs.keys())
        raise ValueError(f"Unknown config: {config_name}. Available: {available}")
    
    return configs[config_name]()

# Configuration validation
def validate_data_config(config: DataConfig) -> List[str]:
    """Validate data configuration and return warnings."""
    warnings = []
    
    # Batch size validation
    if config.batch_size == 1:
        warnings.append("batch_size=1 may cause BatchNorm issues")
    
    if config.batch_size > 32:
        warnings.append("Large batch_size may cause memory issues")
    
    # Dataset weights validation
    if config.use_multiple_datasets:
        total_weight = sum(config.dataset_weights.values())
        if abs(total_weight - 1.0) > 0.001:
            warnings.append(f"Dataset weights sum to {total_weight}, should be 1.0")
    
    # Synthetic data validation
    if config.synthetic_config.synthetic_mixing_ratio > 0.5:
        warnings.append("High synthetic ratio (>50%) may affect model performance")
    
    # Path validation
    dataset_config = config.get_dataset_config(config.primary_dataset)
    data_root = Path(dataset_config.data_root)
    if not data_root.exists() and config.primary_dataset != "synthetic":
        warnings.append(f"Data root does not exist: {data_root}")
    
    return warnings
