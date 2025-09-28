"""
Model Configuration for L-AMRG-SSL Framework
Defines configurations for all four phases and their integration.
"""

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
import logging

@dataclass 
class AMRConfig:
    """Configuration for Adaptive Multi-Resolution (Phase I)."""
    
    # Resolution levels
    resolution_levels: Dict[str, int] = field(default_factory=lambda: {
        "coarse": 32,
        "medium": 64, 
        "fine": 128
    })
    
    # Confidence thresholds for early termination
    confidence_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "tau1": 0.4,  # Threshold to progress from coarse to medium
        "tau2": 0.7   # Threshold to progress from medium to fine
    })
    
    # Encoder configuration  
    encoder_config: Dict[str, Any] = field(default_factory=lambda: {
        "base_channels": 32,
        "expansion_factor": 6,
        "dropout_rate": 0.2,
        "activation": "relu6",
        "normalization": "batch_norm"
    })
    
    # Processing options
    early_termination: bool = True
    force_full_resolution: bool = False
    memory_efficient_mode: bool = True
    adaptive_pooling_size: Tuple[int, int, int] = (4, 4, 4)
    
    # Performance targets
    target_compute_reduction: float = 0.35  # 30-40% reduction target
    max_memory_per_resolution: Dict[str, float] = field(default_factory=lambda: {
        "coarse": 0.5,   # GB
        "medium": 1.0,   # GB  
        "fine": 2.0      # GB
    })

@dataclass
class GNNConfig:
    """Configuration for Resource-Aware Graph Neural Network (Phase II)."""
    
    # Graph construction
    k_neighbors: int = 8
    adaptive_k: bool = True
    k_range: Tuple[int, int] = (4, 8)
    
    # Graph sparsification  
    adjacency_density: float = 0.3  # Target 30% density
    edge_pruning_ratio: float = 0.7  # Prune 70% of edges
    importance_threshold: float = 0.1
    
    # Graph neural network architecture
    num_graph_layers: int = 2
    hidden_dim: int = 64
    message_passing_steps: int = 2
    
    # Memory optimization
    cpu_gpu_optimization: bool = True
    memory_efficient_transfer: bool = True
    sparse_operations: bool = True
    
    # Graph convolution settings
    conv_type: str = "gcn"  # gcn, sage, gat
    aggregation: str = "mean"  # mean, max, sum
    normalization: bool = True
    dropout_rate: float = 0.1
    
    # Dynamic sparsification
    adaptive_sparsity: bool = True
    tumor_aware_connectivity: bool = True
    background_pruning_aggressive: bool = True
    
    # Performance targets
    target_memory_reduction: float = 0.6  # 60% memory reduction target
    max_nodes_per_graph: int = 1024
    max_edges_per_graph: int = 4096

@dataclass
class SSLConfig:
    """Configuration for Hierarchical Self-Supervised Learning (Phase III)."""
    
    # Global contrastive learning
    global_contrastive: Dict[str, Any] = field(default_factory=lambda: {
        "temperature": 0.07,
        "projection_dim": 128,
        "num_negatives": 64,
        "momentum": 0.999,
        "queue_size": 65536
    })
    
    # Local contrastive learning
    local_contrastive: Dict[str, Any] = field(default_factory=lambda: {
        "patch_size": 16,
        "overlap": 0.5,
        "temperature": 0.1,
        "projection_dim": 64,
        "max_patches": 256
    })
    
    # Synthetic data integration
    synthetic_data_config: Dict[str, Any] = field(default_factory=lambda: {
        "quality_threshold": 0.8,
        "synthetic_ratio": 0.3,  # 30% synthetic data
        "domain_adaptation": True,
        "quality_assessment": "graph_based"
    })
    
    # Pretext tasks
    pretext_tasks: List[str] = field(default_factory=lambda: [
        "inpainting",
        "context_prediction", 
        "rotation_prediction",
        "anatomical_restoration"
    ])
    
    # StyleGAN integration
    stylegan_config: Dict[str, Any] = field(default_factory=lambda: {
        "model_path": None,
        "truncation_psi": 0.7,
        "num_synthetic_samples": 1000,
        "validate_anatomical_realism": True
    })
    
    # Learning parameters
    ssl_weight: float = 0.5
    warmup_epochs: int = 10
    momentum_update: bool = True

@dataclass  
class UncertaintyConfig:
    """Configuration for Uncertainty-Guided Adaptive Processing (Phase IV)."""
    
    # Monte Carlo Dropout
    mc_dropout: Dict[str, Any] = field(default_factory=lambda: {
        "num_samples": 8,
        "dropout_rate": 0.1,
        "sampling_strategy": "memory_efficient"
    })
    
    # Adaptive resource allocation
    adaptive_allocation: Dict[str, Any] = field(default_factory=lambda: {
        "confidence_based_scaling": True,
        "dynamic_batch_adjustment": True,
        "thermal_management": True
    })
    
    # Quality assurance
    quality_assurance: Dict[str, Any] = field(default_factory=lambda: {
        "reliability_threshold": 0.85,
        "failure_detection": True,
        "graceful_degradation": True
    })
    
    # System optimization
    system_optimization: Dict[str, Any] = field(default_factory=lambda: {
        "memory_monitoring": True,
        "dynamic_batch_size": True,
        "thermal_awareness": True,
        "max_memory_gb": 2.0
    })
    
    # Uncertainty estimation methods
    uncertainty_methods: List[str] = field(default_factory=lambda: [
        "mc_dropout",
        "deep_ensembles", 
        "entropy_based"
    ])

@dataclass
class TrainingConfig:
    """Training configuration for L-AMRG-SSL."""
    
    # Basic training parameters
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 8
    max_epochs: int = 100
    warmup_epochs: int = 5
    
    # Learning rate scheduling
    scheduler_type: str = "cosine"  # cosine, step, plateau
    scheduler_params: Dict[str, Any] = field(default_factory=lambda: {
        "eta_min": 1e-7,
        "T_max": 100
    })
    
    # Optimization
    optimizer: str = "adamw"
    optimizer_params: Dict[str, Any] = field(default_factory=lambda: {
        "betas": (0.9, 0.999),
        "eps": 1e-8
    })
    
    # Loss configuration
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "classification": 1.0,
        "ssl_global": 0.3,
        "ssl_local": 0.2,
        "graph_regularization": 0.05,
        "uncertainty_regularization": 0.1
    })
    
    # Data augmentation
    augmentation_config: Dict[str, Any] = field(default_factory=lambda: {
        "spatial_transforms": True,
        "intensity_transforms": True,
        "noise_injection": True,
        "synthetic_mixing": True
    })
    
    # Validation and monitoring
    validation_frequency: int = 5  # Every N epochs
    save_frequency: int = 10
    log_frequency: int = 100  # Every N batches
    
    # Early stopping
    early_stopping: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
        "patience": 15,
        "monitor": "val_accuracy",
        "min_delta": 0.001
    })
    
    # Gradient management
    gradient_clip_val: float = 1.0
    gradient_accumulation_steps: int = 1
    
    # Mixed precision
    mixed_precision: bool = True
    loss_scale: str = "dynamic"

@dataclass
class ModelConfig:
    """Complete model configuration combining all phases."""
    
    # Basic model info
    model_name: str = "L-AMRG-SSL"
    version: str = "1.0.0"
    input_channels: int = 4  # T1, T1CE, T2, FLAIR
    num_classes: int = 4     # glioma, meningioma, pituitary, healthy
    
    # Phase configurations
    amr_config: AMRConfig = field(default_factory=AMRConfig)
    gnn_config: GNNConfig = field(default_factory=GNNConfig)
    ssl_config: SSLConfig = field(default_factory=SSLConfig)
    uncertainty_config: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Integration settings
    phase_weights: Dict[str, float] = field(default_factory=lambda: {
        "amr": 1.0,
        "gnn": 1.0, 
        "ssl": 1.0,
        "uncertainty": 1.0
    })
    
    # Feature fusion
    fusion_strategy: str = "concatenate"  # concatenate, attention, weighted
    fusion_hidden_dim: int = 256
    
    # Memory management
    memory_efficient_mode: bool = True
    max_memory_usage: float = 2.0  # GB
    dynamic_memory_allocation: bool = True
    
    # Deployment configuration
    deployment_config: Dict[str, Any] = field(default_factory=lambda: {
        "target_hardware": "standard_gpu",  # standard_gpu, high_end_gpu, cpu_only
        "inference_batch_size": 1,
        "optimize_for_speed": False,
        "optimize_for_memory": True
    })
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def save(self, filepath: str):
        """Save configuration to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    @classmethod
    def load(cls, filepath: str) -> 'ModelConfig':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**data)
    
    def get_phase_config(self, phase: str) -> Union[AMRConfig, GNNConfig, SSLConfig, UncertaintyConfig]:
        """Get configuration for specific phase."""
        phase_mapping = {
            "amr": self.amr_config,
            "gnn": self.gnn_config,
            "ssl": self.ssl_config,
            "uncertainty": self.uncertainty_config
        }
        if phase not in phase_mapping:
            raise ValueError(f"Unknown phase: {phase}. Available: {list(phase_mapping.keys())}")
        return phase_mapping[phase]
    
    def update_phase_config(self, phase: str, **kwargs):
        """Update configuration for specific phase."""
        phase_config = self.get_phase_config(phase)
        for key, value in kwargs.items():
            if hasattr(phase_config, key):
                setattr(phase_config, key, value)
            else:
                raise ValueError(f"Invalid configuration key '{key}' for phase '{phase}'")
    
    def validate(self) -> List[str]:
        """Validate configuration and return warnings."""
        warnings = []
        
        # Memory validation
        total_memory_estimate = (
            max(self.amr_config.max_memory_per_resolution.values()) +
            (self.gnn_config.hidden_dim * self.gnn_config.max_nodes_per_graph * 4 / 1e9) +  # Rough estimate
            0.5  # SSL overhead
        )
        
        if total_memory_estimate > self.max_memory_usage:
            warnings.append(f"Estimated memory usage ({total_memory_estimate:.2f}GB) exceeds limit ({self.max_memory_usage}GB)")
        
        # Architecture validation
        if self.input_channels != 4:
            warnings.append("Input channels != 4 may not work optimally with BraTS data")
        
        if self.num_classes < 2:
            warnings.append("num_classes should be >= 2")
        
        # Training validation
        if self.training_config.batch_size == 1:
            warnings.append("batch_size=1 may cause issues with BatchNorm layers")
        
        return warnings

# Predefined configurations
def get_default_config() -> ModelConfig:
    """Get default L-AMRG-SSL configuration."""
    return ModelConfig()

def get_lightweight_config() -> ModelConfig:
    """Get memory-optimized configuration."""
    config = ModelConfig()
    
    # Reduce AMR complexity
    config.amr_config.encoder_config["base_channels"] = 16
    config.amr_config.resolution_levels = {"coarse": 32, "medium": 64}
    
    # Reduce GNN complexity  
    config.gnn_config.hidden_dim = 32
    config.gnn_config.num_graph_layers = 1
    config.gnn_config.k_neighbors = 4
    
    # Reduce SSL complexity
    config.ssl_config.global_contrastive["projection_dim"] = 64
    config.ssl_config.local_contrastive["projection_dim"] = 32
    
    # Optimize training
    config.training_config.batch_size = 4
    config.max_memory_usage = 1.0
    
    return config

def get_high_performance_config() -> ModelConfig:
    """Get high-performance configuration."""
    config = ModelConfig()
    
    # Increase AMR complexity
    config.amr_config.encoder_config["base_channels"] = 64
    config.amr_config.resolution_levels = {"coarse": 32, "medium": 64, "fine": 128, "ultra": 256}
    
    # Increase GNN complexity
    config.gnn_config.hidden_dim = 128 
    config.gnn_config.num_graph_layers = 3
    config.gnn_config.k_neighbors = 12
    
    # Increase SSL complexity
    config.ssl_config.global_contrastive["projection_dim"] = 256
    config.ssl_config.local_contrastive["projection_dim"] = 128
    
    # Optimize for performance
    config.training_config.batch_size = 16
    config.max_memory_usage = 8.0
    config.memory_efficient_mode = False
    
    return config

def get_brats_optimized_config() -> ModelConfig:
    """Get BraTS dataset optimized configuration."""
    config = ModelConfig()
    
    # BraTS specific settings
    config.input_channels = 4  # T1, T1CE, T2, FLAIR
    config.num_classes = 4     # Enhanced tumor, tumor core, whole tumor, background
    
    # Optimize for BraTS image sizes
    config.amr_config.resolution_levels = {"coarse": 64, "medium": 128, "fine": 240}
    config.amr_config.adaptive_pooling_size = (8, 8, 8)
    
    # BraTS-specific augmentation
    config.training_config.augmentation_config.update({
        "elastic_deformation": True,
        "bias_field_correction": True,
        "histogram_matching": True
    })
    
    return config

# Configuration factory functions
def create_custom_config(
    base_config: str = "default",
    memory_limit: float = 2.0,
    num_classes: int = 4,
    input_channels: int = 4,
    **overrides
) -> ModelConfig:
    """Create custom configuration with specific parameters."""
    
    # Get base configuration
    base_configs = {
        "default": get_default_config,
        "lightweight": get_lightweight_config, 
        "high_performance": get_high_performance_config,
        "brats": get_brats_optimized_config
    }
    
    if base_config not in base_configs:
        raise ValueError(f"Unknown base config: {base_config}")
    
    config = base_configs[base_config]()
    
    # Apply basic parameters
    config.max_memory_usage = memory_limit
    config.num_classes = num_classes
    config.input_channels = input_channels
    
    # Apply custom overrides
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            logging.warning(f"Unknown config parameter: {key}")
    
    return config

def get_model_config(config_name: str = "default") -> ModelConfig:
    """Get model configuration by name."""
    configs = {
        "default": get_default_config,
        "lightweight": get_lightweight_config,
        "high_performance": get_high_performance_config, 
        "brats": get_brats_optimized_config
    }
    
    if config_name not in configs:
        available = list(configs.keys())
        raise ValueError(f"Unknown config: {config_name}. Available: {available}")
    
    return configs[config_name]()

def validate_model_config(config: ModelConfig) -> bool:
    """Validate model configuration."""
    warnings = config.validate()
    
    if warnings:
        for warning in warnings:
            logging.warning(f"Model config warning: {warning}")
    
    return len(warnings) == 0
