"""
Global Settings for L-AMRG-SSL Framework
Centralized configuration management with environment-based overrides.
"""

import os
import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import torch

@dataclass
class GlobalSettings:
    """Global settings for the L-AMRG-SSL framework."""
    
    # Project Information
    project_name: str = "L-AMRG-SSL"
    version: str = "1.0.0"
    author: str = "Anik Halder"
    description: str = "Lightweight Adaptive Multi-Resolution Graph-Enhanced Self-Supervised Learning"
    
    # Environment Settings
    environment: str = "development"  # development, testing, production
    debug: bool = True
    verbose: bool = True
    
    # Computational Resources
    device: str = "auto"  # auto, cpu, cuda, mps
    max_memory_gb: float = 2.0
    num_workers: int = 4
    pin_memory: bool = True
    mixed_precision: bool = True
    
    # Directory Structure
    project_root: str = "."
    data_root: str = "./data"
    experiments_root: str = "./experiments"
    models_root: str = "./models" 
    logs_root: str = "./logs"
    cache_root: str = "./cache"
    
    # Dataset Paths
    brats_path: Optional[str] = None
    kaggle_path: Optional[str] = None
    synthetic_path: Optional[str] = None
    
    # Model Checkpoints
    checkpoint_dir: str = "./checkpoints"
    pretrained_models_dir: str = "./pretrained"
    best_model_path: Optional[str] = None
    
    # Logging Configuration
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: Optional[str] = None
    tensorboard_dir: str = "./tensorboard"
    wandb_project: Optional[str] = None
    
    # Training Configuration
    random_seed: int = 42
    deterministic: bool = True
    benchmark_cudnn: bool = False
    
    # Performance Monitoring
    profile_memory: bool = False
    profile_time: bool = False
    save_memory_stats: bool = True
    
    # Safety and Validation
    validate_inputs: bool = True
    strict_loading: bool = True
    safe_mode: bool = True
    
    # Medical Imaging Specific
    target_vram_gb: float = 2.0
    memory_efficiency_mode: bool = True
    adaptive_batch_sizing: bool = True
    thermal_monitoring: bool = False
    
    # Feature Flags
    enable_synthetic_data: bool = True
    enable_graph_processing: bool = True
    enable_multi_resolution: bool = True
    enable_uncertainty_estimation: bool = True
    enable_early_termination: bool = True
    
    # Advanced Settings
    graph_sparsity_ratio: float = 0.7
    confidence_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "tau1": 0.4,
        "tau2": 0.7,
        "high_confidence": 0.85,
        "low_confidence": 0.3
    })
    
    resolution_levels: Dict[str, int] = field(default_factory=lambda: {
        "coarse": 32,
        "medium": 64, 
        "fine": 128
    })
    
    # Privacy and Ethics
    anonymize_data: bool = True
    enable_privacy_checks: bool = True
    ethical_compliance: bool = True
    
    def __post_init__(self):
        """Post-initialization processing."""
        
        # Auto-detect device if needed
        if self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        
        # Convert string paths to Path objects for consistency
        self.project_root = Path(self.project_root).resolve()
        self.data_root = Path(self.data_root)
        self.experiments_root = Path(self.experiments_root)
        self.models_root = Path(self.models_root)
        self.logs_root = Path(self.logs_root)
        self.cache_root = Path(self.cache_root)
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.pretrained_models_dir = Path(self.pretrained_models_dir)
        
        # Create directories if they don't exist
        if self.environment == "development":
            self._create_directories()
        
        # Set up logging
        self._setup_logging()
    
    def _create_directories(self):
        """Create necessary directories."""
        directories = [
            self.data_root,
            self.experiments_root,
            self.models_root,
            self.logs_root,
            self.cache_root,
            self.checkpoint_dir,
            self.pretrained_models_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def _setup_logging(self):
        """Set up logging configuration."""
        logging.basicConfig(
            level=getattr(logging, self.log_level.upper()),
            format=self.log_format,
            handlers=[
                logging.StreamHandler(),
                *([logging.FileHandler(self.log_file)] if self.log_file else [])
            ]
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary."""
        return asdict(self)
    
    def save(self, filepath: str):
        """Save settings to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    @classmethod
    def load(cls, filepath: str) -> 'GlobalSettings':
        """Load settings from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**data)
    
    def get_device(self) -> torch.device:
        """Get PyTorch device object."""
        return torch.device(self.device)
    
    def is_gpu_available(self) -> bool:
        """Check if GPU is available and being used."""
        return self.device in ["cuda", "mps"] and (
            torch.cuda.is_available() if self.device == "cuda" 
            else torch.backends.mps.is_available()
        )
    
    def get_memory_limit(self) -> int:
        """Get memory limit in bytes."""
        return int(self.max_memory_gb * 1024**3)
    
    def update_from_env(self):
        """Update settings from environment variables."""
        env_mappings = {
            'LAMRGSSL_DEVICE': 'device',
            'LAMRGSSL_MAX_MEMORY_GB': ('max_memory_gb', float),
            'LAMRGSSL_DEBUG': ('debug', lambda x: x.lower() == 'true'),
            'LAMRGSSL_DATA_ROOT': 'data_root',
            'LAMRGSSL_BRATS_PATH': 'brats_path',
            'LAMRGSSL_LOG_LEVEL': 'log_level',
            'LAMRGSSL_RANDOM_SEED': ('random_seed', int),
            'LAMRGSSL_NUM_WORKERS': ('num_workers', int)
        }
        
        for env_var, config_key in env_mappings.items():
            env_value = os.environ.get(env_var)
            if env_value is not None:
                if isinstance(config_key, tuple):
                    config_key, converter = config_key
                    env_value = converter(env_value)
                else:
                    converter = str
                setattr(self, config_key, env_value)

# Global settings instance
_global_settings: Optional[GlobalSettings] = None

def get_settings() -> GlobalSettings:
    """Get global settings instance (singleton pattern)."""
    global _global_settings
    if _global_settings is None:
        _global_settings = GlobalSettings()
        _global_settings.update_from_env()
    return _global_settings

def update_settings(**kwargs):
    """Update global settings."""
    global _global_settings
    settings = get_settings()
    for key, value in kwargs.items():
        if hasattr(settings, key):
            setattr(settings, key, value)
        else:
            raise ValueError(f"Invalid setting: {key}")

def reset_settings_to_default():
    """Reset settings to default values."""
    global _global_settings
    _global_settings = GlobalSettings()
    _global_settings.update_from_env()

# Environment-specific configurations
def get_development_settings() -> GlobalSettings:
    """Get development-specific settings."""
    settings = GlobalSettings()
    settings.environment = "development"
    settings.debug = True
    settings.verbose = True
    settings.log_level = "DEBUG"
    settings.validate_inputs = True
    settings.safe_mode = True
    return settings

def get_production_settings() -> GlobalSettings:
    """Get production-specific settings."""
    settings = GlobalSettings()
    settings.environment = "production"
    settings.debug = False
    settings.verbose = False
    settings.log_level = "INFO"
    settings.benchmark_cudnn = True
    settings.mixed_precision = True
    return settings

def get_testing_settings() -> GlobalSettings:
    """Get testing-specific settings."""
    settings = GlobalSettings()
    settings.environment = "testing"
    settings.debug = True
    settings.deterministic = True
    settings.benchmark_cudnn = False
    settings.num_workers = 0  # Disable multiprocessing for testing
    return settings

# Configuration validation
def validate_settings(settings: GlobalSettings) -> List[str]:
    """Validate settings and return list of warnings/errors."""
    warnings = []
    
    # Memory validation
    if settings.max_memory_gb < 1.0:
        warnings.append(f"Low memory limit: {settings.max_memory_gb}GB may cause issues")
    
    if settings.max_memory_gb > 32.0:
        warnings.append(f"High memory limit: {settings.max_memory_gb}GB may be unnecessary")
    
    # Device validation
    if settings.device == "cuda" and not torch.cuda.is_available():
        warnings.append("CUDA device specified but not available, falling back to CPU")
    
    # Path validation
    if not settings.project_root.exists():
        warnings.append(f"Project root does not exist: {settings.project_root}")
    
    # Training configuration validation
    if settings.num_workers < 0:
        warnings.append("num_workers should be >= 0")
    
    if settings.random_seed < 0:
        warnings.append("random_seed should be >= 0")
    
    return warnings
