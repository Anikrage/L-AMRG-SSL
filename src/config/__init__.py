"""
Configuration module for L-AMRG-SSL
Provides centralized configuration management for the entire framework.
"""

from .settings import (
    GlobalSettings,
    get_settings,
    update_settings,
    reset_settings_to_default
)

from .model_config import (
    ModelConfig,
    get_model_config,
    create_custom_config,
    validate_model_config
)

from .data_config import (
    DataConfig,
    BraTSConfig,
    KaggleConfig,
    SyntheticDataConfig,
    get_data_config,
    create_data_config
)

__all__ = [
    # Settings
    'GlobalSettings',
    'get_settings', 
    'update_settings',
    'reset_settings_to_default',
    
    # Model Configuration
    'ModelConfig',
    'get_model_config',
    'create_custom_config', 
    'validate_model_config',
    
    # Data Configuration
    'DataConfig',
    'BraTSConfig',
    'KaggleConfig', 
    'SyntheticDataConfig',
    'get_data_config',
    'create_data_config'
]

# Version info
__version__ = "1.0.0"
__author__ = "Anik Halder"
__description__ = "L-AMRG-SSL Configuration Management"
