"""
Model Components Module for L-AMRG-SSL
Provides modular building blocks for the framework.
"""

# Import encoders
from .encoders import (
    MobileNetEncoder3D,
    ResolutionEncoder,
    EfficientEncoder,
    create_encoder
)

# Import graph blocks
from .graph_blocks import (
    GraphConvolutionBlock,
    MessagePassingBlock,
    GraphAttentionBlock,
    GraphPoolingBlock,
    SparseGraphBlock
)

# Import SSL modules
from .ssl_modules import (
    GlobalContrastiveModule,
    LocalContrastiveModule,
    PretextTaskModule,
    ContrastiveProjector,
    MomentumEncoder
)

# Import synthetic data generator
from .synthetic_data_generator import (
    SyntheticDataGenerator,
    StyleGANGenerator,
    QualityValidator,
    AnatomicalRealism
)

__all__ = [
    # Encoders
    'MobileNetEncoder3D',
    'ResolutionEncoder', 
    'EfficientEncoder',
    'create_encoder',
    
    # Graph blocks
    'GraphConvolutionBlock',
    'MessagePassingBlock',
    'GraphAttentionBlock', 
    'GraphPoolingBlock',
    'SparseGraphBlock',
    
    # SSL modules
    'GlobalContrastiveModule',
    'LocalContrastiveModule',
    'PretextTaskModule',
    'ContrastiveProjector',
    'MomentumEncoder',
    
    # Synthetic data
    'SyntheticDataGenerator',
    'StyleGANGenerator', 
    'QualityValidator',
    'AnatomicalRealism'
]

# Version info
__version__ = "1.0.0"
__author__ = "Anik Halder"
