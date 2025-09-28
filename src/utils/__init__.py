"""
Utilities Module for L-AMRG-SSL Framework
Comprehensive utilities for data processing, evaluation, and visualization.
"""

# Data preprocessing utilities
from .data_preprocessing import (
    MedicalImagePreprocessor,
    BraTSPreprocessor,
    NormalizationTransforms,
    AugmentationPipeline,
    preprocess_mri_volume,
    normalize_intensity,
    resample_image,
    apply_bias_correction
)

# Graph construction utilities
from .graph_construction import (
    GraphBuilder,
    KNNGraphBuilder,
    RadiusGraphBuilder,
    SpatialGraphBuilder,
    FeatureGraphBuilder,
    build_knn_graph,
    build_spatial_graph,
    compute_edge_features,
    prune_graph_edges
)

# Visualization utilities
from .visualization import (
    MRIVisualizer,
    GraphVisualizer,
    TrainingVisualizer,
    plot_mri_slices,
    plot_graph_network,
    plot_training_curves,
    create_confusion_matrix,
    visualize_feature_maps
)

# Evaluation metrics
from .evaluation_metrics import (
    MedicalMetrics,
    ClassificationMetrics,
    SegmentationMetrics,
    UncertaintyMetrics,
    compute_dice_score,
    compute_hausdorff_distance,
    compute_auc_score,
    evaluate_uncertainty,
    bootstrap_confidence_interval
)

__all__ = [
    # Data preprocessing
    'MedicalImagePreprocessor',
    'BraTSPreprocessor', 
    'NormalizationTransforms',
    'AugmentationPipeline',
    'preprocess_mri_volume',
    'normalize_intensity',
    'resample_image',
    'apply_bias_correction',
    
    # Graph construction
    'GraphBuilder',
    'KNNGraphBuilder',
    'RadiusGraphBuilder', 
    'SpatialGraphBuilder',
    'FeatureGraphBuilder',
    'build_knn_graph',
    'build_spatial_graph',
    'compute_edge_features',
    'prune_graph_edges',
    
    # Visualization
    'MRIVisualizer',
    'GraphVisualizer',
    'TrainingVisualizer',
    'plot_mri_slices',
    'plot_graph_network',
    'plot_training_curves',
    'create_confusion_matrix',
    'visualize_feature_maps',
    
    # Evaluation metrics
    'MedicalMetrics',
    'ClassificationMetrics',
    'SegmentationMetrics', 
    'UncertaintyMetrics',
    'compute_dice_score',
    'compute_hausdorff_distance',
    'compute_auc_score',
    'evaluate_uncertainty',
    'bootstrap_confidence_interval'
]

# Version info
__version__ = "1.0.0"
__author__ = "Anik Halder"
