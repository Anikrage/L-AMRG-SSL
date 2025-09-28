"""
Tests for evaluation metrics.
"""

import pytest
import torch
import numpy as np
from unittest.mock import patch, MagicMock

from src.utils.evaluation_metrics import (
    ClassificationMetrics, SegmentationMetrics, UncertaintyMetrics,
    compute_dice_score, compute_auc_score, comprehensive_evaluation
)
from ..test_utils import assert_tensor_range

class TestClassificationMetrics:
    """Test classification metrics."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_init(self):
        """Test metrics initialization."""
        metrics = ClassificationMetrics(
            num_classes=4,
            class_names=['glioma', 'meningioma', 'pituitary', 'healthy']
        )
        
        assert metrics.num_classes == 4
        assert len(metrics.class_names) == 4
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_basic_metrics(self):
        """Test basic classification metrics."""
        metrics = ClassificationMetrics(num_classes=3)
        
        # Perfect predictions
        predictions = np.array([0, 1, 2, 0, 1, 2])
        targets = np.array([0, 1, 2, 0, 1, 2])
        
        results = metrics.compute(predictions, targets)
        
        assert 'accuracy' in results
        assert 'precision' in results
        assert 'recall' in results
        assert 'f1_score' in results
        
        # Perfect accuracy
        assert results['accuracy'] == 1.0
        assert results['f1_score'] == 1.0
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_with_probabilities(self):
        """Test metrics with probability scores."""
        metrics = ClassificationMetrics(num_classes=3)
        
        predictions = np.array([0, 1, 2, 1])
        targets = np.array([0, 1, 2, 2])
        probabilities = np.array([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9],
            [0.2, 0.6, 0.2]
        ])
        
        results = metrics.compute(predictions, targets, probabilities)
        
        assert 'accuracy' in results
        # Should have AUC metrics when probabilities provided
        if 'auc_roc_ovr' in results:  # Only if sklearn available
            assert results['auc_roc_ovr'] >= 0.0
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_per_class_metrics(self):
        """Test per-class metrics computation."""
        metrics = ClassificationMetrics(
            num_classes=3,
            class_names=['class_0', 'class_1', 'class_2']
        )
        
        predictions = np.array([0, 1, 2, 0, 1, 1])
        targets = np.array([0, 1, 2, 1, 1, 2])
        
        results = metrics.compute(predictions, targets)
        
        # Should have per-class metrics
        for class_name in ['class_0', 'class_1', 'class_2']:
            assert f'{class_name}_precision' in results
            assert f'{class_name}_recall' in results
            assert f'{class_name}_f1' in results

class TestSegmentationMetrics:
    """Test segmentation metrics."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_dice_score_computation(self):
        """Test Dice score computation."""
        metrics = SegmentationMetrics(num_classes=3)
        
        # Create simple test masks
        predictions = np.array([
            [[0, 0, 1], [1, 1, 2], [2, 2, 0]],
            [[1, 1, 2], [2, 0, 0], [0, 1, 1]]
        ])
        
        targets = np.array([
            [[0, 0, 1], [1, 1, 2], [2, 2, 0]],  # Perfect match
            [[1, 1, 1], [2, 0, 0], [0, 2, 2]]   # Some differences
        ])
        
        results = metrics.compute(predictions, targets)
        
        assert 'mean_dice' in results
        assert 'dice_class_1' in results
        assert 'dice_class_2' in results
        
        # Dice scores should be between 0 and 1
        assert 0 <= results['mean_dice'] <= 1
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_iou_computation(self):
        """Test IoU score computation."""
        metrics = SegmentationMetrics(num_classes=2)
        
        # Simple binary case
        predictions = np.array([[0, 1, 1], [1, 1, 0]])
        targets = np.array([[0, 1, 0], [1, 1, 1]])
        
        results = metrics.compute(predictions, targets)
        
        assert 'mean_iou' in results
        assert 'iou_class_1' in results
        
        # IoU should be reasonable
        assert 0 <= results['mean_iou'] <= 1
    
    @pytest.mark.utils 
    @pytest.mark.unit
    def test_perfect_segmentation(self):
        """Test with perfect segmentation."""
        metrics = SegmentationMetrics(num_classes=2)
        
        # Identical predictions and targets
        mask = np.array([[0, 1, 1], [1, 0, 0]])
        
        results = metrics.compute(mask, mask)
        
        # Perfect segmentation should give Dice=1, IoU=1
        assert results['mean_dice'] == 1.0
        assert results['mean_iou'] == 1.0

class TestUncertaintyMetrics:
    """Test uncertainty metrics."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_basic_uncertainty_metrics(self):
        """Test basic uncertainty evaluation."""
        metrics = UncertaintyMetrics(num_classes=3)
        
        predictions = np.array([0, 1, 2, 1])
        targets = np.array([0, 1, 2, 2])
        uncertainties = np.array([0.1, 0.2, 0.05, 0.8])  # High uncertainty for wrong prediction
        
        results = metrics.compute(predictions, targets, uncertainties)
        
        # Should have uncertainty-related metrics
        assert 'uncertainty_correlation' in results or 'uncertainty_auroc' in results
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_calibration_metrics(self):
        """Test calibration metrics."""
        metrics = UncertaintyMetrics(num_classes=2)
        
        predictions = np.array([0, 1, 0, 1])
        targets = np.array([0, 1, 0, 0])
        uncertainties = np.array([0.1, 0.1, 0.2, 0.5])
        probabilities = np.array([
            [0.9, 0.1],
            [0.2, 0.8], 
            [0.8, 0.2],
            [0.6, 0.4]
        ])
        
        results = metrics.compute(predictions, targets, uncertainties, probabilities)
        
        assert 'expected_calibration_error' in results
        assert 'maximum_calibration_error' in results
        
        # ECE and MCE should be between 0 and 1
        assert 0 <= results['expected_calibration_error'] <= 1
        assert 0 <= results['maximum_calibration_error'] <= 1

class TestUtilityFunctions:
    """Test utility functions."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_compute_dice_score(self):
        """Test dice score utility function."""
        
        # Create simple 3D volumes
        predictions = torch.randint(0, 2, (1, 16, 16, 16))
        targets = torch.randint(0, 2, (1, 16, 16, 16))
        
        dice = compute_dice_score(predictions, targets)
        
        assert isinstance(dice, float)
        assert 0 <= dice <= 1
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_compute_auc_score(self):
        """Test AUC score computation."""
        
        # Binary classification case
        targets = torch.tensor([0, 1, 0, 1, 1])
        probabilities = torch.tensor([[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.4, 0.6], [0.2, 0.8]])
        
        auc = compute_auc_score(targets, probabilities)
        
        if auc > 0:  # Only if sklearn available
            assert 0 <= auc <= 1

class TestComprehensiveEvaluation:
    """Test comprehensive evaluation function."""
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_classification_evaluation(self):
        """Test comprehensive classification evaluation."""
        
        predictions = torch.tensor([0, 1, 2, 1])
        targets = torch.tensor([0, 1, 2, 2])
        probabilities = torch.tensor([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9],
            [0.3, 0.6, 0.1]
        ])
        
        results = comprehensive_evaluation(
            predictions=predictions,
            targets=targets,
            probabilities=probabilities,
            task_type="classification",
            class_names=['a', 'b', 'c']
        )
        
        assert 'task_type' in results
        assert 'metrics' in results
        assert 'summary' in results
        
        assert results['task_type'] == 'classification'
        assert 'accuracy' in results['metrics']
    
    @pytest.mark.utils
    @pytest.mark.unit
    def test_segmentation_evaluation(self):
        """Test comprehensive segmentation evaluation."""
        
        # 3D segmentation masks
        predictions = torch.randint(0, 3, (2, 8, 8, 8))
        targets = torch.randint(0, 3, (2, 8, 8, 8))
        
        results = comprehensive_evaluation(
            predictions=predictions,
            targets=targets,
            task_type="segmentation"
        )
        
        assert results['task_type'] == 'segmentation'
        assert 'mean_dice' in results['metrics']
        assert 'mean_iou' in results['metrics']
