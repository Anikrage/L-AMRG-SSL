"""
Evaluation Metrics for L-AMRG-SSL
Comprehensive evaluation metrics for medical imaging tasks.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
import logging
import warnings
from abc import ABC, abstractmethod

# Optional dependencies
try:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, 
        roc_auc_score, confusion_matrix, classification_report,
        average_precision_score, roc_curve, precision_recall_curve
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    warnings.warn("scikit-learn not available. Some evaluation features will be limited.")

try:
    from scipy import stats
    from scipy.spatial.distance import directed_hausdorff
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

class MedicalMetrics(ABC):
    """Abstract base class for medical imaging metrics."""
    
    def __init__(self, num_classes: int = 4):
        self.num_classes = num_classes
        self.logger = logging.getLogger(__name__)
    
    @abstractmethod
    def compute(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """Compute metrics given predictions and targets."""
        pass

class ClassificationMetrics(MedicalMetrics):
    """Comprehensive classification metrics for brain tumor classification."""
    
    def __init__(
        self, 
        num_classes: int = 4,
        class_names: Optional[List[str]] = None,
        average: str = 'weighted'
    ):
        super().__init__(num_classes)
        
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.average = average  # 'micro', 'macro', 'weighted', 'binary'
    
    def compute(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor,
        probabilities: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Compute comprehensive classification metrics.
        
        Args:
            predictions: Predicted class indices [N]
            targets: Ground truth class indices [N]
            probabilities: Class probabilities [N, num_classes]
            
        Returns:
            Dictionary of computed metrics
        """
        
        # Convert to numpy
        if torch.is_tensor(predictions):
            predictions = predictions.cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.cpu().numpy()
        if probabilities is not None and torch.is_tensor(probabilities):
            probabilities = probabilities.cpu().numpy()
        
        metrics = {}
        
        if SKLEARN_AVAILABLE:
            # Basic classification metrics
            metrics['accuracy'] = accuracy_score(targets, predictions)
            metrics['precision'] = precision_score(targets, predictions, average=self.average, zero_division=0)
            metrics['recall'] = recall_score(targets, predictions, average=self.average, zero_division=0)
            metrics['f1_score'] = f1_score(targets, predictions, average=self.average, zero_division=0)
            
            # Per-class metrics
            precision_per_class = precision_score(targets, predictions, average=None, zero_division=0)
            recall_per_class = recall_score(targets, predictions, average=None, zero_division=0)
            f1_per_class = f1_score(targets, predictions, average=None, zero_division=0)
            
            for i, class_name in enumerate(self.class_names[:len(precision_per_class)]):
                metrics[f'{class_name}_precision'] = precision_per_class[i]
                metrics[f'{class_name}_recall'] = recall_per_class[i]
                metrics[f'{class_name}_f1'] = f1_per_class[i]
            
            # ROC-AUC and PR-AUC (if probabilities provided)
            if probabilities is not None:
                try:
                    if self.num_classes == 2:
                        # Binary classification
                        metrics['auc_roc'] = roc_auc_score(targets, probabilities[:, 1])
                        metrics['auc_pr'] = average_precision_score(targets, probabilities[:, 1])
                    else:
                        # Multi-class classification
                        metrics['auc_roc_ovr'] = roc_auc_score(targets, probabilities, multi_class='ovr', average=self.average)
                        metrics['auc_roc_ovo'] = roc_auc_score(targets, probabilities, multi_class='ovo', average=self.average)
                        
                        # Per-class AUC
                        for i, class_name in enumerate(self.class_names):
                            binary_targets = (targets == i).astype(int)
                            if len(np.unique(binary_targets)) > 1:  # Check if both classes present
                                metrics[f'{class_name}_auc'] = roc_auc_score(binary_targets, probabilities[:, i])
                except Exception as e:
                    self.logger.warning(f"Failed to compute AUC metrics: {e}")
        
        else:
            # Fallback implementations
            metrics['accuracy'] = self._compute_accuracy(predictions, targets)
            metrics['precision'], metrics['recall'], metrics['f1_score'] = self._compute_precision_recall_f1(
                predictions, targets
            )
        
        return metrics
    
    def _compute_accuracy(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """Compute accuracy without sklearn."""
        return np.mean(predictions == targets)
    
    def _compute_precision_recall_f1(
        self, 
        predictions: np.ndarray, 
        targets: np.ndarray
    ) -> Tuple[float, float, float]:
        """Compute precision, recall, and F1 without sklearn."""
        
        # Compute confusion matrix
        cm = self._compute_confusion_matrix(predictions, targets)
        
        # Per-class metrics
        precisions = []
        recalls = []
        f1_scores = []
        
        for i in range(self.num_classes):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        
        # Weighted average
        class_weights = [np.sum(targets == i) for i in range(self.num_classes)]
        total_samples = sum(class_weights)
        
        if total_samples > 0:
            avg_precision = sum(p * w for p, w in zip(precisions, class_weights)) / total_samples
            avg_recall = sum(r * w for r, w in zip(recalls, class_weights)) / total_samples
            avg_f1 = sum(f * w for f, w in zip(f1_scores, class_weights)) / total_samples
        else:
            avg_precision = avg_recall = avg_f1 = 0
        
        return avg_precision, avg_recall, avg_f1
    
    def _compute_confusion_matrix(self, predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Compute confusion matrix without sklearn."""
        cm = np.zeros((self.num_classes, self.num_classes), dtype=int)
        
        for i in range(len(predictions)):
            if 0 <= predictions[i] < self.num_classes and 0 <= targets[i] < self.num_classes:
                cm[targets[i], predictions[i]] += 1
        
        return cm
    
    def compute_top_k_accuracy(
        self, 
        probabilities: torch.Tensor, 
        targets: torch.Tensor, 
        k: int = 2
    ) -> float:
        """Compute top-k accuracy."""
        
        if torch.is_tensor(probabilities):
            top_k_pred = torch.topk(probabilities, k, dim=1)[1]  # Get top-k indices
            targets_expanded = targets.unsqueeze(1).expand_as(top_k_pred)
            correct = (top_k_pred == targets_expanded).any(dim=1)
            return correct.float().mean().item()
        else:
            probabilities = torch.from_numpy(probabilities)
            targets = torch.from_numpy(targets)
            return self.compute_top_k_accuracy(probabilities, targets, k)
    
    def compute_balanced_accuracy(self, predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """Compute balanced accuracy (average of per-class recalls)."""
        
        if torch.is_tensor(predictions):
            predictions = predictions.cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.cpu().numpy()
        
        per_class_accuracy = []
        
        for i in range(self.num_classes):
            class_mask = (targets == i)
            if class_mask.sum() > 0:
                class_accuracy = (predictions[class_mask] == i).mean()
                per_class_accuracy.append(class_accuracy)
        
        return np.mean(per_class_accuracy) if per_class_accuracy else 0.0

class SegmentationMetrics(MedicalMetrics):
    """Segmentation metrics for medical imaging (3D volumes)."""
    
    def __init__(self, num_classes: int = 4, ignore_background: bool = True):
        super().__init__(num_classes)
        self.ignore_background = ignore_background
    
    def compute(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute segmentation metrics.
        
        Args:
            predictions: Predicted segmentation [B, C, D, H, W] or [B, D, H, W]
            targets: Ground truth segmentation [B, D, H, W]
            
        Returns:
            Dictionary of computed metrics
        """
        
        # Convert to numpy
        if torch.is_tensor(predictions):
            predictions = predictions.cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.cpu().numpy()
        
        # Handle different input formats
        if predictions.ndim == 5:  # [B, C, D, H, W] -> [B, D, H, W]
            predictions = np.argmax(predictions, axis=1)
        
        metrics = {}
        
        # Compute metrics per class
        dice_scores = []
        iou_scores = []
        
        start_class = 1 if self.ignore_background else 0
        
        for class_idx in range(start_class, self.num_classes):
            dice = self.compute_dice_score(predictions, targets, class_idx)
            iou = self.compute_iou_score(predictions, targets, class_idx)
            
            dice_scores.append(dice)
            iou_scores.append(iou)
            
            metrics[f'dice_class_{class_idx}'] = dice
            metrics[f'iou_class_{class_idx}'] = iou
        
        # Average metrics
        metrics['mean_dice'] = np.mean(dice_scores)
        metrics['mean_iou'] = np.mean(iou_scores)
        
        # Hausdorff distance (if scipy available)
        if SCIPY_AVAILABLE:
            hausdorff_distances = []
            for class_idx in range(start_class, self.num_classes):
                hd = self.compute_hausdorff_distance(predictions, targets, class_idx)
                hausdorff_distances.append(hd)
                metrics[f'hausdorff_class_{class_idx}'] = hd
            
            metrics['mean_hausdorff'] = np.mean(hausdorff_distances)
        
        return metrics
    
    def compute_dice_score(
        self, 
        predictions: np.ndarray, 
        targets: np.ndarray, 
        class_idx: int
    ) -> float:
        """Compute Dice score for a specific class."""
        
        pred_mask = (predictions == class_idx).astype(np.float32)
        target_mask = (targets == class_idx).astype(np.float32)
        
        intersection = np.sum(pred_mask * target_mask)
        union = np.sum(pred_mask) + np.sum(target_mask)
        
        if union == 0:
            return 1.0 if np.sum(target_mask) == 0 else 0.0
        
        dice = 2.0 * intersection / union
        return dice
    
    def compute_iou_score(
        self, 
        predictions: np.ndarray, 
        targets: np.ndarray, 
        class_idx: int
    ) -> float:
        """Compute IoU (Jaccard) score for a specific class."""
        
        pred_mask = (predictions == class_idx).astype(np.float32)
        target_mask = (targets == class_idx).astype(np.float32)
        
        intersection = np.sum(pred_mask * target_mask)
        union = np.sum(pred_mask) + np.sum(target_mask) - intersection
        
        if union == 0:
            return 1.0 if np.sum(target_mask) == 0 else 0.0
        
        iou = intersection / union
        return iou
    
    def compute_hausdorff_distance(
        self, 
        predictions: np.ndarray, 
        targets: np.ndarray, 
        class_idx: int
    ) -> float:
        """Compute Hausdorff distance for a specific class."""
        
        if not SCIPY_AVAILABLE:
            self.logger.warning("Scipy not available. Cannot compute Hausdorff distance.")
            return 0.0
        
        pred_mask = (predictions == class_idx).astype(bool)
        target_mask = (targets == class_idx).astype(bool)
        
        # Get boundary points
        pred_coords = np.argwhere(pred_mask)
        target_coords = np.argwhere(target_mask)
        
        if len(pred_coords) == 0 or len(target_coords) == 0:
            return float('inf') if len(pred_coords) != len(target_coords) else 0.0
        
        # Compute directed Hausdorff distances
        hd1 = directed_hausdorff(pred_coords, target_coords)[0]
        hd2 = directed_hausdorff(target_coords, pred_coords)[0]
        
        return max(hd1, hd2)

class UncertaintyMetrics(MedicalMetrics):
    """Metrics for evaluating uncertainty estimation."""
    
    def __init__(self, num_classes: int = 4):
        super().__init__(num_classes)
    
    def compute(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        uncertainties: torch.Tensor,
        probabilities: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Compute uncertainty-related metrics.
        
        Args:
            predictions: Predicted class indices [N]
            targets: Ground truth class indices [N]
            uncertainties: Uncertainty estimates [N]
            probabilities: Class probabilities [N, num_classes]
            
        Returns:
            Dictionary of uncertainty metrics
        """
        
        # Convert to numpy
        if torch.is_tensor(predictions):
            predictions = predictions.cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.cpu().numpy()
        if torch.is_tensor(uncertainties):
            uncertainties = uncertainties.cpu().numpy()
        if probabilities is not None and torch.is_tensor(probabilities):
            probabilities = probabilities.cpu().numpy()
        
        metrics = {}
        
        # Reliability (calibration) metrics
        if probabilities is not None:
            metrics['expected_calibration_error'] = self.compute_expected_calibration_error(
                probabilities, targets
            )
            metrics['maximum_calibration_error'] = self.compute_maximum_calibration_error(
                probabilities, targets
            )
        
        # Uncertainty quality metrics
        correct_predictions = (predictions == targets)
        
        # AUROC for uncertainty vs correctness
        if SKLEARN_AVAILABLE:
            try:
                # Use negative uncertainty (higher uncertainty should predict incorrectness)
                metrics['uncertainty_auroc'] = roc_auc_score(
                    1 - correct_predictions.astype(int), uncertainties
                )
            except Exception as e:
                self.logger.warning(f"Failed to compute uncertainty AUROC: {e}")
                metrics['uncertainty_auroc'] = 0.0
        
        # Correlation between uncertainty and prediction correctness
        if SCIPY_AVAILABLE:
            correlation, p_value = stats.pearsonr(uncertainties, correct_predictions.astype(float))
            metrics['uncertainty_correlation'] = -correlation  # Negative because we want high uncertainty for wrong predictions
            metrics['uncertainty_correlation_pvalue'] = p_value
        
        # Coverage and risk metrics
        metrics.update(self.compute_coverage_metrics(correct_predictions, uncertainties))
        
        return metrics
    
    def compute_expected_calibration_error(
        self, 
        probabilities: np.ndarray, 
        targets: np.ndarray, 
        num_bins: int = 10
    ) -> float:
        """Compute Expected Calibration Error (ECE)."""
        
        # Get predicted probabilities and predictions
        pred_probs = np.max(probabilities, axis=1)
        predictions = np.argmax(probabilities, axis=1)
        correct = (predictions == targets)
        
        # Create bins
        bin_boundaries = np.linspace(0, 1, num_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        total_samples = len(pred_probs)
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find samples in this bin
            in_bin = (pred_probs > bin_lower) & (pred_probs <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                # Accuracy and average confidence in this bin
                accuracy_in_bin = correct[in_bin].mean()
                avg_confidence_in_bin = pred_probs[in_bin].mean()
                
                # Add to ECE
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def compute_maximum_calibration_error(
        self, 
        probabilities: np.ndarray, 
        targets: np.ndarray, 
        num_bins: int = 10
    ) -> float:
        """Compute Maximum Calibration Error (MCE)."""
        
        pred_probs = np.max(probabilities, axis=1)
        predictions = np.argmax(probabilities, axis=1)
        correct = (predictions == targets)
        
        bin_boundaries = np.linspace(0, 1, num_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        max_calibration_error = 0.0
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (pred_probs > bin_lower) & (pred_probs <= bin_upper)
            
            if in_bin.sum() > 0:
                accuracy_in_bin = correct[in_bin].mean()
                avg_confidence_in_bin = pred_probs[in_bin].mean()
                calibration_error = np.abs(avg_confidence_in_bin - accuracy_in_bin)
                max_calibration_error = max(max_calibration_error, calibration_error)
        
        return max_calibration_error
    
    def compute_coverage_metrics(
        self, 
        correct_predictions: np.ndarray, 
        uncertainties: np.ndarray
    ) -> Dict[str, float]:
        """Compute coverage-based uncertainty metrics."""
        
        metrics = {}
        
        # Sort by uncertainty (ascending)
        sorted_indices = np.argsort(uncertainties)
        sorted_correct = correct_predictions[sorted_indices]
        
        # Compute risk-coverage curve points
        coverage_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        
        for coverage in coverage_levels:
            # Take the most confident predictions (lowest uncertainty)
            num_samples = int(coverage * len(sorted_correct))
            if num_samples > 0:
                risk = 1 - sorted_correct[:num_samples].mean()
                metrics[f'risk_at_{int(coverage*100)}pct_coverage'] = risk
        
        return metrics

# Utility functions
def compute_dice_score(
    predictions: torch.Tensor, 
    targets: torch.Tensor, 
    class_idx: Optional[int] = None
) -> float:
    """Compute Dice score (convenience function)."""
    
    metric = SegmentationMetrics()
    
    if class_idx is not None:
        predictions_np = predictions.cpu().numpy() if torch.is_tensor(predictions) else predictions
        targets_np = targets.cpu().numpy() if torch.is_tensor(targets) else targets
        return metric.compute_dice_score(predictions_np, targets_np, class_idx)
    else:
        results = metric.compute(predictions, targets)
        return results.get('mean_dice', 0.0)

def compute_hausdorff_distance(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    class_idx: int = 1
) -> float:
    """Compute Hausdorff distance (convenience function)."""
    
    metric = SegmentationMetrics()
    predictions_np = predictions.cpu().numpy() if torch.is_tensor(predictions) else predictions
    targets_np = targets.cpu().numpy() if torch.is_tensor(targets) else targets
    
    return metric.compute_hausdorff_distance(predictions_np, targets_np, class_idx)

def compute_auc_score(
    targets: torch.Tensor,
    probabilities: torch.Tensor,
    multi_class: str = 'ovr'
) -> float:
    """Compute AUC score (convenience function)."""
    
    if not SKLEARN_AVAILABLE:
        logging.warning("scikit-learn not available. Cannot compute AUC score.")
        return 0.0
    
    if torch.is_tensor(targets):
        targets = targets.cpu().numpy()
    if torch.is_tensor(probabilities):
        probabilities = probabilities.cpu().numpy()
    
    try:
        if probabilities.shape[1] == 2:  # Binary classification
            return roc_auc_score(targets, probabilities[:, 1])
        else:  # Multi-class
            return roc_auc_score(targets, probabilities, multi_class=multi_class, average='weighted')
    except Exception as e:
        logging.warning(f"Failed to compute AUC score: {e}")
        return 0.0

def evaluate_uncertainty(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    uncertainties: torch.Tensor,
    probabilities: Optional[torch.Tensor] = None
) -> Dict[str, float]:
    """Evaluate uncertainty estimation (convenience function)."""
    
    metric = UncertaintyMetrics()
    return metric.compute(predictions, targets, uncertainties, probabilities)

def bootstrap_confidence_interval(
    metric_func: Callable,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    confidence_level: float = 0.95,
    num_bootstrap: int = 1000,
    **kwargs
) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for a metric.
    
    Args:
        metric_func: Function that computes the metric
        predictions: Predictions
        targets: Ground truth targets
        confidence_level: Confidence level (e.g., 0.95 for 95%)
        num_bootstrap: Number of bootstrap samples
        **kwargs: Additional arguments for metric_func
        
    Returns:
        Tuple of (metric_value, lower_ci, upper_ci)
    """
    
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(targets):
        targets = targets.cpu().numpy()
    
    n_samples = len(predictions)
    bootstrap_scores = []
    
    for _ in range(num_bootstrap):
        # Bootstrap sample
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        boot_predictions = predictions[indices]
        boot_targets = targets[indices]
        
        # Compute metric
        score = metric_func(boot_predictions, boot_targets, **kwargs)
        bootstrap_scores.append(score)
    
    # Compute confidence interval
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    
    lower_ci = np.percentile(bootstrap_scores, lower_percentile)
    upper_ci = np.percentile(bootstrap_scores, upper_percentile)
    
    # Original metric value
    original_score = metric_func(predictions, targets, **kwargs)
    
    return original_score, lower_ci, upper_ci

# Comprehensive evaluation function
def comprehensive_evaluation(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    probabilities: Optional[torch.Tensor] = None,
    uncertainties: Optional[torch.Tensor] = None,
    task_type: str = "classification",
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Perform comprehensive evaluation with multiple metrics.
    
    Args:
        predictions: Model predictions
        targets: Ground truth targets
        probabilities: Class probabilities (for classification)
        uncertainties: Uncertainty estimates
        task_type: Type of task ("classification" or "segmentation")
        class_names: Names of classes
        
    Returns:
        Comprehensive evaluation results
    """
    
    results = {
        'task_type': task_type,
        'metrics': {},
        'per_class_metrics': {}
    }
    
    if task_type == "classification":
        # Classification metrics
        classifier_metrics = ClassificationMetrics(
            num_classes=len(torch.unique(targets)),
            class_names=class_names
        )
        results['metrics'] = classifier_metrics.compute(predictions, targets, probabilities)
        
    elif task_type == "segmentation":
        # Segmentation metrics
        segmentation_metrics = SegmentationMetrics(
            num_classes=len(torch.unique(targets))
        )
        results['metrics'] = segmentation_metrics.compute(predictions, targets)
    
    # Uncertainty metrics (if available)
    if uncertainties is not None:
        uncertainty_metrics = UncertaintyMetrics()
        uncertainty_results = uncertainty_metrics.compute(
            predictions, targets, uncertainties, probabilities
        )
        results['metrics'].update(uncertainty_results)
    
    # Additional analysis
    results['summary'] = {
        'total_samples': len(predictions),
        'num_classes': len(torch.unique(targets)),
        'class_distribution': torch.bincount(targets).tolist()
    }
    
    return results
