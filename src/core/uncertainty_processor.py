"""
Phase IV: Uncertainty-Guided Adaptive Processing for L-AMRG-SSL
Implements Monte Carlo Dropout uncertainty estimation and adaptive computational allocation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import numpy as np

class MonteCarloDropout(nn.Module):
    """Monte Carlo Dropout for uncertainty estimation."""
    
    def __init__(
        self,
        dropout_rate: float = 0.1,
        num_samples: int = 8
    ):
        super(MonteCarloDropout, self).__init__()
        self.dropout_rate = dropout_rate
        self.num_samples = num_samples
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply dropout even during inference for MC sampling."""
        return self.dropout(x)

class UncertaintyEstimator(nn.Module):
    """Estimates prediction uncertainty using Monte Carlo methods."""
    
    def __init__(
        self,
        model_components: List[nn.Module],
        num_samples: int = 8,
        dropout_rate: float = 0.1,
        memory_efficient: bool = True
    ):
        super(UncertaintyEstimator, self).__init__()
        
        self.model_components = nn.ModuleList(model_components)
        self.num_samples = num_samples
        self.dropout_rate = dropout_rate
        self.memory_efficient = memory_efficient
        
        # Add MC dropout layers to existing components
        self._add_mc_dropout_layers()
        
        self.logger = logging.getLogger(__name__)
    
    def _add_mc_dropout_layers(self):
        """Add Monte Carlo dropout layers to model components."""
        for component in self.model_components:
            # Find linear layers and add MC dropout before them
            for name, module in component.named_modules():
                if isinstance(module, nn.Linear):
                    # Add MC dropout as a wrapper
                    parent_name = '.'.join(name.split('.')[:-1])
                    child_name = name.split('.')[-1]
                    
                    if parent_name:
                        parent = dict(component.named_modules())[parent_name]
                    else:
                        parent = component
                    
                    # Create new sequential module with MC dropout
                    original_linear = getattr(parent, child_name)
                    mc_dropout = MonteCarloDropout(self.dropout_rate)
                    
                    new_module = nn.Sequential(
                        mc_dropout,
                        original_linear
                    )
                    setattr(parent, child_name, new_module)
    
    def _enable_mc_dropout(self):
        """Enable MC dropout in all components."""
        for component in self.model_components:
            for module in component.modules():
                if isinstance(module, MonteCarloDropout):
                    module.train()  # Keep dropout active during inference
    
    def _disable_mc_dropout(self):
        """Disable MC dropout for normal inference."""
        for component in self.model_components:
            component.eval()
    
    def estimate_uncertainty(
        self,
        forward_func: callable,
        inputs: torch.Tensor,
        enable_mc: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Estimate uncertainty using Monte Carlo sampling.
        
        Args:
            forward_func: Function to call for forward pass
            inputs: Input tensor
            enable_mc: Whether to enable MC dropout
            
        Returns:
            Dict with mean predictions, uncertainty estimates, and samples
        """
        
        if not enable_mc or self.num_samples == 1:
            # Single forward pass
            with torch.no_grad():
                output = forward_func(inputs)
                if isinstance(output, dict) and 'logits' in output:
                    logits = output['logits']
                else:
                    logits = output
                
                probs = F.softmax(logits, dim=-1)
                uncertainty = torch.zeros(logits.size(0), device=logits.device)
                
                return {
                    'mean_logits': logits,
                    'mean_probs': probs,
                    'uncertainty': uncertainty,
                    'epistemic_uncertainty': uncertainty,
                    'aleatoric_uncertainty': uncertainty,
                    'samples': logits.unsqueeze(0)
                }
        
        # Enable MC dropout
        self._enable_mc_dropout()
        
        samples = []
        
        try:
            if self.memory_efficient:
                # Process samples one by one to save memory
                for i in range(self.num_samples):
                    with torch.no_grad():
                        output = forward_func(inputs)
                        if isinstance(output, dict) and 'logits' in output:
                            sample_logits = output['logits']
                        else:
                            sample_logits = output
                        
                        samples.append(sample_logits.unsqueeze(0))
                        
                        # Clear cache periodically
                        if torch.cuda.is_available() and i % 4 == 0:
                            torch.cuda.empty_cache()
                
                # Stack samples
                all_samples = torch.cat(samples, dim=0)  # [num_samples, batch_size, num_classes]
            else:
                # Process all samples in batch (more memory but potentially faster)
                batch_inputs = inputs.repeat(self.num_samples, *([1] * (inputs.dim() - 1)))
                
                with torch.no_grad():
                    batch_output = forward_func(batch_inputs)
                    if isinstance(batch_output, dict) and 'logits' in batch_output:
                        batch_logits = batch_output['logits']
                    else:
                        batch_logits = batch_output
                
                all_samples = batch_logits.reshape(self.num_samples, inputs.size(0), -1)
        
        finally:
            # Restore normal dropout behavior
            self._disable_mc_dropout()
        
        # Compute statistics over samples
        mean_logits = all_samples.mean(dim=0)
        var_logits = all_samples.var(dim=0)
        
        # Convert to probabilities
        sample_probs = F.softmax(all_samples, dim=-1)
        mean_probs = sample_probs.mean(dim=0)
        
        # Epistemic uncertainty (model uncertainty)
        epistemic_uncertainty = sample_probs.var(dim=0).sum(dim=-1)
        
        # Aleatoric uncertainty (data uncertainty) - approximated
        mean_entropy = -(mean_probs * torch.log(mean_probs + 1e-8)).sum(dim=-1)
        expected_entropy = -(sample_probs * torch.log(sample_probs + 1e-8)).sum(dim=-1).mean(dim=0)
        aleatoric_uncertainty = expected_entropy
        
        # Total uncertainty
        total_uncertainty = epistemic_uncertainty + aleatoric_uncertainty
        
        return {
            'mean_logits': mean_logits,
            'mean_probs': mean_probs,
            'uncertainty': total_uncertainty,
            'epistemic_uncertainty': epistemic_uncertainty,
            'aleatoric_uncertainty': aleatoric_uncertainty,
            'logits_variance': var_logits.sum(dim=-1),
            'samples': all_samples
        }

class AdaptiveComputationManager(nn.Module):
    """Manages adaptive computational allocation based on uncertainty."""
    
    def __init__(
        self,
        confidence_thresholds: Dict[str, float],
        memory_threshold_gb: float = 1.8,
        thermal_threshold: float = 80.0  # Celsius
    ):
        super(AdaptiveComputationManager, self).__init__()
        
        self.confidence_thresholds = confidence_thresholds
        self.memory_threshold_gb = memory_threshold_gb
        self.thermal_threshold = thermal_threshold
        
        # Resource monitoring
        self.memory_usage_history = []
        self.processing_time_history = []
        
        self.logger = logging.getLogger(__name__)
    
    def _check_system_resources(self) -> Dict[str, float]:
        """Check current system resource usage."""
        resources = {}
        
        # GPU memory usage
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / (1024**3)  # GB
            memory_reserved = torch.cuda.memory_reserved() / (1024**3)   # GB
            resources.update({
                'gpu_memory_allocated': memory_allocated,
                'gpu_memory_reserved': memory_reserved,
                'gpu_memory_free': torch.cuda.get_device_properties(0).total_memory / (1024**3) - memory_reserved
            })
            
            # GPU temperature (if available through nvidia-ml-py)
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                resources['gpu_temperature'] = temp
            except:
                resources['gpu_temperature'] = 0.0  # Unknown
        else:
            resources.update({
                'gpu_memory_allocated': 0.0,
                'gpu_memory_reserved': 0.0,
                'gpu_memory_free': 0.0,
                'gpu_temperature': 0.0
            })
        
        # CPU memory
        try:
            import psutil
            cpu_memory = psutil.virtual_memory()
            resources.update({
                'cpu_memory_used_gb': cpu_memory.used / (1024**3),
                'cpu_memory_available_gb': cpu_memory.available / (1024**3),
                'cpu_percent': psutil.cpu_percent(interval=0.1)
            })
        except:
            resources.update({
                'cpu_memory_used_gb': 0.0,
                'cpu_memory_available_gb': 4.0,  # Default assumption
                'cpu_percent': 0.0
            })
        
        return resources
    
    def _adjust_batch_size(
        self,
        current_batch_size: int,
        resource_status: Dict[str, float]
    ) -> int:
        """Dynamically adjust batch size based on resource availability."""
        
        gpu_memory_used = resource_status.get('gpu_memory_allocated', 0.0)
        gpu_temp = resource_status.get('gpu_temperature', 0.0)
        
        # Reduce batch size if memory usage is high
        if gpu_memory_used > self.memory_threshold_gb:
            new_batch_size = max(1, current_batch_size // 2)
            self.logger.warning(f"Reducing batch size from {current_batch_size} to {new_batch_size} due to memory usage")
            return new_batch_size
        
        # Reduce batch size if temperature is high
        if gpu_temp > self.thermal_threshold:
            new_batch_size = max(1, current_batch_size // 2)
            self.logger.warning(f"Reducing batch size from {current_batch_size} to {new_batch_size} due to thermal throttling")
            return new_batch_size
        
        # Increase batch size if resources are available
        if gpu_memory_used < self.memory_threshold_gb * 0.5 and gpu_temp < self.thermal_threshold * 0.8:
            new_batch_size = min(current_batch_size * 2, 32)  # Cap at reasonable maximum
            if new_batch_size > current_batch_size:
                self.logger.info(f"Increasing batch size from {current_batch_size} to {new_batch_size}")
            return new_batch_size
        
        return current_batch_size
    
    def _select_processing_strategy(
        self,
        uncertainty_scores: torch.Tensor,
        resource_status: Dict[str, float]
    ) -> Dict[str, Any]:
        """Select processing strategy based on uncertainty and resources."""
        
        batch_size = uncertainty_scores.size(0)
        
        # Classify samples by uncertainty level
        high_uncertainty = uncertainty_scores > 0.7
        medium_uncertainty = (uncertainty_scores > 0.4) & (uncertainty_scores <= 0.7)
        low_uncertainty = uncertainty_scores <= 0.4
        
        strategy = {
            'high_uncertainty_indices': torch.where(high_uncertainty)[0],
            'medium_uncertainty_indices': torch.where(medium_uncertainty)[0],
            'low_uncertainty_indices': torch.where(low_uncertainty)[0],
            'processing_priority': []
        }
        
        # Determine processing order based on resources
        gpu_memory_available = resource_status.get('gpu_memory_free', 2.0)
        
        if gpu_memory_available > 1.0:
            # Sufficient resources: process all with full complexity
            strategy['processing_priority'] = ['high', 'medium', 'low']
            strategy['complexity_level'] = 'full'
        elif gpu_memory_available > 0.5:
            # Limited resources: prioritize high uncertainty
            strategy['processing_priority'] = ['high', 'medium']
            strategy['complexity_level'] = 'medium'
        else:
            # Very limited resources: minimal processing
            strategy['processing_priority'] = ['high']
            strategy['complexity_level'] = 'minimal'
        
        return strategy
    
    def forward(
        self,
        uncertainty_scores: torch.Tensor,
        current_batch_size: int = 8
    ) -> Dict[str, Any]:
        """
        Adaptive computation management.
        
        Args:
            uncertainty_scores: Uncertainty scores for current batch [B]
            current_batch_size: Current batch size
            
        Returns:
            Dict with processing strategy and resource adjustments
        """
        
        # Check system resources
        resource_status = self._check_system_resources()
        
        # Adjust batch size
        optimal_batch_size = self._adjust_batch_size(current_batch_size, resource_status)
        
        # Select processing strategy
        processing_strategy = self._select_processing_strategy(uncertainty_scores, resource_status)
        
        # Update history
        self.memory_usage_history.append(resource_status.get('gpu_memory_allocated', 0.0))
        if len(self.memory_usage_history) > 100:
            self.memory_usage_history.pop(0)
        
        return {
            'optimal_batch_size': optimal_batch_size,
            'processing_strategy': processing_strategy,
            'resource_status': resource_status,
            'should_use_checkpointing': resource_status.get('gpu_memory_allocated', 0.0) > self.memory_threshold_gb * 0.9
        }

class QualityAssuranceFramework(nn.Module):
    """Quality assurance and failure detection framework."""
    
    def __init__(
        self,
        reliability_threshold: float = 0.85,
        failure_detection: bool = True
    ):
        super(QualityAssuranceFramework, self).__init__()
        
        self.reliability_threshold = reliability_threshold
        self.failure_detection = failure_detection
        
        # Prediction reliability estimator
        self.reliability_estimator = nn.Sequential(
            nn.Linear(4, 16),  # 4 features: confidence, uncertainty, variance, entropy
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        
    def _compute_reliability_features(
        self,
        predictions: torch.Tensor,
        uncertainty: torch.Tensor,
        confidence: torch.Tensor
    ) -> torch.Tensor:
        """Compute features for reliability assessment."""
        
        # Prediction entropy
        entropy = -(predictions * torch.log(predictions + 1e-8)).sum(dim=-1)
        
        # Prediction variance (approximated)
        mean_pred = predictions.mean(dim=-1, keepdim=True)
        variance = ((predictions - mean_pred) ** 2).sum(dim=-1)
        
        # Combine features
        features = torch.stack([
            confidence,
            uncertainty,
            variance,
            entropy
        ], dim=-1)
        
        return features
    
    def assess_prediction_quality(
        self,
        predictions: torch.Tensor,
        uncertainty: torch.Tensor,
        confidence: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Assess quality and reliability of predictions."""
        
        # Compute reliability features
        reliability_features = self._compute_reliability_features(predictions, uncertainty, confidence)
        
        # Estimate reliability
        reliability_scores = self.reliability_estimator(reliability_features).squeeze(-1)
        
        # Detect potential failures
        reliable_mask = reliability_scores > self.reliability_threshold
        failure_mask = ~reliable_mask
        
        # Quality metrics
        quality_metrics = {
            'reliability_scores': reliability_scores,
            'reliable_predictions': reliable_mask,
            'potential_failures': failure_mask,
            'average_reliability': reliability_scores.mean(),
            'failure_rate': failure_mask.float().mean()
        }
        
        return quality_metrics
    
    def forward(
        self,
        predictions: torch.Tensor,
        uncertainty: torch.Tensor,
        confidence: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Quality assurance forward pass."""
        return self.assess_prediction_quality(predictions, uncertainty, confidence)

class UncertaintyProcessor(nn.Module):
    """
    Uncertainty-Guided Adaptive Processing implementing Phase IV of L-AMRG-SSL.
    
    Key Features:
    - Monte Carlo Dropout uncertainty estimation
    - Adaptive computational allocation
    - Resource monitoring and management
    - Quality assurance framework
    """
    
    def __init__(
        self,
        config: Optional[Dict] = None,
        model_components: Optional[List[nn.Module]] = None
    ):
        super(UncertaintyProcessor, self).__init__()
        
        # Default configuration
        default_config = {
            'mc_dropout': {
                'num_samples': 8,
                'dropout_rate': 0.1,
                'sampling_strategy': 'memory_efficient'
            },
            'adaptive_allocation': {
                'confidence_based_scaling': True,
                'dynamic_batch_adjustment': True,
                'thermal_management': True
            },
            'quality_assurance': {
                'reliability_threshold': 0.85,
                'failure_detection': True,
                'graceful_degradation': True
            },
            'system_optimization': {
                'memory_monitoring': True,
                'dynamic_batch_size': True,
                'thermal_awareness': True,
                'max_memory_gb': 2.0
            }
        }
        
        self.config = config if config is not None else default_config
        model_components = model_components or []
        
        # Initialize components
        self.uncertainty_estimator = UncertaintyEstimator(
            model_components=model_components,
            num_samples=self.config['mc_dropout']['num_samples'],
            dropout_rate=self.config['mc_dropout']['dropout_rate'],
            memory_efficient=self.config['mc_dropout']['sampling_strategy'] == 'memory_efficient'
        )
        
        self.computation_manager = AdaptiveComputationManager(
            confidence_thresholds={'high': 0.8, 'medium': 0.6, 'low': 0.4},
            memory_threshold_gb=self.config['system_optimization']['max_memory_gb'] * 0.9
        )
        
        self.quality_assurance = QualityAssuranceFramework(
            reliability_threshold=self.config['quality_assurance']['reliability_threshold'],
            failure_detection=self.config['quality_assurance']['failure_detection']
        )
        
        self.logger = logging.getLogger(__name__)
        
    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Uncertainty-guided processing forward pass.
        
        Args:
            logits: Model predictions [B, num_classes]
            features: Feature representations [B, feature_dim]
            training: Whether in training mode
            
        Returns:
            Dict with uncertainty estimates, quality metrics, and processing info
        """
        
        # Convert logits to probabilities
        predictions = F.softmax(logits, dim=-1)
        confidence, _ = torch.max(predictions, dim=-1)
        
        if training:
            # During training, use simplified uncertainty estimation
            entropy = -(predictions * torch.log(predictions + 1e-8)).sum(dim=-1)
            uncertainty = entropy / np.log(predictions.size(-1))  # Normalized entropy
            
            quality_metrics = self.quality_assurance(predictions, uncertainty, confidence)
            
            return {
                'confidence': confidence,
                'uncertainty': uncertainty,
                'quality_metrics': quality_metrics,
                'uncertainty_loss': torch.tensor(0.0, device=logits.device)
            }
        
        # During inference, use full MC uncertainty estimation
        def model_forward(x):
            # This would typically call the full model
            # For now, just return the logits
            return logits
        
        # Estimate uncertainty using MC dropout
        uncertainty_results = self.uncertainty_estimator.estimate_uncertainty(
            forward_func=model_forward,
            inputs=features,
            enable_mc=True
        )
        
        # Adaptive computation management
        adaptation_results = self.computation_manager(
            uncertainty_scores=uncertainty_results['uncertainty'],
            current_batch_size=logits.size(0)
        )
        
        # Quality assurance
        quality_metrics = self.quality_assurance(
            predictions=uncertainty_results['mean_probs'],
            uncertainty=uncertainty_results['uncertainty'],
            confidence=torch.max(uncertainty_results['mean_probs'], dim=-1)[0]
        )
        
        # Combine results
        output = {
            'confidence': torch.max(uncertainty_results['mean_probs'], dim=-1)[0],
            'uncertainty': uncertainty_results['uncertainty'],
            'epistemic_uncertainty': uncertainty_results['epistemic_uncertainty'],
            'aleatoric_uncertainty': uncertainty_results['aleatoric_uncertainty'],
            'quality_metrics': quality_metrics,
            'adaptation_results': adaptation_results,
            'mean_predictions': uncertainty_results['mean_probs'],
            'uncertainty_loss': torch.tensor(0.0, device=logits.device)
        }
        
        return output
    
    def enable_efficient_sampling(self):
        """Enable memory-efficient uncertainty sampling."""
        self.uncertainty_estimator.memory_efficient = True
    
    def disable_efficient_sampling(self):
        """Disable memory-efficient sampling for potentially faster inference."""
        self.uncertainty_estimator.memory_efficient = False
    
    def get_processing_statistics(self) -> Dict[str, Any]:
        """Get processing and resource usage statistics."""
        
        memory_history = self.computation_manager.memory_usage_history
        
        stats = {
            'average_memory_usage_gb': np.mean(memory_history) if memory_history else 0.0,
            'peak_memory_usage_gb': np.max(memory_history) if memory_history else 0.0,
            'memory_efficiency': len([m for m in memory_history if m < 2.0]) / max(len(memory_history), 1),
            'mc_samples': self.uncertainty_estimator.num_samples,
            'dropout_rate': self.uncertainty_estimator.dropout_rate
        }
        
        return stats
