"""
L-AMRG-SSL: Lightweight Adaptive Multi-Resolution Graph-Enhanced Self-Supervised Learning
Main framework implementation integrating all four phases for brain tumor localization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
import logging

from .adaptive_multi_resolution import AdaptiveMultiResolution
from .graph_neural_network import ResourceAwareGNN
from .self_supervised_learning import HierarchicalSSL
from .uncertainty_processor import UncertaintyProcessor

class LAMRGSSL(nn.Module):
    
    def __init__(
        self,
        input_channels: int = 4,  # T1, T1CE, T2, FLAIR for BraTS
        num_classes: int = 4,    # glioma, meningioma, pituitary, healthy
        config: Optional[Dict] = None
    ):
        super(LAMRGSSL, self).__init__()
        
        # Default configuration combining all phases - FULLY FIXED
        default_config = {
            # Phase I: Adaptive Multi-Resolution
            'amr_config': {
                'resolution_levels': {"coarse": 32, "medium": 64, "fine": 128},
                'confidence_thresholds': {"tau1": 0.4, "tau2": 0.7},
                'encoder_config': {
                    'base_channels': 32,
                    'expansion_factor': 6,
                    'dropout_rate': 0.2
                },
                'early_termination': True
            },
            
            # Phase II: Graph Neural Network - FIXED: Added missing parameters
            'gnn_config': {
                'k_neighbors': 8,
                'adaptive_k': True,
                'k_range': (4, 8),
                'adjacency_density': 0.3,
                'edge_pruning_ratio': 0.7,
                'importance_threshold': 0.1,
                'num_graph_layers': 2,
                'hidden_dim': 64,
                'message_passing_steps': 2,
                'cpu_gpu_optimization': True,
                'memory_efficient_transfer': True
            },
            
            # Phase III: Self-Supervised Learning
            'ssl_config': {
                'global_contrastive': {
                    'temperature': 0.07,
                    'projection_dim': 128,
                    'num_negatives': 64
                },
                'local_contrastive': {
                    'patch_size': 16,
                    'overlap': 0.5,
                    'temperature': 0.1,
                    'projection_dim': 64
                },
                'synthetic_data_config': {
                    'quality_threshold': 0.8,
                    'synthetic_ratio': 0.3
                }
            },
            
            # Phase IV: Uncertainty Processing - FIXED: Added ALL missing sections
            'uncertainty_config': {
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
            },
            
            # Global training parameters
            'training': {
                'learning_rate': 1e-4,
                'weight_decay': 1e-5,
                'batch_size': 8,
                'max_epochs': 100
            },
            
            # Loss weights
            'loss_weights': {
                'classification': 1.0,
                'ssl_global': 0.3,
                'ssl_local': 0.2,
                'graph_regularization': 0.05,
                'uncertainty_regularization': 0.1
            }
        }
        
        self.config = config if config is not None else default_config
        self.input_channels = input_channels
        self.num_classes = num_classes
        
        # Set up logging
        self.logger = logging.getLogger(__name__)
        
        # Phase I: Adaptive Multi-Resolution Framework
        self.adaptive_multi_resolution = AdaptiveMultiResolution(
            config=self.config['amr_config'],
            input_channels=input_channels,
            num_classes=num_classes
        )
        
        # Phase II: Resource-Aware Graph Neural Network
        amr_feature_dim = self.adaptive_multi_resolution.get_feature_dim()
        self.graph_neural_network = ResourceAwareGNN(
            config=self.config['gnn_config'],
            feature_dim=amr_feature_dim,
            num_classes=num_classes
        )
        
        # Phase III: Hierarchical Self-Supervised Learning
        gnn_feature_dim = self.graph_neural_network.get_feature_dim()
        self.hierarchical_ssl = HierarchicalSSL(
            config=self.config['ssl_config'],
            encoder_dim=amr_feature_dim,
            graph_dim=gnn_feature_dim
        )
        
        # Phase IV: Uncertainty-Guided Adaptive Processing
        self.uncertainty_processor = UncertaintyProcessor(
            config=self.config['uncertainty_config'],
            model_components=[
                self.adaptive_multi_resolution,
                self.graph_neural_network
            ]
        )
        
        # Feature integration will be built dynamically - FIXED APPROACH
        self.feature_fusion = None
        self.classifier = None
        self._dimensions_set = False
        
        # Performance monitoring
        self.performance_stats = {
            'resolution_usage': {'32': 0, '64': 0, '128': 0},
            'memory_usage': [],
            'inference_times': [],
            'confidence_scores': []
        }
        
        self.logger.info("L-AMRG-SSL framework initialized successfully")
        self.logger.info(f"Target VRAM usage: <{self.config['uncertainty_config']['system_optimization']['max_memory_gb']}GB")
        self.logger.info("Feature integration will be built dynamically on first forward pass")
    
    def safe_view_5d(x: torch.Tensor, C: int, D: int = 4, H: int = 4, W: int = 4) -> torch.Tensor:
        """
        View tensor as [B, C, D, H, W] using the actual leading batch dimension.
        If numel mismatch prevents an exact view, fallback to adaptive pooling into the target grid.
        """
        if x.numel() == 0:
            B = 0 if x.dim() > 0 else 1
            return torch.zeros(B, C, D, H, W, device=x.device, dtype=x.dtype)
        B = x.size(0) if x.dim() > 0 else 1
        target_elems = B * C * D * H * W
        if x.numel() == target_elems:
            return x.view(B, C, D, H, W)
        # Fallback: normalize to [B, C, d, h, w] then pool to D,H,W
        if x.dim() == 2:
            x = x.view(B, x.size(1), 1, 1, 1)
        elif x.dim() == 3:
            x = x.mean(1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        elif x.dim() == 4:
            x = x.unsqueeze(2)
        elif x.dim() >= 6:
            x = x.view(B, -1, 1, 1, 1)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = torch.nn.functional.adaptive_avg_pool3d(x, (D, H, W))
        if x.size(1) != C:
            # Channel mismatch: project channels
            proj = torch.nn.Conv3d(x.size(1), C, kernel_size=1, bias=False).to(x.device)
            with torch.no_grad():
                x = proj(x)
        return x    
    def _setup_feature_integration(self, amr_features, gnn_features, ssl_features):
        """Dynamically setup feature integration based on actual feature dimensions."""
        
        if self._dimensions_set:
            return  # Already set up
        
        # Get actual dimensions from forward pass
        amr_dim = amr_features.size(-1)
        gnn_dim = gnn_features.size(-1) 
        ssl_dim = ssl_features.size(-1)
        
        total_dim = amr_dim + gnn_dim + ssl_dim
        hidden_dim = max(64, total_dim // 4)
        final_dim = max(32, hidden_dim // 2)
        
        print(f"🔧 Building feature integration: AMR({amr_dim}) + GNN({gnn_dim}) + SSL({ssl_dim}) = {total_dim}")
        
        # Build feature fusion network
        self.feature_fusion = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, final_dim),
            nn.BatchNorm1d(final_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        ).to(amr_features.device)
        
        # Build classifier
        self.classifier = nn.Sequential(
            nn.Linear(final_dim, max(16, final_dim // 2)),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(max(16, final_dim // 2), self.num_classes)
        ).to(amr_features.device)
        
        self._dimensions_set = True
        
        self.logger.info(f"Dynamic feature integration built: {total_dim} -> {hidden_dim} -> {final_dim} -> {self.num_classes}")
    
    def _check_memory_usage(self) -> float:
        """Check current GPU memory usage."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024**3)
        return 0.0
    
    def _update_performance_stats(self, outputs: Dict[str, Any]):
        """Update performance monitoring statistics."""
        
        # Resolution usage tracking
        if 'resolution_used' in outputs:
            res_used = outputs['resolution_used']
            if isinstance(res_used, int):
                self.performance_stats['resolution_usage'][str(res_used)] += 1
        
        # Memory usage tracking
        current_memory = self._check_memory_usage()
        self.performance_stats['memory_usage'].append(current_memory)
        
        # Keep only last 100 measurements
        if len(self.performance_stats['memory_usage']) > 100:
            self.performance_stats['memory_usage'].pop(0)
        
        # Confidence tracking
        if 'confidence' in outputs:
            conf_scores = outputs['confidence']
            if torch.is_tensor(conf_scores):
                avg_confidence = conf_scores.mean().item()
                self.performance_stats['confidence_scores'].append(avg_confidence)
                if len(self.performance_stats['confidence_scores']) > 100:
                    self.performance_stats['confidence_scores'].pop(0)
    
    def forward(
        self,
        x: torch.Tensor,
        synthetic_data: Optional[torch.Tensor] = None,
        training: bool = None,
        return_intermediates: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        L-AMRG-SSL forward pass integrating all four phases.
        
        Args:
            x: Input MRI tensor [B, C, H, W, D] where C=4 for BraTS (T1, T1CE, T2, FLAIR)
            synthetic_data: Optional synthetic data for SSL [B_syn, C, H, W, D]
            training: Whether in training mode (auto-detected if None)
            return_intermediates: Whether to return intermediate features
            
        Returns:
            Dict containing final predictions, confidence scores, and optional intermediates
        """
        
        if training is None:
            training = self.training
        
        batch_size = x.size(0)
        device = x.device
        
        # Initialize output dictionary
        outputs = {
            'batch_size': batch_size,
            'device': str(device)
        }
        
        # Phase I: Adaptive Multi-Resolution Processing
        start_memory = self._check_memory_usage()
        
        amr_outputs = self.adaptive_multi_resolution(
            x, 
            training=training,
            force_full_resolution=False
        )
        
        # Extract AMR features and info
        amr_features = amr_outputs['features']  # [B, amr_dim]
        amr_global_features = amr_outputs['global_features']  # [B, C, 4, 4, 4]
        resolution_used = amr_outputs.get('resolution_used', 128)
        
        outputs.update({
            'amr_predictions': amr_outputs['predictions'],
            'amr_confidence': amr_outputs['confidence'],
            'resolution_used': resolution_used
        })
        
        # Phase II: Graph Neural Network Processing
        # Convert AMR global features for graph construction
        gnn_outputs = self.graph_neural_network(
            features=amr_global_features,
            training=training
        )
        
        gnn_features = gnn_outputs['features']  # [B, gnn_dim]
        graph_loss = gnn_outputs.get('graph_loss', torch.tensor(0.0, device=device))
        
        # Phase III: Hierarchical Self-Supervised Learning - FIXED
        if training and synthetic_data is not None:
            # Process synthetic data through AMR for SSL
            with torch.no_grad():
                synthetic_amr = self.adaptive_multi_resolution(
                    synthetic_data, 
                    training=False,
                    force_full_resolution=False
                )
                synthetic_global_features = synthetic_amr['features']
        else:
            synthetic_global_features = None
        
        # Get batch-wise aggregated local features instead of all node features
        batch_size = amr_features.size(0)
        nodes_per_batch = gnn_outputs['node_features'].size(0) // batch_size
        
        # Reshape node features to [B, N, C] and take mean across nodes
        node_features_reshaped = gnn_outputs['node_features'].view(batch_size, nodes_per_batch, -1)
        local_features_aggregated = node_features_reshaped.mean(dim=1)  # [B, C]
        
        ssl_outputs = self.hierarchical_ssl(
            global_features=amr_features,
            local_features=local_features_aggregated,  # ← FIXED: Use aggregated features
            synthetic_features=synthetic_global_features,
            training=training
        )

        
        ssl_features = ssl_outputs['features']  # [B, ssl_dim]
        ssl_loss = ssl_outputs.get('ssl_loss', torch.tensor(0.0, device=device))
        
        # DEBUG: Print actual dimensions
        print(f"🔍 Feature dimensions:")
        print(f"   AMR: {amr_features.shape}")
        print(f"   GNN: {gnn_features.shape}")
        print(f"   SSL: {ssl_features.shape}")
        
        # Feature Integration - FIXED: Dynamic setup
        combined_features = torch.cat([
            amr_features,
            gnn_features, 
            ssl_features
        ], dim=-1)
        
        print(f"   Combined: {combined_features.shape}")
        
        # Setup feature integration dynamically if not done
        self._setup_feature_integration(amr_features, gnn_features, ssl_features)
        
        # Apply feature fusion
        fused_features = self.feature_fusion(combined_features)
        
        # Final classification
        final_logits = self.classifier(fused_features)
        final_predictions = F.softmax(final_logits, dim=-1)
        final_confidence, predicted_classes = torch.max(final_predictions, dim=-1)
        
        # Phase IV: Uncertainty-Guided Processing
        uncertainty_outputs = self.uncertainty_processor(
            logits=final_logits,
            features=fused_features,
            training=training
        )
        
        # Final outputs
        outputs.update({
            'logits': final_logits,
            'predictions': final_predictions,
            'predicted_classes': predicted_classes,
            'confidence': uncertainty_outputs['confidence'],
            'uncertainty': uncertainty_outputs['uncertainty'],
            'final_memory_usage': self._check_memory_usage() - start_memory
        })
        
        # Add losses for training
        if training:
            total_loss = self._compute_total_loss(
                classification_logits=final_logits,
                ssl_loss=ssl_loss,
                graph_loss=graph_loss,
                uncertainty_outputs=uncertainty_outputs
            )
            outputs['loss'] = total_loss
            outputs['loss_components'] = {
                'ssl_loss': ssl_loss,
                'graph_loss': graph_loss,
                'uncertainty_loss': uncertainty_outputs.get('uncertainty_loss', torch.tensor(0.0))
            }
        
        # Add intermediate features if requested
        if return_intermediates:
            outputs['intermediates'] = {
                'amr_features': amr_features,
                'gnn_features': gnn_features,
                'ssl_features': ssl_features,
                'fused_features': fused_features,
                'amr_global_features': amr_global_features,
                'processing_info': amr_outputs.get('processing_info', {})
            }
        
        # Update performance statistics
        self._update_performance_stats(outputs)
        
        return outputs
    
    def _compute_total_loss(
        self,
        classification_logits: torch.Tensor,
        ssl_loss: torch.Tensor,
        graph_loss: torch.Tensor,
        uncertainty_outputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Compute weighted total loss for training."""
        
        weights = self.config['loss_weights']
        
        # Note: Classification loss will be computed externally with targets
        # Here we combine the self-supervised and regularization losses
        total_loss = (
            weights['ssl_global'] * ssl_loss +
            weights['graph_regularization'] * graph_loss +
            weights['uncertainty_regularization'] * uncertainty_outputs.get('uncertainty_loss', torch.tensor(0.0))
        )
        
        return total_loss
    
    def compute_classification_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute classification loss with class weights if needed."""
        
        # Use class weights for imbalanced dataset
        class_weights = None
        if hasattr(self, 'class_weights'):
            class_weights = self.class_weights.to(logits.device)
        
        classification_loss = F.cross_entropy(
            logits, targets, weight=class_weights, label_smoothing=0.1
        )
        
        return classification_loss * self.config['loss_weights']['classification']
    
    def set_class_weights(self, class_weights: torch.Tensor):
        """Set class weights for handling imbalanced datasets."""
        self.register_buffer('class_weights', class_weights)
    
    def enable_memory_efficient_mode(self):
        """Enable memory efficient processing across all components."""
        self.adaptive_multi_resolution.enable_memory_efficient_mode()
        self.graph_neural_network.enable_sparse_mode()
        self.uncertainty_processor.enable_efficient_sampling()
        self.logger.info("Memory efficient mode enabled")
    
    def disable_memory_efficient_mode(self):
        """Disable memory efficient mode for potentially faster inference."""
        self.adaptive_multi_resolution.disable_memory_efficient_mode()
        self.graph_neural_network.disable_sparse_mode()
        self.uncertainty_processor.disable_efficient_sampling()
        self.logger.info("Memory efficient mode disabled")
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get comprehensive model summary and statistics - FIXED for dynamic integration."""
        
        # Model complexity
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # Component-wise parameters
        amr_params = sum(p.numel() for p in self.adaptive_multi_resolution.parameters())
        gnn_params = sum(p.numel() for p in self.graph_neural_network.parameters())
        ssl_params = sum(p.numel() for p in self.hierarchical_ssl.parameters())
        uncertainty_params = sum(p.numel() for p in self.uncertainty_processor.parameters())
        
        # Feature integration params - handle None case
        feature_integration_params = 0
        if self.feature_fusion is not None and self.classifier is not None:
            feature_integration_params = (
                sum(p.numel() for p in self.feature_fusion.parameters()) + 
                sum(p.numel() for p in self.classifier.parameters())
            )
        
        # Performance statistics - handle empty case
        avg_memory = sum(self.performance_stats['memory_usage']) / max(len(self.performance_stats['memory_usage']), 1)
        avg_confidence = sum(self.performance_stats['confidence_scores']) / max(len(self.performance_stats['confidence_scores']), 1)
        
        summary = {
            'model_info': {
                'name': 'L-AMRG-SSL',
                'input_channels': self.input_channels,
                'num_classes': self.num_classes,
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'model_size_mb': total_params * 4 / (1024**2)
            },
            
            'component_parameters': {
                'adaptive_multi_resolution': amr_params,
                'graph_neural_network': gnn_params,
                'hierarchical_ssl': ssl_params,
                'uncertainty_processor': uncertainty_params,
                'feature_integration': feature_integration_params
            },
            
            'performance_stats': {
                'average_memory_usage_gb': avg_memory,
                'average_confidence': avg_confidence,
                'resolution_usage': self.performance_stats['resolution_usage'].copy(),
                'memory_efficiency_target': f"<{self.config['uncertainty_config']['system_optimization']['max_memory_gb']}GB"
            },
            
            'configuration': {
                'resolution_levels': self.config['amr_config']['resolution_levels'],
                'confidence_thresholds': self.config['amr_config']['confidence_thresholds'],
                'graph_sparsity': f"{(1-self.config['gnn_config']['adjacency_density'])*100:.0f}% reduction",
                'mc_dropout_samples': self.config['uncertainty_config']['mc_dropout']['num_samples']
            },
            
            'feature_integration_status': 'Dynamic (built on first forward pass)' if self.feature_fusion is None else 'Built'
        }
        
        return summary
    
    def predict(
        self,
        x: torch.Tensor,
        return_uncertainty: bool = True,
        return_intermediates: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Inference-only prediction with uncertainty quantification.
        
        Args:
            x: Input tensor [B, C, H, W, D]
            return_uncertainty: Whether to compute uncertainty estimates
            return_intermediates: Whether to return intermediate features
            
        Returns:
            Dictionary with predictions and optional uncertainty/intermediates
        """
        
        self.eval()
        with torch.no_grad():
            outputs = self.forward(
                x=x,
                synthetic_data=None,
                training=False,
                return_intermediates=return_intermediates
            )
        
        # Clean up outputs for inference
        prediction_outputs = {
            'predictions': outputs['predictions'],
            'predicted_classes': outputs['predicted_classes'],
            'confidence': outputs['confidence'],
            'resolution_used': outputs['resolution_used']
        }
        
        if return_uncertainty:
            prediction_outputs['uncertainty'] = outputs['uncertainty']
        
        if return_intermediates:
            prediction_outputs['intermediates'] = outputs.get('intermediates', {})
        
        return prediction_outputs
    
    @classmethod
    def from_config(cls, config_dict: Dict[str, Any]) -> 'LAMRGSSL':
        """Create model from configuration dictionary."""
        
        input_channels = config_dict.get('input_channels', 4)
        num_classes = config_dict.get('num_classes', 4)
        
        return cls(
            input_channels=input_channels,
            num_classes=num_classes,
            config=config_dict
        )
    
    def save_checkpoint(self, filepath: str, epoch: int, optimizer_state: Optional[Dict] = None):
        """Save model checkpoint with configuration and performance stats."""
        
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'model_summary': self.get_model_summary(),
            'epoch': epoch,
            'performance_stats': self.performance_stats
        }
        
        if optimizer_state:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        torch.save(checkpoint, filepath)
        self.logger.info(f"Checkpoint saved to {filepath}")
    
    @classmethod
    def load_checkpoint(cls, filepath: str, map_location: Optional[str] = None) -> 'LAMRGSSL':
        """Load model from checkpoint."""
        
        checkpoint = torch.load(filepath, map_location=map_location)
        
        # Create model with saved configuration
        model = cls(
            input_channels=checkpoint['config'].get('input_channels', 4),
            num_classes=checkpoint['config'].get('num_classes', 4),
            config=checkpoint['config']
        )
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Restore performance stats
        if 'performance_stats' in checkpoint:
            model.performance_stats = checkpoint['performance_stats']
        
        return model
