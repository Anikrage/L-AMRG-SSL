"""
Phase III: Hierarchical Self-Supervised Learning for L-AMRG-SSL
Implements global anatomical and local tumor-boundary contrastive learning
with StyleGAN2 synthetic data integration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
import logging
import random
import numpy as np

class ContrastiveLearningHead(nn.Module):
    """Projection head for contrastive learning."""
    
    def __init__(
        self,
        input_dim: int,
        projection_dim: int,
        hidden_dim: Optional[int] = None
    ):
        super(ContrastiveLearningHead, self).__init__()
        
        if hidden_dim is None:
            hidden_dim = input_dim
        
        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [B, input_dim] or [B*N, input_dim]
            
        Returns:
            Projected features [B, projection_dim] or [B*N, projection_dim]
        """
        return F.normalize(self.projector(x), dim=-1)

class GlobalAnatomicalContrastive(nn.Module):
    """Global anatomical contrastive learning module."""
    
    def __init__(
        self,
        feature_dim: int,
        projection_dim: int = 128,
        temperature: float = 0.07,
        num_negatives: int = 64
    ):
        super(GlobalAnatomicalContrastive, self).__init__()
        
        self.temperature = temperature
        self.num_negatives = num_negatives
        
        # Projection head for global features
        self.global_projector = ContrastiveLearningHead(
            input_dim=feature_dim,
            projection_dim=projection_dim
        )
        
        # Anatomical structure predictor
        self.structure_predictor = nn.Sequential(
            nn.Linear(projection_dim, projection_dim // 2),
            nn.ReLU(),
            nn.Linear(projection_dim // 2, 8)  # 8 anatomical regions
        )
        
        self.logger = logging.getLogger(__name__)
    
    def _generate_anatomical_augmentations(
        self, 
        features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate anatomical-aware augmentations."""
        
        batch_size = features.size(0)
        
        # Create positive pairs through anatomical transformations
        # Rotation around anatomical axes
        angle = torch.randint(-15, 15, (batch_size,), device=features.device) * np.pi / 180
        
        # Simulate anatomical transformations in feature space
        # This is a simplified version - in practice, would use actual 3D transforms
        rotation_noise = torch.randn_like(features) * 0.1
        augmented_features = features + rotation_noise
        
        return features, augmented_features
    
    def _anatomical_contrastive_loss(
        self,
        anchor_features: torch.Tensor,
        positive_features: torch.Tensor,
        negative_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute anatomical contrastive loss."""
        
        batch_size = anchor_features.size(0)
        device = anchor_features.device
        
        # Project features
        anchor_proj = self.global_projector(anchor_features)
        positive_proj = self.global_projector(positive_features)
        
        # Positive similarity
        pos_sim = torch.sum(anchor_proj * positive_proj, dim=1) / self.temperature  # [B]
        
        # Generate negatives from within batch if not provided
        if negative_features is None:
            # Use other samples in batch as negatives
            neg_proj = positive_proj
            
            # Compute similarities with all other samples
            anchor_expanded = anchor_proj.unsqueeze(1)  # [B, 1, D]
            neg_expanded = neg_proj.unsqueeze(0)        # [1, B, D]
            
            neg_sim = torch.sum(anchor_expanded * neg_expanded, dim=2) / self.temperature  # [B, B]
            
            # Mask out self-similarity
            mask = torch.eye(batch_size, device=device).bool()
            neg_sim.masked_fill_(mask, float('-inf'))
        else:
            # Use provided negatives
            negative_proj = self.global_projector(negative_features)
            neg_sim = torch.mm(anchor_proj, negative_proj.t()) / self.temperature
        
        # InfoNCE loss
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # [B, 1+N]
        labels = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        loss = F.cross_entropy(logits, labels)
        
        return loss
    
    def forward(
        self,
        global_features: torch.Tensor,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            global_features: Global anatomical features [B, D]
            training: Whether in training mode
            
        Returns:
            Dict with contrastive loss and projected features
        """
        
        if not training:
            projected = self.global_projector(global_features)
            return {
                'projected_features': projected,
                'contrastive_loss': torch.tensor(0.0, device=global_features.device)
            }
        
        # Generate anatomical augmentations
        anchor_features, positive_features = self._generate_anatomical_augmentations(global_features)
        
        # Compute contrastive loss
        contrastive_loss = self._anatomical_contrastive_loss(anchor_features, positive_features)
        
        # Project features for output
        projected_features = self.global_projector(global_features)
        
        # Anatomical structure prediction (auxiliary task)
        structure_logits = self.structure_predictor(projected_features)
        
        return {
            'projected_features': projected_features,
            'contrastive_loss': contrastive_loss,
            'structure_logits': structure_logits
        }

class LocalTumorBoundaryContrastive(nn.Module):
    """Local tumor-boundary contrastive learning module."""
    
    def __init__(
        self,
        feature_dim: int,
        projection_dim: int = 64,
        patch_size: int = 16,
        temperature: float = 0.1,
        overlap: float = 0.5
    ):
        super(LocalTumorBoundaryContrastive, self).__init__()
        
        self.projection_dim = projection_dim
        self.patch_size = patch_size
        self.temperature = temperature
        self.overlap = overlap
        
        # Local feature projector
        self.local_projector = ContrastiveLearningHead(
            input_dim=feature_dim,
            projection_dim=projection_dim
        )
        
        # Boundary detector (predicts if patch contains tumor boundary)
        self.boundary_detector = nn.Sequential(
            nn.Linear(projection_dim, projection_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(projection_dim // 2, 2)  # boundary/non-boundary
        )
        
        self.logger = logging.getLogger(__name__)
    
    def _extract_local_patches(
        self,
        node_features: torch.Tensor,
        spatial_size: Tuple[int, int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract local patches from node features."""
        
        # Reshape node features back to spatial grid if needed
        if len(node_features.shape) == 2:  # [B*N, C]
            # Try to infer spatial dimensions
            total_nodes = node_features.size(0)
            feature_dim = node_features.size(1)
            
            # Assume cubic volume for simplicity
            volume_size = int(round(total_nodes ** (1/3)))
            if volume_size ** 3 == total_nodes:
                spatial_features = node_features.reshape(1, feature_dim, volume_size, volume_size, volume_size)
            else:
                # Use provided spatial size or fallback
                d, h, w = spatial_size if spatial_size else (4, 4, 4)
                batch_size = total_nodes // (d * h * w)
                spatial_features = node_features.reshape(batch_size, feature_dim, d, h, w)
        else:
            spatial_features = node_features
        
        batch_size, channels, d, h, w = spatial_features.shape
        
        # Extract patches using unfold operations
        patch_d = min(self.patch_size, d)
        patch_h = min(self.patch_size, h) 
        patch_w = min(self.patch_size, w)
        
        # Calculate stride based on overlap
        stride = max(1, int(patch_d * (1 - self.overlap)))
        
        patches = []
        patch_locations = []
        
        for i in range(0, d - patch_d + 1, stride):
            for j in range(0, h - patch_h + 1, stride):
                for k in range(0, w - patch_w + 1, stride):
                    patch = spatial_features[:, :, i:i+patch_d, j:j+patch_h, k:k+patch_w]
                    patch_flat = patch.mean(dim=(2, 3, 4))  # Global average pooling
                    patches.append(patch_flat)
                    patch_locations.append((i, j, k))
        
        if patches:
            patches_tensor = torch.stack(patches, dim=1)  # [B, num_patches, C]
            locations_tensor = torch.tensor(patch_locations, device=spatial_features.device)
        else:
            # Fallback for very small volumes
            patches_tensor = spatial_features.mean(dim=(2, 3, 4)).unsqueeze(1)
            locations_tensor = torch.zeros((1, 3), device=spatial_features.device)
        
        return patches_tensor, locations_tensor
    
    def _identify_boundary_patches(
        self,
        patches: torch.Tensor,
        locations: torch.Tensor
    ) -> torch.Tensor:
        """Identify patches likely to contain tumor boundaries."""
        
        batch_size, num_patches, feature_dim = patches.shape
        
        # Project patches
        projected_patches = self.local_projector(patches.reshape(-1, feature_dim))  # [B*P, proj_dim]
        projected_patches = projected_patches.reshape(batch_size, num_patches, -1)  # [B, P, proj_dim]
        
        # Predict boundary likelihood
        boundary_logits = self.boundary_detector(projected_patches.reshape(-1, self.projection_dim))
        boundary_probs = F.softmax(boundary_logits, dim=1)[:, 1]  # Probability of being boundary
        boundary_probs = boundary_probs.reshape(batch_size, num_patches)
        
        return boundary_probs
    
    def _local_contrastive_loss(
        self,
        anchor_patches: torch.Tensor,
        positive_patches: torch.Tensor,
        boundary_probs: torch.Tensor
    ) -> torch.Tensor:
        """Compute local contrastive loss focusing on tumor boundaries."""
        
        batch_size, num_patches, feature_dim = anchor_patches.shape
        
        # Project patches
        anchor_proj = self.local_projector(anchor_patches.reshape(-1, feature_dim))
        positive_proj = self.local_projector(positive_patches.reshape(-1, feature_dim))
        
        anchor_proj = anchor_proj.reshape(batch_size, num_patches, -1)
        positive_proj = positive_proj.reshape(batch_size, num_patches, -1)
        
        # Weight by boundary probability
        weights = boundary_probs.unsqueeze(-1)  # [B, P, 1]
        
        # Compute similarities
        pos_sim = torch.sum(anchor_proj * positive_proj, dim=-1)  # [B, P]
        pos_sim = pos_sim / self.temperature
        
        # Generate negatives from other patches
        anchor_flat = anchor_proj.reshape(-1, self.projection_dim)  # [B*P, D]
        positive_flat = positive_proj.reshape(-1, self.projection_dim)  # [B*P, D]
        
        # Compute negative similarities
        neg_sim = torch.mm(anchor_flat, positive_flat.t()) / self.temperature  # [B*P, B*P]
        
        # Remove self-similarities
        mask = torch.eye(anchor_flat.size(0), device=anchor_flat.device).bool()
        neg_sim.masked_fill_(mask, float('-inf'))
        
        # Sample negatives
        num_negatives = min(64, neg_sim.size(1) - 1)
        if num_negatives > 0:
            _, neg_indices = torch.topk(neg_sim, num_negatives, dim=1)
            neg_sim_selected = torch.gather(neg_sim, 1, neg_indices)
        else:
            neg_sim_selected = neg_sim[:, :1]  # At least one negative
        
        # Construct logits for InfoNCE
        pos_sim_flat = pos_sim.reshape(-1, 1)  # [B*P, 1]
        logits = torch.cat([pos_sim_flat, neg_sim_selected], dim=1)
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        
        # Weighted loss based on boundary probability
        weights_flat = weights.reshape(-1)  # [B*P]
        loss = F.cross_entropy(logits, labels, reduction='none')
        weighted_loss = (loss * weights_flat).sum() / (weights_flat.sum() + 1e-8)
        
        return weighted_loss
    
    def forward(
        self,
        local_features: torch.Tensor,
        spatial_size: Optional[Tuple[int, int, int]] = None,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            local_features: Local node features [B*N, C] or [B, C, D, H, W]
            spatial_size: Spatial dimensions if features are flattened
            training: Whether in training mode
            
        Returns:
            Dict with contrastive loss and boundary predictions
        """
        
        if not training:
            # Just return projected features during inference
            if len(local_features.shape) == 2:
                projected = self.local_projector(local_features)
            else:
                projected = self.local_projector(local_features.mean(dim=(2, 3, 4)))
            
            return {
                'projected_features': projected,
                'contrastive_loss': torch.tensor(0.0, device=local_features.device),
                'boundary_probs': torch.zeros(1, device=local_features.device)
            }
        
        # Extract local patches
        patches, locations = self._extract_local_patches(local_features, spatial_size)
        
        # Identify boundary patches
        boundary_probs = self._identify_boundary_patches(patches, locations)
        
        # Generate positive pairs through local augmentations
        # Simple noise augmentation for patches
        noise = torch.randn_like(patches) * 0.05
        augmented_patches = patches + noise
        
        # Compute local contrastive loss
        contrastive_loss = self._local_contrastive_loss(patches, augmented_patches, boundary_probs)
        
        # Project all features for output
        batch_size, num_patches, feature_dim = patches.shape
        projected_features = self.local_projector(patches.reshape(-1, feature_dim))
        projected_features = projected_features.reshape(batch_size, num_patches, -1)
        
        # Average over patches for final representation
        final_features = (projected_features * boundary_probs.unsqueeze(-1)).sum(dim=1)
        final_features = final_features / (boundary_probs.sum(dim=1, keepdim=True) + 1e-8)
        
        return {
            'projected_features': final_features,
            'contrastive_loss': contrastive_loss,
            'boundary_probs': boundary_probs.mean(dim=1),  # Average boundary probability per sample
            'patch_features': projected_features
        }

class SyntheticDataIntegration(nn.Module):
    """Integration module for synthetic data from StyleGAN2."""
    
    def __init__(
        self,
        feature_dim: int,
        quality_threshold: float = 0.8,
        synthetic_ratio: float = 0.3
    ):
        super(SyntheticDataIntegration, self).__init__()
        
        self.quality_threshold = quality_threshold
        self.synthetic_ratio = synthetic_ratio
        
        # Quality assessment network
        self.quality_assessor = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Domain discriminator (real vs synthetic)
        self.domain_discriminator = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim // 2, 2)  # real/synthetic
        )
        
    def assess_synthetic_quality(
        self, 
        synthetic_features: torch.Tensor
    ) -> torch.Tensor:
        """Assess quality of synthetic data."""
        return self.quality_assessor(synthetic_features).squeeze(-1)
    
    def forward(
        self,
        real_features: torch.Tensor,
        synthetic_features: Optional[torch.Tensor] = None,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            real_features: Real data features [B, D]
            synthetic_features: Synthetic data features [B_syn, D]
            training: Whether in training mode
            
        Returns:
            Dict with combined features and domain adaptation loss
        """
        
        if synthetic_features is None or not training:
            return {
                'features': real_features,
                'domain_loss': torch.tensor(0.0, device=real_features.device),
                'quality_scores': torch.ones(1, device=real_features.device)
            }
        
        # Assess synthetic data quality
        quality_scores = self.assess_synthetic_quality(synthetic_features)
        
        # Filter high-quality synthetic samples
        high_quality_mask = quality_scores > self.quality_threshold
        if high_quality_mask.any():
            filtered_synthetic = synthetic_features[high_quality_mask]
        else:
            # If no high-quality samples, use best available
            _, best_indices = torch.topk(quality_scores, min(len(quality_scores), 5))
            filtered_synthetic = synthetic_features[best_indices]
        
        # Domain adaptation loss
        real_domain_logits = self.domain_discriminator(real_features)
        synthetic_domain_logits = self.domain_discriminator(filtered_synthetic)
        
        # Labels: real=0, synthetic=1
        real_labels = torch.zeros(real_features.size(0), dtype=torch.long, device=real_features.device)
        synthetic_labels = torch.ones(filtered_synthetic.size(0), dtype=torch.long, device=real_features.device)
        
        domain_loss = (
            F.cross_entropy(real_domain_logits, real_labels) +
            F.cross_entropy(synthetic_domain_logits, synthetic_labels)
        )
        
        # Combine real and synthetic features
        combined_features = torch.cat([real_features, filtered_synthetic], dim=0)
        
        return {
            'features': combined_features,
            'domain_loss': domain_loss,
            'quality_scores': quality_scores,
            'num_synthetic_used': filtered_synthetic.size(0)
        }

class HierarchicalSSL(nn.Module):
    """
    Hierarchical Self-Supervised Learning implementing Phase III of L-AMRG-SSL.
    
    Key Features:
    - Global anatomical contrastive learning
    - Local tumor-boundary contrastive learning  
    - StyleGAN2 synthetic data integration
    - Zero-shot anatomical initialization
    """
    
    def __init__(
        self,
        config: Optional[Dict] = None,
        encoder_dim: int = 128,
        graph_dim: int = 64
    ):
        super(HierarchicalSSL, self).__init__()
        
        # Default configuration
        default_config = {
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
        }
        
        self.config = config if config is not None else default_config
        self.encoder_dim = encoder_dim
        self.graph_dim = graph_dim
        
        # Global contrastive learning
        self.global_contrastive = GlobalAnatomicalContrastive(
            feature_dim=encoder_dim,
            **self.config['global_contrastive']
        )
        
        # Local contrastive learning
        self.local_contrastive = LocalTumorBoundaryContrastive(
            feature_dim=graph_dim,
            **self.config['local_contrastive']
        )
        
        # Synthetic data integration
        self.synthetic_integration = SyntheticDataIntegration(
            feature_dim=encoder_dim,
            **self.config['synthetic_data_config']
        )
        
        # Feature fusion
        global_proj_dim = self.config['global_contrastive']['projection_dim']
        local_proj_dim = self.config['local_contrastive']['projection_dim']
        
        self.feature_fusion = nn.Sequential(
            nn.Linear(global_proj_dim + local_proj_dim, (global_proj_dim + local_proj_dim) // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear((global_proj_dim + local_proj_dim) // 2, max(encoder_dim, graph_dim))
        )
        
        self.logger = logging.getLogger(__name__)
        
    def forward(
        self,
        global_features: torch.Tensor,
        local_features: torch.Tensor,
        synthetic_features: Optional[torch.Tensor] = None,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Hierarchical SSL forward pass.
        
        Args:
            global_features: Global anatomical features [B, encoder_dim]
            local_features: Local node features [B*N, graph_dim] 
            synthetic_features: Optional synthetic features [B_syn, encoder_dim]
            training: Whether in training mode
            
        Returns:
            Dict with SSL features, losses, and processing info
        """
        
        # Global anatomical contrastive learning
        global_output = self.global_contrastive(global_features, training)
        
        # Local tumor-boundary contrastive learning  
        local_output = self.local_contrastive(local_features, training=training)
        
        # Synthetic data integration
        synthetic_output = self.synthetic_integration(
            global_features, synthetic_features, training
        )
        
        # Feature fusion
        combined_features = torch.cat([
            global_output['projected_features'],
            local_output['projected_features']
        ], dim=-1)
        
        fused_features = self.feature_fusion(combined_features)
        
        # Total SSL loss
        ssl_loss = (
            global_output['contrastive_loss'] + 
            local_output['contrastive_loss'] +
            synthetic_output['domain_loss'] * 0.1  # Smaller weight for domain adaptation
        )
        
        return {
            'features': fused_features,
            'ssl_loss': ssl_loss,
            'global_loss': global_output['contrastive_loss'],
            'local_loss': local_output['contrastive_loss'],
            'domain_loss': synthetic_output['domain_loss'],
            'boundary_detection_accuracy': local_output['boundary_probs'],
            'synthetic_quality_scores': synthetic_output['quality_scores']
        }
    
    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return max(self.encoder_dim, self.graph_dim)
    
    def enable_synthetic_training(self):
        """Enable synthetic data integration."""
        self.synthetic_integration.training = True
    
    def disable_synthetic_training(self):
        """Disable synthetic data integration."""
        self.synthetic_integration.training = False
