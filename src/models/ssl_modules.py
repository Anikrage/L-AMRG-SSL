"""
Self-Supervised Learning Modules for L-AMRG-SSL
Contrastive learning and pretext task implementations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import math
import random
import numpy as np

class ContrastiveProjector(nn.Module):
    """Projection head for contrastive learning."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        use_bn: bool = True,
        activation: str = "relu"
    ):
        super().__init__()
        
        layers = []
        
        # Hidden layers
        for i in range(num_layers):
            if i == 0:
                in_dim = input_dim
            else:
                in_dim = hidden_dim
            
            out_dim = hidden_dim if i < num_layers - 1 else output_dim
            
            layers.append(nn.Linear(in_dim, out_dim))
            
            if i < num_layers - 1:  # No activation/bn on last layer
                if use_bn:
                    layers.append(nn.BatchNorm1d(out_dim))
                
                if activation == "relu":
                    layers.append(nn.ReLU(inplace=True))
                elif activation == "gelu":
                    layers.append(nn.GELU())
        
        self.projector = nn.Sequential(*layers)
        
        # L2 normalization flag
        self.normalize_output = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project features to contrastive space.
        
        Args:
            x: Input features [B, input_dim]
            
        Returns:
            Projected features [B, output_dim]
        """
        projected = self.projector(x)
        
        if self.normalize_output:
            projected = F.normalize(projected, dim=-1)
        
        return projected

class GlobalContrastiveModule(nn.Module):
    """Global contrastive learning module with momentum encoder."""
    
    def __init__(
        self,
        feature_dim: int,
        projection_dim: int = 128,
        temperature: float = 0.07,
        momentum: float = 0.999,
        queue_size: int = 65536
    ):
        super().__init__()
        
        self.temperature = temperature
        self.momentum = momentum
        self.queue_size = queue_size
        
        # Projectors
        self.projector_q = ContrastiveProjector(
            feature_dim, feature_dim, projection_dim
        )
        self.projector_k = ContrastiveProjector(
            feature_dim, feature_dim, projection_dim
        )
        
        # Initialize key projector with query projector weights
        for param_q, param_k in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        
        # Memory queue for negatives
        self.register_buffer("queue", torch.randn(projection_dim, queue_size))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
    
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """Momentum update of the key encoder."""
        for param_q, param_k in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        """Update the memory queue."""
        batch_size = keys.shape[0]
        
        ptr = int(self.queue_ptr)
        
        # Replace the keys at ptr (dequeue and enqueue)
        if ptr + batch_size <= self.queue_size:
            self.queue[:, ptr:ptr + batch_size] = keys.T
        else:
            # Handle circular buffer
            remaining = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            self.queue[:, :batch_size - remaining] = keys[remaining:].T
        
        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr
    
    def forward(
        self,
        query_features: torch.Tensor,
        key_features: Optional[torch.Tensor] = None,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through global contrastive learning.
        
        Args:
            query_features: Query features [B, feature_dim]
            key_features: Key features [B, feature_dim] (defaults to query_features)
            training: Training mode flag
            
        Returns:
            Dictionary with contrastive loss and statistics
        """
        
        if key_features is None:
            key_features = query_features
        
        batch_size = query_features.size(0)
        
        # Compute query features
        q = self.projector_q(query_features)  # [B, projection_dim]
        
        # Compute key features
        with torch.no_grad():
            if training:
                self._momentum_update_key_encoder()
            
            k = self.projector_k(key_features)  # [B, projection_dim]
        
        # Positive logits: [B, 1]
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        
        # Negative logits: [B, queue_size]
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        
        # Combine logits: [B, 1 + queue_size]
        logits = torch.cat([l_pos, l_neg], dim=1)
        
        # Apply temperature
        logits /= self.temperature
        
        # Labels: positives are at index 0
        labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
        
        # Contrastive loss
        loss = F.cross_entropy(logits, labels)
        
        # Update the queue
        if training:
            self._dequeue_and_enqueue(k)
        
        # Accuracy (for monitoring)
        with torch.no_grad():
            pred = logits.argmax(dim=1)
            acc = (pred == labels).float().mean()
        
        return {
            'loss': loss,
            'accuracy': acc,
            'positive_similarities': l_pos.mean(),
            'negative_similarities': l_neg.mean(),
            'logits': logits
        }

class LocalContrastiveModule(nn.Module):
    """Local patch-based contrastive learning."""
    
    def __init__(
        self,
        feature_dim: int,
        projection_dim: int = 64,
        patch_size: int = 8,
        temperature: float = 0.1,
        num_patches: int = 256
    ):
        super().__init__()
        
        self.patch_size = patch_size
        self.temperature = temperature
        self.num_patches = num_patches
        
        # Patch projector
        self.patch_projector = ContrastiveProjector(
            feature_dim, feature_dim // 2, projection_dim
        )
        
        # Patch sampling strategy
        self.patch_sampler = PatchSampler(patch_size, num_patches)
    
    def forward(
        self,
        features: torch.Tensor,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for local contrastive learning.
        
        Args:
            features: Feature maps [B, C, D, H, W]
            training: Training mode flag
            
        Returns:
            Dictionary with local contrastive loss
        """
        
        batch_size = features.size(0)
        
        # Extract patches
        patches = self.patch_sampler(features)  # [B, num_patches, C, patch_size^3]
        
        # Flatten patches for projection
        B, N, C, P = patches.shape
        patches_flat = patches.reshape(B * N, C * P)
        
        # Project patches
        patch_embeddings = self.patch_projector(patches_flat)  # [B*N, projection_dim]
        patch_embeddings = patch_embeddings.reshape(B, N, -1)  # [B, N, projection_dim]
        
        # Compute local contrastive loss
        loss = self._compute_local_contrastive_loss(patch_embeddings)
        
        return {
            'loss': loss,
            'num_patches': N,
            'patch_embeddings': patch_embeddings
        }
    
    def _compute_local_contrastive_loss(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute contrastive loss between patches."""
        
        B, N, D = embeddings.shape
        
        # Compute similarity matrix
        embeddings_flat = embeddings.reshape(B * N, D)
        sim_matrix = torch.mm(embeddings_flat, embeddings_flat.t()) / self.temperature
        
        # Create mask for positive pairs (same image)
        batch_indices = torch.arange(B, device=embeddings.device).repeat_interleave(N)
        pos_mask = (batch_indices.unsqueeze(0) == batch_indices.unsqueeze(1)).float()
        
        # Exclude self-similarities
        identity_mask = torch.eye(B * N, device=embeddings.device)
        pos_mask = pos_mask - identity_mask
        
        # Compute InfoNCE loss
        exp_sim = torch.exp(sim_matrix)
        pos_sum = (exp_sim * pos_mask).sum(dim=1, keepdim=True)
        neg_sum = exp_sim.sum(dim=1, keepdim=True) - torch.diag(exp_sim).unsqueeze(1)
        
        loss = -torch.log(pos_sum / (pos_sum + neg_sum + 1e-8))
        loss = loss[pos_mask.sum(dim=1) > 0].mean()  # Only consider samples with positives
        
        return loss

class PatchSampler(nn.Module):
    """Patch sampling for local contrastive learning."""
    
    def __init__(self, patch_size: int, num_patches: int):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = num_patches
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Sample patches from feature maps.
        
        Args:
            features: Feature maps [B, C, D, H, W]
            
        Returns:
            Sampled patches [B, num_patches, C, patch_size^3]
        """
        
        B, C, D, H, W = features.shape
        
        # Ensure patch size fits
        max_d = max(1, D - self.patch_size + 1)
        max_h = max(1, H - self.patch_size + 1)  
        max_w = max(1, W - self.patch_size + 1)
        
        patches = []
        
        for b in range(B):
            batch_patches = []
            
            for _ in range(self.num_patches):
                # Random patch location
                d_start = random.randint(0, max_d - 1) if max_d > 1 else 0
                h_start = random.randint(0, max_h - 1) if max_h > 1 else 0
                w_start = random.randint(0, max_w - 1) if max_w > 1 else 0
                
                # Extract patch
                patch = features[b, :, 
                    d_start:d_start + self.patch_size,
                    h_start:h_start + self.patch_size,
                    w_start:w_start + self.patch_size
                ]
                
                # Flatten patch
                patch_flat = patch.flatten()
                batch_patches.append(patch_flat)
            
            patches.append(torch.stack(batch_patches))
        
        return torch.stack(patches)

class PretextTaskModule(nn.Module):
    """Multiple pretext tasks for self-supervised learning."""
    
    def __init__(
        self,
        feature_dim: int,
        task_weights: Optional[Dict[str, float]] = None
    ):
        super().__init__()
        
        if task_weights is None:
            task_weights = {
                'inpainting': 1.0,
                'rotation': 0.5,
                'context_prediction': 0.5
            }
        
        self.task_weights = task_weights
        
        # Inpainting task
        if 'inpainting' in task_weights:
            self.inpainting_head = nn.Sequential(
                nn.Conv3d(feature_dim, feature_dim // 2, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(feature_dim // 2, feature_dim // 4, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(feature_dim // 4, 1, 3, padding=1),  # Single channel output
                nn.Tanh()
            )
        
        # Rotation prediction task
        if 'rotation' in task_weights:
            self.rotation_head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(),
                nn.Linear(feature_dim, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 4)  # 4 rotation classes (0°, 90°, 180°, 270°)
            )
        
        # Context prediction task  
        if 'context_prediction' in task_weights:
            self.context_head = nn.Sequential(
                nn.Conv3d(feature_dim, 64, 1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(),
                nn.Linear(64, 8)  # 8 spatial positions
            )
    
    def forward(
        self,
        features: torch.Tensor,
        original_input: Optional[torch.Tensor] = None,
        masked_input: Optional[torch.Tensor] = None,
        rotation_labels: Optional[torch.Tensor] = None,
        context_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through pretext tasks.
        
        Args:
            features: Feature representations [B, C, D, H, W]
            original_input: Original input for inpainting target
            masked_input: Masked input for inpainting
            rotation_labels: Rotation labels for rotation task
            context_labels: Context labels for context prediction
            
        Returns:
            Dictionary with task losses and predictions
        """
        
        outputs = {}
        total_loss = 0.0
        
        # Inpainting task
        if 'inpainting' in self.task_weights and hasattr(self, 'inpainting_head'):
            inpainted = self.inpainting_head(features)
            outputs['inpainting_prediction'] = inpainted
            
            if original_input is not None:
                # Resize to match if needed
                if inpainted.shape != original_input.shape:
                    target = F.interpolate(
                        original_input, size=inpainted.shape[2:], 
                        mode='trilinear', align_corners=False
                    )
                else:
                    target = original_input
                
                inpainting_loss = F.mse_loss(inpainted, target)
                outputs['inpainting_loss'] = inpainting_loss
                total_loss += self.task_weights['inpainting'] * inpainting_loss
        
        # Rotation prediction task
        if 'rotation' in self.task_weights and hasattr(self, 'rotation_head'):
            rotation_pred = self.rotation_head(features)
            outputs['rotation_prediction'] = rotation_pred
            
            if rotation_labels is not None:
                rotation_loss = F.cross_entropy(rotation_pred, rotation_labels)
                outputs['rotation_loss'] = rotation_loss
                total_loss += self.task_weights['rotation'] * rotation_loss
        
        # Context prediction task
        if 'context_prediction' in self.task_weights and hasattr(self, 'context_head'):
            context_pred = self.context_head(features)
            outputs['context_prediction'] = context_pred
            
            if context_labels is not None:
                context_loss = F.cross_entropy(context_pred, context_labels)
                outputs['context_loss'] = context_loss
                total_loss += self.task_weights['context_prediction'] * context_loss
        
        outputs['total_pretext_loss'] = total_loss
        return outputs

class MomentumEncoder(nn.Module):
    """Momentum encoder for consistency regularization."""
    
    def __init__(self, encoder: nn.Module, momentum: float = 0.999):
        super().__init__()
        
        self.online_encoder = encoder
        self.momentum = momentum
        
        # Create momentum encoder (copy of online encoder)
        self.momentum_encoder = self._create_momentum_encoder(encoder)
        
    def _create_momentum_encoder(self, encoder: nn.Module) -> nn.Module:
        """Create momentum encoder as copy of online encoder."""
        
        # Deep copy the encoder
        momentum_encoder = type(encoder)(**encoder.__dict__)
        momentum_encoder.load_state_dict(encoder.state_dict())
        
        # Disable gradients
        for param in momentum_encoder.parameters():
            param.requires_grad = False
        
        return momentum_encoder
    
    @torch.no_grad()
    def update_momentum_encoder(self):
        """Update momentum encoder parameters."""
        
        for online_param, momentum_param in zip(
            self.online_encoder.parameters(),
            self.momentum_encoder.parameters()
        ):
            momentum_param.data = (
                momentum_param.data * self.momentum + 
                online_param.data * (1.0 - self.momentum)
            )
    
    def forward(
        self,
        x: torch.Tensor,
        use_momentum: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through encoder.
        
        Args:
            x: Input tensor
            use_momentum: Whether to use momentum encoder
            
        Returns:
            Encoded features
        """
        
        if use_momentum:
            with torch.no_grad():
                return self.momentum_encoder(x)
        else:
            return self.online_encoder(x)

class ConsistencyLoss(nn.Module):
    """Consistency loss between different augmentations."""
    
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        features1: torch.Tensor,
        features2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute consistency loss between feature pairs.
        
        Args:
            features1: Features from first augmentation [B, D]
            features2: Features from second augmentation [B, D]
            
        Returns:
            Consistency loss
        """
        
        # L2 normalize features
        features1 = F.normalize(features1, dim=-1)
        features2 = F.normalize(features2, dim=-1)
        
        # Compute cosine similarity
        similarity = torch.sum(features1 * features2, dim=-1)
        
        # Convert to loss (maximize similarity)
        loss = -similarity.mean()
        
        return loss

class BootstrapSSL(nn.Module):
    """Bootstrap Your Own Latent (BYOL) style SSL."""
    
    def __init__(
        self,
        feature_dim: int,
        projection_dim: int = 256,
        hidden_dim: int = 4096,
        momentum: float = 0.996
    ):
        super().__init__()
        
        self.momentum = momentum
        
        # Online network
        self.online_projector = ContrastiveProjector(
            feature_dim, hidden_dim, projection_dim
        )
        self.online_predictor = nn.Sequential(
            nn.Linear(projection_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim)
        )
        
        # Target network
        self.target_projector = ContrastiveProjector(
            feature_dim, hidden_dim, projection_dim
        )
        
        # Initialize target network
        for param_o, param_t in zip(
            self.online_projector.parameters(),
            self.target_projector.parameters()
        ):
            param_t.data.copy_(param_o.data)
            param_t.requires_grad = False
    
    @torch.no_grad()
    def update_target_network(self):
        """Update target network with momentum."""
        for param_o, param_t in zip(
            self.online_projector.parameters(),
            self.target_projector.parameters()
        ):
            param_t.data = param_t.data * self.momentum + param_o.data * (1.0 - self.momentum)
    
    def forward(
        self,
        view1_features: torch.Tensor,
        view2_features: torch.Tensor,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for BYOL-style SSL.
        
        Args:
            view1_features: Features from first view
            view2_features: Features from second view
            training: Training mode flag
            
        Returns:
            Dictionary with SSL loss
        """
        
        # Online network predictions
        online_proj1 = self.online_projector(view1_features)
        online_proj2 = self.online_projector(view2_features)
        
        online_pred1 = self.online_predictor(online_proj1)
        online_pred2 = self.online_predictor(online_proj2)
        
        # Target network projections
        with torch.no_grad():
            target_proj1 = self.target_projector(view1_features)
            target_proj2 = self.target_projector(view2_features)
        
        # Compute loss (symmetric)
        loss1 = F.mse_loss(F.normalize(online_pred1, dim=-1), F.normalize(target_proj2, dim=-1))
        loss2 = F.mse_loss(F.normalize(online_pred2, dim=-1), F.normalize(target_proj1, dim=-1))
        
        loss = (loss1 + loss2) / 2.0
        
        # Update target network
        if training:
            self.update_target_network()
        
        return {
            'loss': loss,
            'online_projections': (online_proj1, online_proj2),
            'target_projections': (target_proj1, target_proj2)
        }

# Utility functions for SSL
def create_ssl_module(
    module_type: str,
    feature_dim: int,
    **kwargs
) -> nn.Module:
    """Factory function for creating SSL modules."""
    
    modules = {
        'global_contrastive': GlobalContrastiveModule,
        'local_contrastive': LocalContrastiveModule,
        'pretext_tasks': PretextTaskModule,
        'momentum_encoder': MomentumEncoder,
        'bootstrap': BootstrapSSL
    }
    
    if module_type not in modules:
        available = list(modules.keys())
        raise ValueError(f"Unknown SSL module: {module_type}. Available: {available}")
    
    module_class = modules[module_type]
    return module_class(feature_dim=feature_dim, **kwargs)

def apply_ssl_augmentations(
    x: torch.Tensor,
    augmentation_types: List[str] = ['rotation', 'noise', 'masking']
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply SSL augmentations to create two views.
    
    Args:
        x: Input tensor [B, C, D, H, W]
        augmentation_types: List of augmentation types
        
    Returns:
        Two augmented views
    """
    
    def apply_augmentation(tensor: torch.Tensor) -> torch.Tensor:
        augmented = tensor.clone()
        
        for aug_type in augmentation_types:
            if aug_type == 'rotation':
                # Random 90-degree rotations
                if random.random() < 0.5:
                    k = random.randint(1, 3)
                    augmented = torch.rot90(augmented, k, dims=[-2, -1])
            
            elif aug_type == 'noise':
                # Gaussian noise
                if random.random() < 0.3:
                    noise = torch.randn_like(augmented) * 0.1
                    augmented = augmented + noise
            
            elif aug_type == 'masking':
                # Random masking
                if random.random() < 0.2:
                    mask_size = random.randint(8, 16)
                    B, C, D, H, W = augmented.shape
                    
                    for b in range(B):
                        d_start = random.randint(0, max(1, D - mask_size))
                        h_start = random.randint(0, max(1, H - mask_size))
                        w_start = random.randint(0, max(1, W - mask_size))
                        
                        augmented[b, :, 
                            d_start:d_start + mask_size,
                            h_start:h_start + mask_size,
                            w_start:w_start + mask_size
                        ] = 0.0
        
        return augmented
    
    view1 = apply_augmentation(x)
    view2 = apply_augmentation(x)
    
    return view1, view2
