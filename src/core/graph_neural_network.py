"""
Phase II: Resource-Aware Graph Neural Network for L-AMRG-SSL (Fully Dynamic Version)
Implements dynamic sparsification with k-NN graph construction - all dimensions auto-detected.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
import logging
import numpy as np

# Try importing torch_geometric, if not available, create dummy classes
try:
    from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
    from torch_geometric.data import Data, Batch
    from torch_geometric.utils import to_dense_batch, to_dense_adj
    TG_AVAILABLE = True
except ImportError:
    print("Warning: PyTorch Geometric not available, using dummy implementations")
    TG_AVAILABLE = False
    
    class GCNConv(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.linear = nn.Linear(in_channels, out_channels)
        def forward(self, x, edge_index):
            return self.linear(x)
    
    def global_mean_pool(x, batch):
        return x.mean(dim=0, keepdim=True)
    
    def global_max_pool(x, batch):
        return x.max(dim=0, keepdim=True)[0]

class GraphConstructor(nn.Module):
    """Constructs k-NN graphs from feature representations with adaptive sparsification."""
    
    def __init__(
        self,
        k_neighbors: int = 8,
        adaptive_k: bool = True,
        k_range: Tuple[int, int] = (4, 8),
        edge_pruning_ratio: float = 0.7,
        importance_threshold: float = 0.1
    ):
        super(GraphConstructor, self).__init__()
        
        self.k_neighbors = k_neighbors
        self.adaptive_k = adaptive_k
        self.k_range = k_range
        self.edge_pruning_ratio = edge_pruning_ratio
        self.importance_threshold = importance_threshold
        
        # Edge importance predictor - will be built dynamically
        self.edge_importance_net = None
        self._built = False
        
        self.logger = logging.getLogger(__name__)
    
    def _build_edge_predictor(self, device: torch.device):
        """Build edge importance predictor dynamically."""
        
        self.edge_importance_net = nn.Sequential(
            nn.Linear(2, 16),  # 2D edge features (similarity + spatial distance)
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        ).to(device)
        
        self._built = True
    
    def _compute_k_nearest_neighbors_simple(
        self, 
        features: torch.Tensor,
        k: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Simple k-NN implementation without sklearn."""
        
        batch_size, num_patches, feature_dim = features.shape
        device = features.device
        
        # Compute pairwise distances using feature similarity
        features_norm = F.normalize(features, p=2, dim=-1)
        similarity_matrix = torch.bmm(features_norm, features_norm.transpose(-1, -2))
        distances = 1.0 - similarity_matrix  # Convert similarity to distance
        
        # Find k nearest neighbors for each node
        _, topk_indices = torch.topk(distances, k + 1, dim=-1, largest=False)
        topk_indices = topk_indices[:, :, 1:]  # Remove self-connections
        
        # Create edge indices
        edge_indices = []
        edge_attrs = []
        
        for batch_idx in range(batch_size):
            for node_idx in range(num_patches):
                neighbors = topk_indices[batch_idx, node_idx]
                
                # Create edges from node to its neighbors
                sources = torch.full((k,), node_idx + batch_idx * num_patches, device=device)
                targets = neighbors + batch_idx * num_patches
                
                edges = torch.stack([sources, targets], dim=0)
                edge_indices.append(edges)
                
                # Simple edge attributes (just similarities)
                sims = similarity_matrix[batch_idx, node_idx, neighbors]
                dists = distances[batch_idx, node_idx, neighbors]
                attrs = torch.stack([sims, dists], dim=1)
                edge_attrs.append(attrs)
        
        full_edge_index = torch.cat(edge_indices, dim=1)
        edge_attr = torch.cat(edge_attrs, dim=0)
        
        return full_edge_index, edge_attr
    
    def forward(
        self, 
        features: torch.Tensor, 
        training: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Construct graph from feature maps.
        
        Args:
            features: Feature tensor [B, C, D, H, W]
            training: Whether in training mode
            
        Returns:
            node_features: Flattened node features [B*N, C]
            edge_index: Edge connectivity [2, E]  
            edge_attr: Edge attributes [E, 2]
        """
        
        batch_size, num_channels, D, H, W = features.shape
        num_patches = D * H * W
        
        # Reshape features to [B, N, C] where N = D*H*W
        node_features = features.reshape(batch_size, num_channels, -1).transpose(1, 2)
        
        # Adapt k based on patch density if enabled
        k = self.k_neighbors
        if self.adaptive_k:
            if num_patches < 64:
                k = max(self.k_range[0], k // 2)
            elif num_patches > 1024:
                k = min(self.k_range[1], k * 2)
        
        # Construct k-NN graph using simple method
        edge_index, edge_attr = self._compute_k_nearest_neighbors_simple(node_features, k)
        
        # Prune edges during training
        if training and edge_index.size(1) > 0:
            # Build edge predictor if needed
            if not self._built:
                self._build_edge_predictor(features.device)
            
            edge_importance = self.edge_importance_net(edge_attr).squeeze(-1)
            num_edges_to_keep = max(1, int(len(edge_importance) * (1 - self.edge_pruning_ratio)))
            if num_edges_to_keep < len(edge_importance):
                _, top_indices = torch.topk(edge_importance, num_edges_to_keep)
                edge_index = edge_index[:, top_indices]
                edge_attr = edge_attr[top_indices]
        
        # Flatten node features for PyTorch Geometric
        node_features_flat = node_features.reshape(-1, num_channels)
        
        return node_features_flat, edge_index, edge_attr

class SparseGraphConvolution(nn.Module):
    """Memory-efficient graph convolution layer."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        residual: bool = True
    ):
        super(SparseGraphConvolution, self).__init__()
        
        self.num_layers = num_layers
        self.residual = residual and in_channels == out_channels
        
        # Graph convolution layers
        self.conv_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        for i in range(num_layers):
            input_dim = in_channels if i == 0 else out_channels
            self.conv_layers.append(GCNConv(input_dim, out_channels))
            self.batch_norms.append(nn.BatchNorm1d(out_channels))
            self.dropouts.append(nn.Dropout(dropout))
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Graph convolution forward pass."""
        
        input_x = x
        
        for i, (conv, bn, dropout) in enumerate(zip(self.conv_layers, self.batch_norms, self.dropouts)):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = dropout(x)
        
        # Residual connection if dimensions match
        if self.residual and input_x.size(-1) == x.size(-1):
            x = x + input_x
        
        return x

class ResourceAwareGNN(nn.Module):
    """Resource-Aware Graph Neural Network implementing Phase II of L-AMRG-SSL - FULLY DYNAMIC."""
    
    def __init__(
        self,
        config: Optional[Dict] = None,
        feature_dim: int = 128,
        num_classes: int = 4
    ):
        super(ResourceAwareGNN, self).__init__()
        
        # Default configuration
        default_config = {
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
        }
        
        self.config = config if config is not None else default_config
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        self.logger = logging.getLogger(__name__)
        
        # Graph constructor
        self.graph_constructor = GraphConstructor(
            k_neighbors=self.config['k_neighbors'],
            adaptive_k=self.config['adaptive_k'],
            k_range=self.config['k_range'],
            edge_pruning_ratio=self.config['edge_pruning_ratio'],
            importance_threshold=self.config['importance_threshold']
        )
        
        # Feature projection - WILL BE BUILT DYNAMICALLY
        self.feature_projection = None
        
        # Graph convolution - WILL BE BUILT DYNAMICALLY
        self.graph_conv = None
        
        # Graph pooling - WILL BE BUILT DYNAMICALLY
        self.graph_pooling = None
        
        # Output projection - WILL BE BUILT DYNAMICALLY
        self.output_projection = None
        
        self._layers_built = False
        
        # Enable sparse mode by default
        self.sparse_mode = True
        self.memory_efficient_mode = True
        
        self.logger.info(f"ResourceAwareGNN initialized with {self.config['k_neighbors']}-NN graphs")
        self.logger.info("Dynamic layers will be built on first forward pass")
    
    def _build_dynamic_layers(self, input_channels: int, device: torch.device):
        """Build all layers dynamically based on actual input dimensions."""
        
        print(f"🔧 Building GNN layers: input_channels={input_channels}")
        
        hidden_dim = self.config['hidden_dim']
        
        # Feature projection
        self.feature_projection = nn.Linear(input_channels, hidden_dim).to(device)
        
        # Graph convolution
        self.graph_conv = SparseGraphConvolution(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            num_layers=self.config['num_graph_layers'],
            dropout=0.1
        ).to(device)
        
        # Graph pooling
        self.graph_pooling = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # mean + max pooling
            nn.ReLU(),
            nn.Dropout(0.2)
        ).to(device)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, hidden_dim).to(device)
        
        self._layers_built = True
        self.logger.info(f"Dynamic GNN layers built: {input_channels} -> {hidden_dim}")
    
    def forward(
        self,
        features: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through resource-aware GNN."""
        
        device = features.device
        
        # Construct graph if not provided
        if edge_index is None:
            node_features, edge_index, edge_attr = self.graph_constructor(features, training)
        else:
            node_features = features
            edge_attr = None
        
        # Build layers dynamically if needed
        if not self._layers_built:
            input_channels = node_features.size(-1)  # Last dimension is feature size
            self._build_dynamic_layers(input_channels, device)
        
        # Project features to hidden dimension
        node_features = self.feature_projection(node_features)
        
        # Create batch indices for global pooling
        if len(features.shape) == 5:  # [B, C, D, H, W]
            batch_size = features.size(0)
            nodes_per_batch = features.size(2) * features.size(3) * features.size(4)
            batch_indices = torch.arange(batch_size, device=device).repeat_interleave(nodes_per_batch)
        else:
            batch_indices = torch.zeros(node_features.size(0), dtype=torch.long, device=device)
        
        # Graph convolution
        if edge_index.size(1) > 0:
            updated_features = self.graph_conv(node_features, edge_index, batch_indices)
        else:
            updated_features = node_features  # Fallback if no edges
        
        # Global graph pooling
        mean_pooled = global_mean_pool(updated_features, batch_indices)
        max_pooled = global_max_pool(updated_features, batch_indices)
        
        # Combine pooled features
        global_features = torch.cat([mean_pooled, max_pooled], dim=-1)
        graph_features = self.graph_pooling(global_features)
        
        # Output projection
        output_features = self.output_projection(graph_features)
        
        return {
            'features': output_features,
            'node_features': updated_features,
            'global_features': global_features,
            'graph_loss': torch.tensor(0.0, device=device)
        }
    
    def get_feature_dim(self) -> int:
        """Get output feature dimension."""
        return self.config['hidden_dim']
    
    def enable_sparse_mode(self):
        """Enable sparse graph operations."""
        self.sparse_mode = True
        self.memory_efficient_mode = True
    
    def disable_sparse_mode(self):
        """Disable sparse mode."""
        self.sparse_mode = False
        self.memory_efficient_mode = False
    
    def get_graph_statistics(self, features: torch.Tensor) -> Dict[str, Any]:
        """Get statistics about constructed graphs."""
        
        with torch.no_grad():
            node_features, edge_index, edge_attr = self.graph_constructor(features, training=False)
            
            num_nodes = node_features.size(0)
            num_edges = edge_index.size(1)
            
            return {
                'num_nodes': num_nodes,
                'num_edges': num_edges,
                'average_degree': 2 * num_edges / max(num_nodes, 1),
                'graph_density': num_edges / max(num_nodes * (num_nodes - 1), 1),
                'memory_usage_mb': (node_features.numel() + edge_index.numel()) * 4 / (1024**2)
            }
