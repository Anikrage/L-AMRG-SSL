"""
Graph Neural Network Blocks for L-AMRG-SSL
Modular graph processing components for medical imaging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import math

# Try importing PyTorch Geometric components
try:
    from torch_geometric.nn import GCNConv, GATConv, SAGEConv, global_mean_pool, global_max_pool
    from torch_geometric.utils import to_dense_batch, degree
    TG_AVAILABLE = True
except ImportError:
    TG_AVAILABLE = False
    logging.warning("PyTorch Geometric not available. Using fallback implementations.")

class GraphConvolutionBlock(nn.Module):
    """Basic graph convolution block with normalization and activation."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        conv_type: str = "gcn",
        normalization: str = "batch",
        activation: str = "relu",
        dropout: float = 0.1,
        residual: bool = True
    ):
        super().__init__()
        
        self.residual = residual and (in_channels == out_channels)
        
        # Graph convolution layer
        if TG_AVAILABLE:
            if conv_type == "gcn":
                self.conv = GCNConv(in_channels, out_channels)
            elif conv_type == "gat":
                self.conv = GATConv(in_channels, out_channels, heads=8, concat=False)
            elif conv_type == "sage":
                self.conv = SAGEConv(in_channels, out_channels)
            else:
                raise ValueError(f"Unknown conv_type: {conv_type}")
        else:
            # Fallback: simple linear transformation
            self.conv = nn.Linear(in_channels, out_channels)
        
        # Normalization
        if normalization == "batch":
            self.norm = nn.BatchNorm1d(out_channels)
        elif normalization == "layer":
            self.norm = nn.LayerNorm(out_channels)
        elif normalization == "none":
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unknown normalization: {normalization}")
        
        # Activation
        if activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "swish":
            self.activation = nn.SiLU(inplace=True)
        elif activation == "none":
            self.activation = nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through graph convolution block.
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Edge connectivity [2, E]
            edge_weight: Optional edge weights [E]
            
        Returns:
            Updated node features [N, out_channels]
        """
        
        identity = x
        
        # Graph convolution
        if TG_AVAILABLE:
            if edge_weight is not None:
                x = self.conv(x, edge_index, edge_weight)
            else:
                x = self.conv(x, edge_index)
        else:
            # Fallback: simple linear transformation
            x = self.conv(x)
        
        # Normalization
        x = self.norm(x)
        
        # Activation
        x = self.activation(x)
        
        # Residual connection
        if self.residual:
            x = x + identity
        
        # Dropout
        x = self.dropout(x)
        
        return x

class MessagePassingBlock(nn.Module):
    """Custom message passing block for medical imaging graphs."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: Optional[int] = None,
        num_message_steps: int = 2,
        aggregation: str = "mean"
    ):
        super().__init__()
        
        if hidden_channels is None:
            hidden_channels = max(in_channels, out_channels)
        
        self.num_message_steps = num_message_steps
        self.aggregation = aggregation
        
        # Message functions
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels)
        )
        
        # Update functions
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_channels + in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, out_channels)
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(out_channels)
    
    def message(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        """Compute messages between connected nodes."""
        # x_i: target nodes, x_j: source nodes
        edge_features = torch.cat([x_i, x_j], dim=-1)
        return self.message_mlp(edge_features)
    
    def aggregate(self, messages: torch.Tensor, node_idx: torch.Tensor) -> torch.Tensor:
        """Aggregate messages for each node."""
        
        if self.aggregation == "mean":
            return torch.scatter_mean(messages, node_idx, dim=0)
        elif self.aggregation == "sum":
            return torch.scatter_add(messages, node_idx, dim=0)
        elif self.aggregation == "max":
            return torch.scatter_max(messages, node_idx, dim=0)[0]
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through message passing block.
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Edge connectivity [2, E]
            
        Returns:
            Updated node features [N, out_channels]
        """
        
        for step in range(self.num_message_steps):
            # Get source and target nodes
            row, col = edge_index
            x_i = x[row]  # Target nodes
            x_j = x[col]  # Source nodes
            
            # Compute messages
            messages = self.message(x_i, x_j)
            
            # Aggregate messages
            aggregated = self.aggregate(messages, row)
            
            # Update node features
            x_updated = self.update_mlp(torch.cat([x, aggregated], dim=-1))
            x = self.norm(x_updated)
        
        return x

class GraphAttentionBlock(nn.Module):
    """Graph attention block with multi-head attention."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        edge_dim: Optional[int] = None
    ):
        super().__init__()
        
        self.num_heads = num_heads
        self.out_channels = out_channels
        self.head_dim = out_channels // num_heads
        
        assert out_channels % num_heads == 0, "out_channels must be divisible by num_heads"
        
        # Linear transformations
        self.q_proj = nn.Linear(in_channels, out_channels)
        self.k_proj = nn.Linear(in_channels, out_channels)
        self.v_proj = nn.Linear(in_channels, out_channels)
        
        # Edge features projection
        if edge_dim is not None:
            self.edge_proj = nn.Linear(edge_dim, out_channels)
        else:
            self.edge_proj = None
        
        # Output projection
        self.out_proj = nn.Linear(out_channels, out_channels)
        
        # Normalization and dropout
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters."""
        for module in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through graph attention block.
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Edge connectivity [2, E]  
            edge_attr: Optional edge attributes [E, edge_dim]
            batch: Batch indices for nodes
            
        Returns:
            Updated node features [N, out_channels]
        """
        
        N = x.size(0)
        
        # Linear transformations
        q = self.q_proj(x)  # [N, out_channels]
        k = self.k_proj(x)  # [N, out_channels]
        v = self.v_proj(x)  # [N, out_channels]
        
        # Reshape for multi-head attention
        q = q.view(N, self.num_heads, self.head_dim)  # [N, num_heads, head_dim]
        k = k.view(N, self.num_heads, self.head_dim)
        v = v.view(N, self.num_heads, self.head_dim)
        
        # Compute attention scores
        row, col = edge_index
        
        # Get queries and keys for connected nodes
        q_i = q[row]  # [E, num_heads, head_dim]
        k_j = k[col]  # [E, num_heads, head_dim]
        v_j = v[col]  # [E, num_heads, head_dim]
        
        # Attention scores
        attn_scores = (q_i * k_j).sum(dim=-1) / math.sqrt(self.head_dim)  # [E, num_heads]
        
        # Add edge features if available
        if edge_attr is not None and self.edge_proj is not None:
            edge_features = self.edge_proj(edge_attr)  # [E, out_channels]
            edge_features = edge_features.view(-1, self.num_heads, self.head_dim)
            attn_scores = attn_scores + (q_i * edge_features).sum(dim=-1) / math.sqrt(self.head_dim)
        
        # Apply softmax attention
        attn_weights = torch.zeros_like(attn_scores)
        for head in range(self.num_heads):
            attn_weights[:, head] = torch.scatter_softmax(attn_scores[:, head], row, dim=0)
        
        # Apply attention to values
        attn_weights = attn_weights.unsqueeze(-1)  # [E, num_heads, 1]
        attn_output = attn_weights * v_j  # [E, num_heads, head_dim]
        
        # Aggregate by summing over edges for each node
        out = torch.zeros(N, self.num_heads, self.head_dim, device=x.device, dtype=x.dtype)
        out.scatter_add_(0, row.unsqueeze(-1).unsqueeze(-1).expand(-1, self.num_heads, self.head_dim), attn_output)
        
        # Reshape and project
        out = out.view(N, self.out_channels)  # [N, out_channels]
        out = self.out_proj(out)
        
        # Residual connection and normalization
        if x.size(-1) == out.size(-1):
            out = self.norm(out + x)
        else:
            out = self.norm(out)
        
        # Dropout
        out = self.dropout(out)
        
        return out

class GraphPoolingBlock(nn.Module):
    """Graph pooling block for hierarchical graph processing."""
    
    def __init__(
        self,
        in_channels: int,
        pooling_ratio: float = 0.5,
        pooling_type: str = "topk"
    ):
        super().__init__()
        
        self.pooling_ratio = pooling_ratio
        self.pooling_type = pooling_type
        
        if pooling_type == "topk":
            self.score_layer = nn.Linear(in_channels, 1)
        elif pooling_type == "attention":
            self.attention = nn.MultiheadAttention(in_channels, num_heads=8, batch_first=True)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through graph pooling block.
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Edge connectivity [2, E]
            batch: Batch indices
            
        Returns:
            Pooled node features, new edge indices, new batch indices
        """
        
        if self.pooling_type == "topk":
            # Compute node scores
            scores = self.score_layer(x).squeeze(-1)  # [N]
            
            # Select top-k nodes
            num_nodes = int(self.pooling_ratio * x.size(0))
            _, top_indices = torch.topk(scores, num_nodes, sorted=False)
            
            # Pool nodes
            x_pooled = x[top_indices]
            
            # Update edge indices (simplified - in practice would need proper edge pooling)
            # This is a placeholder implementation
            edge_index_pooled = edge_index  # TODO: Implement proper edge pooling
            batch_pooled = batch[top_indices] if batch is not None else None
            
        elif self.pooling_type == "attention":
            # Attention-based pooling
            x_attended, _ = self.attention(x.unsqueeze(0), x.unsqueeze(0), x.unsqueeze(0))
            x_pooled = x_attended.squeeze(0)
            edge_index_pooled = edge_index
            batch_pooled = batch
        
        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")
        
        return x_pooled, edge_index_pooled, batch_pooled

class SparseGraphBlock(nn.Module):
    """Sparse graph processing block for memory efficiency."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        sparsity_ratio: float = 0.7,
        importance_threshold: float = 0.1
    ):
        super().__init__()
        
        self.sparsity_ratio = sparsity_ratio
        self.importance_threshold = importance_threshold
        
        # Core graph convolution
        self.conv = GraphConvolutionBlock(in_channels, out_channels)
        
        # Edge importance predictor
        self.edge_importance = nn.Sequential(
            nn.Linear(2 * in_channels, in_channels),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels, 1),
            nn.Sigmoid()
        )
        
    def _prune_edges(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prune less important edges based on learned importance."""
        
        row, col = edge_index
        
        # Compute edge features
        edge_features = torch.cat([x[row], x[col]], dim=-1)
        
        # Predict edge importance
        importance = self.edge_importance(edge_features).squeeze(-1)
        
        # Select important edges
        important_mask = importance > self.importance_threshold
        num_keep = max(1, int((1 - self.sparsity_ratio) * edge_index.size(1)))
        
        if important_mask.sum() > num_keep:
            # If too many important edges, select top-k
            _, top_indices = torch.topk(importance, num_keep, sorted=False)
            selected_edges = edge_index[:, top_indices]
        else:
            # Keep all important edges
            selected_edges = edge_index[:, important_mask]
        
        return selected_edges, importance
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through sparse graph block.
        
        Args:
            x: Node features [N, in_channels]
            edge_index: Edge connectivity [2, E]
            
        Returns:
            Dict with updated features and sparsification info
        """
        
        # Prune edges
        pruned_edge_index, edge_importance = self._prune_edges(x, edge_index)
        
        # Apply graph convolution on pruned graph
        x_updated = self.conv(x, pruned_edge_index)
        
        return {
            'features': x_updated,
            'pruned_edge_index': pruned_edge_index,
            'edge_importance': edge_importance,
            'sparsity_achieved': 1.0 - (pruned_edge_index.size(1) / edge_index.size(1))
        }

class MultiScaleGraphBlock(nn.Module):
    """Multi-scale graph processing for different resolution levels."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scales: List[int] = [1, 2, 4]
    ):
        super().__init__()
        
        self.scales = scales
        
        # Multi-scale convolutions
        self.scale_convs = nn.ModuleList([
            GraphConvolutionBlock(in_channels, out_channels // len(scales))
            for _ in scales
        ])
        
        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, out_channels)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Multi-scale graph processing."""
        
        scale_features = []
        
        for scale, conv in zip(self.scales, self.scale_convs):
            if scale == 1:
                # Original scale
                scale_feat = conv(x, edge_index)
            else:
                # TODO: Implement proper multi-scale edge sampling
                # For now, use same edges (placeholder)
                scale_feat = conv(x, edge_index)
            
            scale_features.append(scale_feat)
        
        # Concatenate multi-scale features
        combined_features = torch.cat(scale_features, dim=-1)
        
        # Fusion
        fused_features = self.fusion(combined_features)
        
        return fused_features

# Utility functions
def create_graph_block(
    block_type: str,
    in_channels: int,
    out_channels: int,
    **kwargs
) -> nn.Module:
    """Factory function for creating graph blocks."""
    
    blocks = {
        'conv': GraphConvolutionBlock,
        'message_passing': MessagePassingBlock,
        'attention': GraphAttentionBlock,
        'pooling': GraphPoolingBlock,
        'sparse': SparseGraphBlock,
        'multiscale': MultiScaleGraphBlock
    }
    
    if block_type not in blocks:
        available = list(blocks.keys())
        raise ValueError(f"Unknown block type: {block_type}. Available: {available}")
    
    block_class = blocks[block_type]
    return block_class(in_channels=in_channels, out_channels=out_channels, **kwargs)
