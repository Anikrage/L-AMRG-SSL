"""
Graph Construction Utilities for L-AMRG-SSL
Efficient graph building from medical imaging features.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from abc import ABC, abstractmethod
import math

# Optional dependencies
try:
    from sklearn.neighbors import NearestNeighbors, RadiusNeighborsTransformer
    from sklearn.metrics.pairwise import pairwise_distances
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not available. Some graph construction features will be limited.")

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False

class GraphBuilder(ABC):
    """Abstract base class for graph builders."""
    
    def __init__(
        self,
        feature_dim: int,
        edge_feature_dim: Optional[int] = None,
        max_edges: Optional[int] = None
    ):
        self.feature_dim = feature_dim
        self.edge_feature_dim = edge_feature_dim or 2  # Distance + similarity
        self.max_edges = max_edges
        self.logger = logging.getLogger(__name__)
    
    @abstractmethod
    def build_graph(
        self,
        node_features: torch.Tensor,
        spatial_coords: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Build graph from node features."""
        pass
    
    def compute_edge_features(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        spatial_coords: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute edge features for graph edges.
        
        Args:
            node_features: Node features [N, feature_dim]
            edge_index: Edge connectivity [2, E]
            spatial_coords: Spatial coordinates [N, 3]
            
        Returns:
            Edge features [E, edge_feature_dim]
        """
        
        source_nodes, target_nodes = edge_index
        
        # Node features for source and target
        source_features = node_features[source_nodes]  # [E, feature_dim]
        target_features = node_features[target_nodes]  # [E, feature_dim]
        
        # Feature similarity (cosine similarity)
        source_norm = torch.nn.functional.normalize(source_features, dim=1)
        target_norm = torch.nn.functional.normalize(target_features, dim=1)
        feature_similarity = (source_norm * target_norm).sum(dim=1)  # [E]
        
        edge_features = [feature_similarity.unsqueeze(1)]
        
        # Spatial distance if coordinates provided
        if spatial_coords is not None:
            source_coords = spatial_coords[source_nodes]  # [E, 3]
            target_coords = spatial_coords[target_nodes]  # [E, 3]
            spatial_distance = torch.norm(source_coords - target_coords, dim=1)  # [E]
            edge_features.append(spatial_distance.unsqueeze(1))
        else:
            # Use feature distance as proxy
            feature_distance = torch.norm(source_features - target_features, dim=1)  # [E]
            edge_features.append(feature_distance.unsqueeze(1))
        
        # Concatenate all edge features
        edge_features = torch.cat(edge_features, dim=1)
        
        return edge_features

class KNNGraphBuilder(GraphBuilder):
    """K-nearest neighbors graph builder."""
    
    def __init__(
        self,
        k: int = 8,
        feature_dim: int = 256,
        adaptive_k: bool = False,
        k_range: Tuple[int, int] = (4, 12),
        **kwargs
    ):
        super().__init__(feature_dim, **kwargs)
        
        self.k = k
        self.adaptive_k = adaptive_k
        self.k_range = k_range
    
    def build_graph(
        self,
        node_features: torch.Tensor,
        spatial_coords: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Build k-NN graph from node features.
        
        Args:
            node_features: Node features [N, feature_dim]
            spatial_coords: Spatial coordinates [N, 3]
            
        Returns:
            Dictionary with graph components
        """
        
        num_nodes = node_features.size(0)
        device = node_features.device
        
        # Adaptive k based on number of nodes
        k = self.k
        if self.adaptive_k:
            if num_nodes < 100:
                k = max(self.k_range[0], k // 2)
            elif num_nodes > 1000:
                k = min(self.k_range[1], k * 2)
        
        k = min(k, num_nodes - 1)  # Ensure k < num_nodes
        
        if SKLEARN_AVAILABLE and node_features.size(0) > 100:
            # Use sklearn for large graphs
            edge_index = self._build_knn_sklearn(node_features, k)
        else:
            # Use PyTorch for smaller graphs
            edge_index = self._build_knn_torch(node_features, k)
        
        # Compute edge features
        edge_features = self.compute_edge_features(node_features, edge_index, spatial_coords)
        
        # Limit number of edges if specified
        if self.max_edges and edge_index.size(1) > self.max_edges:
            edge_index, edge_features = self._prune_edges(
                edge_index, edge_features, self.max_edges
            )
        
        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_features': edge_features,
            'num_nodes': num_nodes,
            'num_edges': edge_index.size(1),
            'k': k
        }
    
    def _build_knn_sklearn(self, node_features: torch.Tensor, k: int) -> torch.Tensor:
        """Build k-NN graph using sklearn."""
        
        features_np = node_features.cpu().numpy()
        
        # Build k-NN graph
        nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='auto', metric='cosine')
        nbrs.fit(features_np)
        
        # Get k nearest neighbors (excluding self)
        _, indices = nbrs.kneighbors(features_np)
        indices = indices[:, 1:]  # Remove self-connections
        
        # Convert to edge index format
        source_nodes = np.repeat(np.arange(len(features_np)), k)
        target_nodes = indices.flatten()
        
        edge_index = torch.tensor(
            np.array([source_nodes, target_nodes]),
            dtype=torch.long,
            device=node_features.device
        )
        
        return edge_index
    
    def _build_knn_torch(self, node_features: torch.Tensor, k: int) -> torch.Tensor:
        """Build k-NN graph using PyTorch."""
        
        # Compute pairwise distances
        features_norm = torch.nn.functional.normalize(node_features, dim=1)
        similarity_matrix = torch.mm(features_norm, features_norm.t())
        
        # Get k nearest neighbors for each node
        _, topk_indices = torch.topk(similarity_matrix, k + 1, dim=1, largest=True)
        topk_indices = topk_indices[:, 1:]  # Remove self-connections
        
        # Convert to edge index format
        num_nodes = node_features.size(0)
        source_nodes = torch.arange(num_nodes, device=node_features.device).repeat_interleave(k)
        target_nodes = topk_indices.flatten()
        
        edge_index = torch.stack([source_nodes, target_nodes], dim=0)
        
        return edge_index
    
    def _prune_edges(
        self,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        max_edges: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prune edges based on edge feature importance."""
        
        # Use feature similarity as importance score
        importance_scores = edge_features[:, 0]  # First feature is similarity
        
        # Keep top edges
        _, top_indices = torch.topk(importance_scores, min(max_edges, len(importance_scores)))
        
        pruned_edge_index = edge_index[:, top_indices]
        pruned_edge_features = edge_features[top_indices]
        
        return pruned_edge_index, pruned_edge_features

class RadiusGraphBuilder(GraphBuilder):
    """Radius-based graph builder."""
    
    def __init__(
        self,
        radius: float = 0.5,
        feature_dim: int = 256,
        max_neighbors: int = 32,
        **kwargs
    ):
        super().__init__(feature_dim, **kwargs)
        
        self.radius = radius
        self.max_neighbors = max_neighbors
    
    def build_graph(
        self,
        node_features: torch.Tensor,
        spatial_coords: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Build radius graph from node features."""
        
        num_nodes = node_features.size(0)
        device = node_features.device
        
        # Compute pairwise distances
        if spatial_coords is not None:
            # Use spatial coordinates
            coords_expanded = spatial_coords.unsqueeze(1)  # [N, 1, 3]
            coords_transposed = spatial_coords.unsqueeze(0)  # [1, N, 3]
            distances = torch.norm(coords_expanded - coords_transposed, dim=2)  # [N, N]
        else:
            # Use feature distances
            features_expanded = node_features.unsqueeze(1)  # [N, 1, feature_dim]
            features_transposed = node_features.unsqueeze(0)  # [1, N, feature_dim]
            distances = torch.norm(features_expanded - features_transposed, dim=2)  # [N, N]
        
        # Find neighbors within radius
        neighbor_mask = (distances <= self.radius) & (distances > 0)  # Exclude self
        
        # Limit number of neighbors per node
        if self.max_neighbors:
            for i in range(num_nodes):
                node_neighbors = neighbor_mask[i].nonzero(as_tuple=True)[0]
                if len(node_neighbors) > self.max_neighbors:
                    # Keep closest neighbors
                    node_distances = distances[i, node_neighbors]
                    _, closest_indices = torch.topk(node_distances, self.max_neighbors, largest=False)
                    
                    # Reset mask for this node
                    neighbor_mask[i] = False
                    neighbor_mask[i, node_neighbors[closest_indices]] = True
        
        # Convert to edge index
        source_nodes, target_nodes = neighbor_mask.nonzero(as_tuple=True)
        edge_index = torch.stack([source_nodes, target_nodes], dim=0)
        
        # Compute edge features
        edge_features = self.compute_edge_features(node_features, edge_index, spatial_coords)
        
        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_features': edge_features,
            'num_nodes': num_nodes,
            'num_edges': edge_index.size(1),
            'radius': self.radius
        }

class SpatialGraphBuilder(GraphBuilder):
    """Spatial grid-based graph builder for medical images."""
    
    def __init__(
        self,
        connectivity: str = "face",  # "face", "edge", "vertex"
        feature_dim: int = 256,
        **kwargs
    ):
        super().__init__(feature_dim, **kwargs)
        
        self.connectivity = connectivity
        
        # Define connectivity patterns
        if connectivity == "face":
            # 6-connectivity (face neighbors)
            self.offsets = [
                (-1, 0, 0), (1, 0, 0),
                (0, -1, 0), (0, 1, 0),
                (0, 0, -1), (0, 0, 1)
            ]
        elif connectivity == "edge":
            # 18-connectivity (face + edge neighbors)
            self.offsets = [
                # Face neighbors
                (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),
                # Edge neighbors
                (-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0),
                (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1),
                (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1)
            ]
        elif connectivity == "vertex":
            # 26-connectivity (all neighbors)
            self.offsets = [
                (i, j, k) for i in [-1, 0, 1] for j in [-1, 0, 1] for k in [-1, 0, 1]
                if (i, j, k) != (0, 0, 0)
            ]
    
    def build_graph(
        self,
        node_features: torch.Tensor,
        spatial_shape: Tuple[int, int, int],
        spatial_coords: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Build spatial graph from 3D grid.
        
        Args:
            node_features: Node features [N, feature_dim] where N = D*H*W
            spatial_shape: Shape of 3D grid (D, H, W)
            spatial_coords: Spatial coordinates [N, 3]
            
        Returns:
            Dictionary with graph components
        """
        
        D, H, W = spatial_shape
        device = node_features.device
        
        # Build spatial connectivity
        edge_pairs = []
        
        for d in range(D):
            for h in range(H):
                for w in range(W):
                    node_idx = d * H * W + h * W + w
                    
                    # Check all neighbors
                    for dd, dh, dw in self.offsets:
                        nd, nh, nw = d + dd, h + dh, w + dw
                        
                        # Check bounds
                        if 0 <= nd < D and 0 <= nh < H and 0 <= nw < W:
                            neighbor_idx = nd * H * W + nh * W + nw
                            edge_pairs.append((node_idx, neighbor_idx))
        
        if len(edge_pairs) == 0:
            # Fallback: no edges
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        else:
            edge_index = torch.tensor(edge_pairs, device=device).t()
        
        # Compute edge features
        if edge_index.size(1) > 0:
            edge_features = self.compute_edge_features(node_features, edge_index, spatial_coords)
        else:
            edge_features = torch.zeros((0, self.edge_feature_dim), device=device)
        
        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_features': edge_features,
            'num_nodes': node_features.size(0),
            'num_edges': edge_index.size(1),
            'spatial_shape': spatial_shape,
            'connectivity': self.connectivity
        }

class FeatureGraphBuilder(GraphBuilder):
    """Graph builder based on feature similarity with adaptive thresholding."""
    
    def __init__(
        self,
        similarity_threshold: float = 0.5,
        feature_dim: int = 256,
        adaptive_threshold: bool = True,
        **kwargs
    ):
        super().__init__(feature_dim, **kwargs)
        
        self.similarity_threshold = similarity_threshold
        self.adaptive_threshold = adaptive_threshold
    
    def build_graph(
        self,
        node_features: torch.Tensor,
        spatial_coords: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Build graph based on feature similarity."""
        
        num_nodes = node_features.size(0)
        device = node_features.device
        
        # Compute pairwise similarities
        features_norm = torch.nn.functional.normalize(node_features, dim=1)
        similarity_matrix = torch.mm(features_norm, features_norm.t())
        
        # Adaptive thresholding
        threshold = self.similarity_threshold
        if self.adaptive_threshold:
            # Use percentile-based threshold
            similarities = similarity_matrix[torch.triu(torch.ones_like(similarity_matrix), diagonal=1) == 1]
            threshold = torch.quantile(similarities, 0.8)  # Top 20% similarities
        
        # Create edges based on similarity threshold
        similarity_mask = (similarity_matrix >= threshold) & (torch.eye(num_nodes, device=device) == 0)
        source_nodes, target_nodes = similarity_mask.nonzero(as_tuple=True)
        edge_index = torch.stack([source_nodes, target_nodes], dim=0)
        
        # Compute edge features
        edge_features = self.compute_edge_features(node_features, edge_index, spatial_coords)
        
        # Limit edges if specified
        if self.max_edges and edge_index.size(1) > self.max_edges:
            # Keep edges with highest similarities
            edge_similarities = edge_features[:, 0]  # First feature is similarity
            _, top_indices = torch.topk(edge_similarities, self.max_edges)
            edge_index = edge_index[:, top_indices]
            edge_features = edge_features[top_indices]
        
        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_features': edge_features,
            'num_nodes': num_nodes,
            'num_edges': edge_index.size(1),
            'threshold': threshold.item() if torch.is_tensor(threshold) else threshold
        }

# Utility functions
def build_knn_graph(
    node_features: torch.Tensor,
    k: int = 8,
    spatial_coords: Optional[torch.Tensor] = None
) -> Dict[str, torch.Tensor]:
    """Build k-NN graph (convenience function)."""
    
    builder = KNNGraphBuilder(k=k, feature_dim=node_features.size(1))
    return builder.build_graph(node_features, spatial_coords)

def build_spatial_graph(
    node_features: torch.Tensor,
    spatial_shape: Tuple[int, int, int],
    connectivity: str = "face"
) -> Dict[str, torch.Tensor]:
    """Build spatial graph (convenience function)."""
    
    builder = SpatialGraphBuilder(connectivity=connectivity, feature_dim=node_features.size(1))
    return builder.build_graph(node_features, spatial_shape)

def compute_edge_features(
    node_features: torch.Tensor,
    edge_index: torch.Tensor,
    feature_types: List[str] = ["similarity", "distance"]
) -> torch.Tensor:
    """Compute edge features between connected nodes."""
    
    source_nodes, target_nodes = edge_index
    source_features = node_features[source_nodes]
    target_features = node_features[target_nodes]
    
    edge_features = []
    
    if "similarity" in feature_types:
        # Cosine similarity
        source_norm = torch.nn.functional.normalize(source_features, dim=1)
        target_norm = torch.nn.functional.normalize(target_features, dim=1)
        similarity = (source_norm * target_norm).sum(dim=1, keepdim=True)
        edge_features.append(similarity)
    
    if "distance" in feature_types:
        # Euclidean distance
        distance = torch.norm(source_features - target_features, dim=1, keepdim=True)
        edge_features.append(distance)
    
    if "difference" in feature_types:
        # Feature difference magnitude
        diff_magnitude = torch.abs(source_features - target_features).sum(dim=1, keepdim=True)
        edge_features.append(diff_magnitude)
    
    return torch.cat(edge_features, dim=1)

def prune_graph_edges(
    edge_index: torch.Tensor,
    edge_features: torch.Tensor,
    pruning_ratio: float = 0.3,
    importance_metric: str = "similarity"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Prune graph edges based on importance.
    
    Args:
        edge_index: Edge connectivity [2, E]
        edge_features: Edge features [E, F]
        pruning_ratio: Fraction of edges to remove
        importance_metric: Metric for edge importance
        
    Returns:
        Pruned edge index and features
    """
    
    num_edges = edge_index.size(1)
    num_keep = int(num_edges * (1 - pruning_ratio))
    
    if importance_metric == "similarity":
        # Keep edges with highest similarity
        importance_scores = edge_features[:, 0]  # Assuming first feature is similarity
        _, keep_indices = torch.topk(importance_scores, num_keep, largest=True)
    elif importance_metric == "distance":
        # Keep edges with smallest distance
        importance_scores = edge_features[:, -1]  # Assuming last feature is distance
        _, keep_indices = torch.topk(importance_scores, num_keep, largest=False)
    else:
        # Random pruning
        keep_indices = torch.randperm(num_edges)[:num_keep]
    
    pruned_edge_index = edge_index[:, keep_indices]
    pruned_edge_features = edge_features[keep_indices]
    
    return pruned_edge_index, pruned_edge_features

def analyze_graph_properties(graph_data: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Analyze graph properties and statistics."""
    
    edge_index = graph_data['edge_index']
    num_nodes = graph_data['num_nodes']
    num_edges = edge_index.size(1)
    
    # Basic statistics
    stats = {
        'num_nodes': num_nodes,
        'num_edges': num_edges,
        'density': num_edges / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0
    }
    
    # Degree statistics
    if num_edges > 0:
        # In-degree and out-degree
        source_nodes, target_nodes = edge_index
        degrees = torch.bincount(torch.cat([source_nodes, target_nodes]), minlength=num_nodes)
        
        stats.update({
            'avg_degree': degrees.float().mean().item(),
            'max_degree': degrees.max().item(),
            'min_degree': degrees.min().item(),
            'degree_std': degrees.float().std().item()
        })
    
    # Edge feature statistics
    if 'edge_features' in graph_data:
        edge_features = graph_data['edge_features']
        stats.update({
            'avg_edge_similarity': edge_features[:, 0].mean().item() if edge_features.size(1) > 0 else 0,
            'avg_edge_distance': edge_features[:, -1].mean().item() if edge_features.size(1) > 1 else 0
        })
    
    return stats

def convert_to_networkx(graph_data: Dict[str, torch.Tensor]) -> 'nx.Graph':
    """Convert PyTorch graph to NetworkX format."""
    
    if not NETWORKX_AVAILABLE:
        raise ImportError("NetworkX not available")
    
    edge_index = graph_data['edge_index'].cpu().numpy()
    G = nx.Graph()
    
    # Add nodes
    G.add_nodes_from(range(graph_data['num_nodes']))
    
    # Add edges
    edges = [(edge_index[0, i], edge_index[1, i]) for i in range(edge_index.shape[1])]
    G.add_edges_from(edges)
    
    # Add edge attributes if available
    if 'edge_features' in graph_data:
        edge_features = graph_data['edge_features'].cpu().numpy()
        for i, (u, v) in enumerate(edges):
            G[u][v]['similarity'] = edge_features[i, 0]
            if edge_features.shape[1] > 1:
                G[u][v]['distance'] = edge_features[i, 1]
    
    return G
