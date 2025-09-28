"""
Visualization Utilities for L-AMRG-SSL
Medical imaging visualization, graph plotting, and training monitoring.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
import warnings

# Optional dependencies
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    warnings.warn("Plotly not available. Interactive visualizations will be limited.")

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False

# Configure matplotlib and seaborn
plt.style.use('default')
sns.set_palette("husl")

class MRIVisualizer:
    """Visualizer for MRI data and medical images."""
    
    def __init__(self, figsize: Tuple[int, int] = (15, 10)):
        self.figsize = figsize
        self.logger = logging.getLogger(__name__)
    
    def plot_mri_slices(
        self,
        volume: Union[np.ndarray, torch.Tensor],
        num_slices: int = 9,
        axis: int = 2,
        title: str = "MRI Slices",
        save_path: Optional[str] = None,
        show_colorbar: bool = True
    ) -> plt.Figure:
        """
        Plot MRI slices from a 3D volume.
        
        Args:
            volume: 3D MRI volume [D, H, W] or [C, D, H, W]
            num_slices: Number of slices to display
            axis: Axis along which to slice (0, 1, or 2)
            title: Plot title
            save_path: Optional path to save the figure
            show_colorbar: Whether to show colorbar
            
        Returns:
            Matplotlib figure
        """
        
        # Convert to numpy if needed
        if torch.is_tensor(volume):
            volume = volume.cpu().numpy()
        
        # Handle multi-channel volumes
        if volume.ndim == 4:
            volume = volume[0]  # Take first channel
        
        # Calculate slice indices
        slice_dim = volume.shape[axis]
        slice_indices = np.linspace(0, slice_dim - 1, num_slices, dtype=int)
        
        # Create subplot grid
        rows = int(np.ceil(np.sqrt(num_slices)))
        cols = int(np.ceil(num_slices / rows))
        
        fig, axes = plt.subplots(rows, cols, figsize=self.figsize)
        if num_slices == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        # Plot slices
        for i, slice_idx in enumerate(slice_indices):
            if axis == 0:
                slice_data = volume[slice_idx, :, :]
            elif axis == 1:
                slice_data = volume[:, slice_idx, :]
            else:
                slice_data = volume[:, :, slice_idx]
            
            im = axes[i].imshow(slice_data, cmap='gray', aspect='auto')
            axes[i].set_title(f'Slice {slice_idx}')
            axes[i].axis('off')
            
            if show_colorbar and i == 0:
                plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        
        # Hide unused subplots
        for i in range(num_slices, len(axes)):
            axes[i].set_visible(False)
        
        fig.suptitle(title, fontsize=16, y=0.95)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved MRI visualization to {save_path}")
        
        return fig
    
    def plot_multi_modal_mri(
        self,
        volumes: Dict[str, np.ndarray],
        slice_idx: int = None,
        axis: int = 2,
        title: str = "Multi-modal MRI",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot multiple MRI modalities side by side.
        
        Args:
            volumes: Dictionary of modality names and volumes
            slice_idx: Specific slice index (middle slice if None)
            axis: Axis along which to slice
            title: Plot title
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        
        num_modalities = len(volumes)
        fig, axes = plt.subplots(1, num_modalities, figsize=(4 * num_modalities, 4))
        
        if num_modalities == 1:
            axes = [axes]
        
        for i, (modality, volume) in enumerate(volumes.items()):
            # Convert to numpy if needed
            if torch.is_tensor(volume):
                volume = volume.cpu().numpy()
            
            # Handle multi-channel volumes
            if volume.ndim == 4:
                volume = volume[0]
            
            # Get slice
            if slice_idx is None:
                slice_idx = volume.shape[axis] // 2
            
            if axis == 0:
                slice_data = volume[slice_idx, :, :]
            elif axis == 1:
                slice_data = volume[:, slice_idx, :]
            else:
                slice_data = volume[:, :, slice_idx]
            
            # Plot
            im = axes[i].imshow(slice_data, cmap='gray', aspect='auto')
            axes[i].set_title(f'{modality.upper()}')
            axes[i].axis('off')
            
            # Add colorbar
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        
        fig.suptitle(f'{title} - Slice {slice_idx}', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_mri_with_overlay(
        self,
        base_volume: np.ndarray,
        overlay_volume: Optional[np.ndarray] = None,
        slice_idx: int = None,
        axis: int = 2,
        overlay_alpha: float = 0.5,
        overlay_colormap: str = 'jet',
        title: str = "MRI with Overlay",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot MRI with optional overlay (e.g., segmentation, attention maps).
        
        Args:
            base_volume: Base MRI volume [D, H, W]
            overlay_volume: Overlay volume [D, H, W] (e.g., segmentation mask)
            slice_idx: Specific slice index
            axis: Axis along which to slice
            overlay_alpha: Transparency of overlay
            overlay_colormap: Colormap for overlay
            title: Plot title
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        
        # Convert to numpy if needed
        if torch.is_tensor(base_volume):
            base_volume = base_volume.cpu().numpy()
        if overlay_volume is not None and torch.is_tensor(overlay_volume):
            overlay_volume = overlay_volume.cpu().numpy()
        
        # Handle multi-channel volumes
        if base_volume.ndim == 4:
            base_volume = base_volume[0]
        if overlay_volume is not None and overlay_volume.ndim == 4:
            overlay_volume = overlay_volume[0]
        
        # Get slice
        if slice_idx is None:
            slice_idx = base_volume.shape[axis] // 2
        
        if axis == 0:
            base_slice = base_volume[slice_idx, :, :]
            overlay_slice = overlay_volume[slice_idx, :, :] if overlay_volume is not None else None
        elif axis == 1:
            base_slice = base_volume[:, slice_idx, :]
            overlay_slice = overlay_volume[:, slice_idx, :] if overlay_volume is not None else None
        else:
            base_slice = base_volume[:, :, slice_idx]
            overlay_slice = overlay_volume[:, :, slice_idx] if overlay_volume is not None else None
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        
        # Plot base image
        ax.imshow(base_slice, cmap='gray', aspect='auto')
        
        # Plot overlay if provided
        if overlay_slice is not None:
            # Mask zero values for transparency
            overlay_masked = np.ma.masked_where(overlay_slice == 0, overlay_slice)
            im = ax.imshow(overlay_masked, cmap=overlay_colormap, alpha=overlay_alpha, aspect='auto')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        ax.set_title(f'{title} - Slice {slice_idx}')
        ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_interactive_volume(
        self,
        volume: np.ndarray,
        title: str = "Interactive MRI Volume"
    ):
        """Create interactive 3D volume visualization using Plotly."""
        
        if not PLOTLY_AVAILABLE:
            self.logger.warning("Plotly not available. Cannot create interactive visualization.")
            return None
        
        # Convert to numpy if needed
        if torch.is_tensor(volume):
            volume = volume.cpu().numpy()
        
        # Handle multi-channel volumes
        if volume.ndim == 4:
            volume = volume[0]
        
        # Create 3D coordinates
        D, H, W = volume.shape
        x, y, z = np.meshgrid(np.arange(W), np.arange(H), np.arange(D))
        
        # Flatten arrays
        x_flat = x.flatten()
        y_flat = y.flatten()
        z_flat = z.flatten()
        values_flat = volume.flatten()
        
        # Filter non-zero values for visualization
        mask = values_flat > np.percentile(values_flat, 90)
        
        # Create 3D scatter plot
        fig = go.Figure(data=go.Scatter3d(
            x=x_flat[mask],
            y=y_flat[mask],
            z=z_flat[mask],
            mode='markers',
            marker=dict(
                size=2,
                color=values_flat[mask],
                colorscale='Gray',
                opacity=0.6
            )
        ))
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='Width',
                yaxis_title='Height',
                zaxis_title='Depth'
            )
        )
        
        return fig

class GraphVisualizer:
    """Visualizer for graph neural networks and graph structures."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        self.logger = logging.getLogger(__name__)
    
    def plot_graph_network(
        self,
        edge_index: torch.Tensor,
        node_features: Optional[torch.Tensor] = None,
        node_labels: Optional[torch.Tensor] = None,
        edge_weights: Optional[torch.Tensor] = None,
        layout: str = "spring",
        title: str = "Graph Network",
        save_path: Optional[str] = None,
        max_nodes: int = 500
    ) -> plt.Figure:
        """
        Plot graph network structure.
        
        Args:
            edge_index: Edge connectivity [2, E]
            node_features: Optional node features [N, F]
            node_labels: Optional node labels [N]
            edge_weights: Optional edge weights [E]
            layout: Layout algorithm ('spring', 'circular', 'random')
            title: Plot title
            save_path: Optional path to save the figure
            max_nodes: Maximum number of nodes to visualize
            
        Returns:
            Matplotlib figure
        """
        
        if not NETWORKX_AVAILABLE:
            self.logger.warning("NetworkX not available. Cannot plot graph network.")
            return None
        
        # Convert to numpy
        edge_index = edge_index.cpu().numpy()
        num_nodes = edge_index.max() + 1
        
        # Subsample if too many nodes
        if num_nodes > max_nodes:
            selected_nodes = np.random.choice(num_nodes, max_nodes, replace=False)
            node_map = {old: new for new, old in enumerate(selected_nodes)}
            
            # Filter edges to selected nodes
            edge_mask = np.isin(edge_index[0], selected_nodes) & np.isin(edge_index[1], selected_nodes)
            edge_index = edge_index[:, edge_mask]
            edge_index = np.array([[node_map[edge_index[0, i]], node_map[edge_index[1, i]]] 
                                  for i in range(edge_index.shape[1])]).T
            num_nodes = max_nodes
            
            self.logger.info(f"Subsampled graph to {max_nodes} nodes for visualization")
        
        # Create NetworkX graph
        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))
        
        # Add edges
        edges = [(edge_index[0, i], edge_index[1, i]) for i in range(edge_index.shape[1])]
        G.add_edges_from(edges)
        
        # Add edge weights
        if edge_weights is not None:
            edge_weights = edge_weights.cpu().numpy()
            if len(edge_weights) == len(edges):
                for i, (u, v) in enumerate(edges):
                    G[u][v]['weight'] = edge_weights[i]
        
        # Choose layout
        if layout == "spring":
            pos = nx.spring_layout(G, k=1, iterations=50)
        elif layout == "circular":
            pos = nx.circular_layout(G)
        elif layout == "random":
            pos = nx.random_layout(G)
        else:
            pos = nx.spring_layout(G)
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        
        # Draw nodes
        node_colors = 'lightblue'
        if node_labels is not None:
            node_labels = node_labels.cpu().numpy()
            if len(node_labels) > max_nodes and num_nodes == max_nodes:
                node_labels = node_labels[selected_nodes]
            node_colors = node_labels
        elif node_features is not None:
            node_features = node_features.cpu().numpy()
            if len(node_features) > max_nodes and num_nodes == max_nodes:
                node_features = node_features[selected_nodes]
            node_colors = node_features.mean(axis=1)  # Use mean feature as color
        
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                              node_size=50, cmap='viridis', ax=ax)
        
        # Draw edges
        edge_colors = 'gray'
        edge_widths = 0.5
        if edge_weights is not None and len(edge_weights) == len(edges):
            edge_colors = edge_weights
            edge_widths = np.clip(edge_weights * 2, 0.1, 2.0)
        
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, 
                              width=edge_widths, alpha=0.6, ax=ax)
        
        ax.set_title(f'{title}\nNodes: {num_nodes}, Edges: {len(edges)}')
        ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_graph_metrics(
        self,
        graph_stats: Dict[str, Any],
        title: str = "Graph Metrics",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot graph statistics and metrics."""
        
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        axes = axes.flatten()
        
        # Basic statistics
        basic_stats = {
            'Nodes': graph_stats.get('num_nodes', 0),
            'Edges': graph_stats.get('num_edges', 0),
            'Density': graph_stats.get('density', 0),
            'Avg Degree': graph_stats.get('avg_degree', 0)
        }
        
        axes[0].bar(basic_stats.keys(), basic_stats.values())
        axes[0].set_title('Basic Graph Statistics')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Degree distribution (if available)
        if 'degree_distribution' in graph_stats:
            degrees = graph_stats['degree_distribution']
            axes[1].hist(degrees, bins=20, alpha=0.7, edgecolor='black')
            axes[1].set_title('Degree Distribution')
            axes[1].set_xlabel('Degree')
            axes[1].set_ylabel('Frequency')
        
        # Edge features (if available)
        if 'avg_edge_similarity' in graph_stats:
            edge_metrics = {
                'Similarity': graph_stats.get('avg_edge_similarity', 0),
                'Distance': graph_stats.get('avg_edge_distance', 0)
            }
            axes[2].bar(edge_metrics.keys(), edge_metrics.values())
            axes[2].set_title('Average Edge Features')
        
        # Memory usage (if available)
        if 'memory_usage_mb' in graph_stats:
            memory_data = {
                'Graph': graph_stats.get('memory_usage_mb', 0),
                'Nodes': graph_stats.get('node_memory_mb', 0),
                'Edges': graph_stats.get('edge_memory_mb', 0)
            }
            axes[3].bar(memory_data.keys(), memory_data.values())
            axes[3].set_title('Memory Usage (MB)')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_attention_weights(
        self,
        attention_weights: torch.Tensor,
        node_labels: Optional[List[str]] = None,
        title: str = "Attention Weights",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot attention weight heatmap."""
        
        # Convert to numpy
        if torch.is_tensor(attention_weights):
            attention_weights = attention_weights.cpu().numpy()
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        
        # Plot heatmap
        sns.heatmap(attention_weights, annot=False, cmap='Blues', 
                   xticklabels=node_labels, yticklabels=node_labels, ax=ax)
        
        ax.set_title(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig

class TrainingVisualizer:
    """Visualizer for training progress and model performance."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        self.logger = logging.getLogger(__name__)
    
    def plot_training_curves(
        self,
        train_history: Dict[str, List[float]],
        val_history: Optional[Dict[str, List[float]]] = None,
        title: str = "Training Curves",
        save_path: Optional[str] = None,
        smooth: bool = True,
        smoothing_factor: float = 0.9
    ) -> plt.Figure:
        """
        Plot training and validation curves.
        
        Args:
            train_history: Training metrics history
            val_history: Validation metrics history
            title: Plot title
            save_path: Optional path to save the figure
            smooth: Whether to apply smoothing
            smoothing_factor: Exponential moving average factor
            
        Returns:
            Matplotlib figure
        """
        
        num_metrics = len(train_history)
        cols = 2 if num_metrics > 1 else 1
        rows = (num_metrics + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=self.figsize)
        if num_metrics == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i, (metric, train_values) in enumerate(train_history.items()):
            # Apply smoothing if requested
            if smooth and len(train_values) > 1:
                train_smoothed = self._exponential_moving_average(train_values, smoothing_factor)
            else:
                train_smoothed = train_values
            
            # Plot training curve
            epochs = range(len(train_values))
            axes[i].plot(epochs, train_smoothed, label=f'Train {metric}', linewidth=2)
            
            # Plot validation curve if available
            if val_history and metric in val_history:
                val_values = val_history[metric]
                if smooth and len(val_values) > 1:
                    val_smoothed = self._exponential_moving_average(val_values, smoothing_factor)
                else:
                    val_smoothed = val_values
                
                epochs_val = range(len(val_values))
                axes[i].plot(epochs_val, val_smoothed, label=f'Val {metric}', linewidth=2)
            
            axes[i].set_xlabel('Epoch')
            axes[i].set_ylabel(metric.capitalize())
            axes[i].set_title(f'{metric.capitalize()} vs Epoch')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(num_metrics, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def _exponential_moving_average(self, values: List[float], alpha: float) -> List[float]:
        """Apply exponential moving average smoothing."""
        if not values:
            return values
        
        smoothed = [values[0]]
        for i in range(1, len(values)):
            smoothed.append(alpha * smoothed[-1] + (1 - alpha) * values[i])
        
        return smoothed
    
    def create_confusion_matrix(
        self,
        y_true: Union[torch.Tensor, np.ndarray],
        y_pred: Union[torch.Tensor, np.ndarray],
        class_names: Optional[List[str]] = None,
        title: str = "Confusion Matrix",
        normalize: bool = True,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create confusion matrix visualization."""
        
        # Convert to numpy
        if torch.is_tensor(y_true):
            y_true = y_true.cpu().numpy()
        if torch.is_tensor(y_pred):
            y_pred = y_pred.cpu().numpy()
        
        # Compute confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd',
                   xticklabels=class_names, yticklabels=class_names,
                   cmap='Blues', ax=ax)
        
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(title)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_learning_rate_schedule(
        self,
        lr_schedule: List[float],
        title: str = "Learning Rate Schedule",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot learning rate schedule."""
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        epochs = range(len(lr_schedule))
        ax.plot(epochs, lr_schedule, linewidth=2, marker='o', markersize=2)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title(title)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_model_comparison(
        self,
        model_results: Dict[str, Dict[str, float]],
        metrics: List[str] = ['accuracy', 'f1_score', 'auc'],
        title: str = "Model Comparison",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot comparison between different models."""
        
        # Prepare data
        models = list(model_results.keys())
        metric_values = {metric: [] for metric in metrics}
        
        for model in models:
            for metric in metrics:
                metric_values[metric].append(model_results[model].get(metric, 0))
        
        # Create figure
        x = np.arange(len(models))
        width = 0.8 / len(metrics)
        
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        
        for i, metric in enumerate(metrics):
            offset = (i - len(metrics) / 2) * width + width / 2
            ax.bar(x + offset, metric_values[metric], width, 
                   label=metric.capitalize(), alpha=0.8)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig

# Utility functions
def plot_mri_slices(
    volume: Union[np.ndarray, torch.Tensor],
    num_slices: int = 9,
    axis: int = 2,
    title: str = "MRI Slices",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Convenience function for plotting MRI slices."""
    visualizer = MRIVisualizer()
    return visualizer.plot_mri_slices(volume, num_slices, axis, title, save_path)

def plot_graph_network(
    edge_index: torch.Tensor,
    node_features: Optional[torch.Tensor] = None,
    title: str = "Graph Network",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Convenience function for plotting graph networks."""
    visualizer = GraphVisualizer()
    return visualizer.plot_graph_network(edge_index, node_features, title=title, save_path=save_path)

def plot_training_curves(
    train_history: Dict[str, List[float]],
    val_history: Optional[Dict[str, List[float]]] = None,
    title: str = "Training Curves",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Convenience function for plotting training curves."""
    visualizer = TrainingVisualizer()
    return visualizer.plot_training_curves(train_history, val_history, title, save_path)

def create_confusion_matrix(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Convenience function for creating confusion matrix."""
    visualizer = TrainingVisualizer()
    return visualizer.create_confusion_matrix(y_true, y_pred, class_names, title, save_path=save_path)

def visualize_feature_maps(
    feature_maps: torch.Tensor,
    num_features: int = 16,
    title: str = "Feature Maps",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Visualize CNN feature maps."""
    
    # Convert to numpy
    if torch.is_tensor(feature_maps):
        feature_maps = feature_maps.cpu().numpy()
    
    # Handle different input formats
    if feature_maps.ndim == 5:  # [B, C, D, H, W]
        feature_maps = feature_maps[0]  # Take first batch
    if feature_maps.ndim == 4:  # [C, D, H, W]
        # Take middle slice
        mid_slice = feature_maps.shape[1] // 2
        feature_maps = feature_maps[:, mid_slice, :, :]  # [C, H, W]
    
    # Select features to visualize
    num_channels = feature_maps.shape[0]
    num_features = min(num_features, num_channels)
    selected_features = np.linspace(0, num_channels - 1, num_features, dtype=int)
    
    # Create subplot grid
    rows = int(np.ceil(np.sqrt(num_features)))
    cols = int(np.ceil(num_features / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    if num_features == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Plot feature maps
    for i, feat_idx in enumerate(selected_features):
        axes[i].imshow(feature_maps[feat_idx], cmap='viridis', aspect='auto')
        axes[i].set_title(f'Feature {feat_idx}')
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(num_features, len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig
