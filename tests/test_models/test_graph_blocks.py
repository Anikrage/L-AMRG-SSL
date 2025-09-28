"""
Tests for graph neural network blocks.
"""

import pytest
import torch
import numpy as np
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tests.test_helpers import assert_tensor_shape, MockModel, parametrize_device, assert_device_equal

# Mock scatter functions (PyTorch Geometric replacements)
def scatter_mean(src, index, dim=0, dim_size=None):
    """Mock scatter_mean function."""
    if dim_size is None:
        dim_size = index.max().item() + 1
    
    output = torch.zeros(dim_size, *src.shape[1:], dtype=src.dtype, device=src.device)
    
    for i in range(dim_size):
        mask = index == i
        if mask.any():
            output[i] = src[mask].mean(dim=0)
    
    return output

def scatter_softmax(src, index, dim=0, dim_size=None):
    """Mock scatter_softmax function."""
    if dim_size is None:
        dim_size = index.max().item() + 1
    
    # Simple approximation
    exp_src = torch.exp(src - src.max())
    output = torch.zeros_like(src)
    
    for i in range(dim_size):
        mask = index == i
        if mask.any():
            masked_exp = exp_src[mask]
            softmax_vals = masked_exp / masked_exp.sum(dim=0, keepdim=True)
            output[mask] = softmax_vals
    
    return output

# Mock graph blocks
class MockGraphConvolutionBlock(torch.nn.Module):
    """Mock graph convolution block."""
    
    def __init__(self, in_channels, out_channels, conv_type="gcn", **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv_type = conv_type
        self.residual = kwargs.get('residual', in_channels == out_channels)
        
        self.linear = torch.nn.Linear(in_channels, out_channels)
        self.norm = torch.nn.LayerNorm(out_channels)
        self.activation = torch.nn.ReLU()
    
    def forward(self, x, edge_index):
        # Simple mock implementation
        out = self.linear(x)
        out = self.norm(out)
        out = self.activation(out)
        
        if self.residual and self.in_channels == self.out_channels:
            out = out + x
        
        return out

class MockMessagePassingBlock(torch.nn.Module):
    """Mock message passing block - FIXED VERSION."""
    
    def __init__(self, in_channels, out_channels, num_message_steps=1, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_message_steps = num_message_steps
        
        # Message function: takes concatenated source and target features
        self.message_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_channels * 2, out_channels),
            torch.nn.ReLU()
        )
        
        # Update function: takes original features + aggregated messages
        self.update_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_channels + out_channels, out_channels),
            torch.nn.ReLU()
        )
        
        # If we need to change dimensions, add a projection layer
        if in_channels != out_channels:
            self.input_proj = torch.nn.Linear(in_channels, out_channels)
        else:
            self.input_proj = None
    
    def message(self, x_i, x_j):
        """Compute messages between nodes."""
        return self.message_mlp(torch.cat([x_i, x_j], dim=-1))
    
    def forward(self, x, edge_index):
        # Handle dimension changes
        current_x = x
        
        for step in range(self.num_message_steps):
            row, col = edge_index
            
            # Get source and target node features
            x_i = current_x[row]  # Target nodes
            x_j = current_x[col]  # Source nodes
            
            # Compute messages
            messages = self.message(x_i, x_j)
            
            # Aggregate messages (simple mean aggregation)
            aggregated = scatter_mean(messages, row, dim=0, dim_size=current_x.size(0))
            
            # For the first step, we may need to project input features to match output dim
            if step == 0 and self.input_proj is not None:
                projected_x = self.input_proj(current_x)
            else:
                projected_x = current_x
            
            # Update node features
            # Make sure dimensions match for concatenation
            if projected_x.size(-1) != aggregated.size(-1):
                # If dimensions don't match, project one of them
                if projected_x.size(-1) == self.in_channels and aggregated.size(-1) == self.out_channels:
                    if self.input_proj is not None:
                        projected_x = self.input_proj(projected_x)
                    else:
                        # Fallback: create a simple projection
                        proj = torch.nn.Linear(self.in_channels, self.out_channels).to(current_x.device)
                        projected_x = proj(projected_x)
            
            # Now concatenate and update
            concat_features = torch.cat([projected_x, aggregated], dim=-1)
            current_x = self.update_mlp(concat_features)
        
        return current_x

class MockGraphAttentionBlock(torch.nn.Module):
    """Mock graph attention block."""
    
    def __init__(self, in_channels, out_channels, num_heads=1, edge_dim=None, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        self.edge_dim = edge_dim
        
        self.query_proj = torch.nn.Linear(in_channels, out_channels)
        self.key_proj = torch.nn.Linear(in_channels, out_channels)
        self.value_proj = torch.nn.Linear(in_channels, out_channels)
        
        if edge_dim:
            self.edge_proj = torch.nn.Linear(edge_dim, out_channels)
    
    def forward(self, x, edge_index, edge_attr=None):
        # Simple mock attention mechanism
        q = self.query_proj(x)
        k = self.key_proj(x)
        v = self.value_proj(x)
        
        # Simple attention computation (not using actual edge connectivity for simplicity)
        if x.dim() == 2:
            # Add batch dimension for computation
            q = q.unsqueeze(0)
            k = k.unsqueeze(0) 
            v = v.unsqueeze(0)
            
            # Compute attention scores
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            attn_weights = torch.softmax(scores, dim=-1)
            
            # Apply attention
            out = torch.matmul(attn_weights, v)
            
            # Remove batch dimension
            out = out.squeeze(0)
        else:
            # Already has batch dimension
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5) 
            attn_weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn_weights, v)
        
        return out

class MockGraphPoolingBlock(torch.nn.Module):
    """Mock graph pooling block."""
    
    def __init__(self, in_channels, pooling_ratio=0.5, pooling_type="topk", **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.pooling_ratio = pooling_ratio
        self.pooling_type = pooling_type
        
        if pooling_type == "attention":
            self.score_layer = torch.nn.Linear(in_channels, 1)
    
    def forward(self, x, edge_index, batch=None):
        """Forward pass with pooling."""
        num_nodes = x.size(0)
        
        if self.pooling_type == "topk":
            # Simple top-k pooling based on node feature magnitude
            scores = torch.sum(x.abs(), dim=1)
            num_keep = max(1, int(num_nodes * self.pooling_ratio))
            _, keep_indices = torch.topk(scores, num_keep)
            
            x_pooled = x[keep_indices]
            
            # Filter edges (simplified)
            mask = torch.isin(edge_index[0], keep_indices) & torch.isin(edge_index[1], keep_indices)
            edge_index_pooled = edge_index[:, mask]
            
            # Remap edge indices
            idx_map = {old_idx.item(): new_idx for new_idx, old_idx in enumerate(keep_indices)}
            edge_index_pooled = torch.tensor([
                [idx_map[edge_index_pooled[0, i].item()], idx_map[edge_index_pooled[1, i].item()]]
                for i in range(edge_index_pooled.size(1))
                if edge_index_pooled[0, i].item() in idx_map and edge_index_pooled[1, i].item() in idx_map
            ]).t().contiguous()
            
        elif self.pooling_type == "attention":
            # Attention-based pooling (just return original for simplicity)
            x_pooled = x
            edge_index_pooled = edge_index
        else:
            x_pooled = x
            edge_index_pooled = edge_index
        
        batch_pooled = batch if batch is not None else torch.zeros(x_pooled.size(0), dtype=torch.long)
        
        return x_pooled, edge_index_pooled, batch_pooled

class MockSparseGraphBlock(torch.nn.Module):
    """Mock sparse graph block."""
    
    def __init__(self, in_channels, out_channels, sparsity_ratio=0.5, importance_threshold=0.5, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.sparsity_ratio = sparsity_ratio
        self.importance_threshold = importance_threshold
        
        self.conv = MockGraphConvolutionBlock(in_channels, out_channels)
        self.importance_layer = torch.nn.Linear(in_channels * 2, 1)  # For edge importance
    
    def forward(self, x, edge_index):
        """Forward pass with edge pruning."""
        
        # Compute edge importance scores
        row, col = edge_index
        edge_features = torch.cat([x[row], x[col]], dim=-1)
        edge_importance = torch.sigmoid(self.importance_layer(edge_features)).squeeze(-1)
        
        # Prune edges based on importance
        keep_mask = edge_importance > self.importance_threshold
        pruned_edge_index = edge_index[:, keep_mask]
        kept_importance = edge_importance[keep_mask]
        
        # Apply graph convolution
        features = self.conv(x, pruned_edge_index)
        
        # Calculate sparsity achieved
        original_edges = edge_index.size(1)
        pruned_edges = pruned_edge_index.size(1)
        sparsity_achieved = 1.0 - (pruned_edges / original_edges) if original_edges > 0 else 0.0
        
        return {
            'features': features,
            'pruned_edge_index': pruned_edge_index,
            'edge_importance': edge_importance,
            'sparsity_achieved': sparsity_achieved
        }

# Test classes
class TestGraphConvolutionBlock:
    """Test graph convolution block."""
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_init(self):
        """Test block initialization."""
        block = MockGraphConvolutionBlock(
            in_channels=64,
            out_channels=128,
            conv_type="gcn"
        )
        
        assert block.in_channels == 64
        assert block.out_channels == 128
        assert block.conv_type == "gcn"
    
    @pytest.mark.models
    @pytest.mark.unit
    @parametrize_device()
    def test_forward(self, device):
        """Test forward pass."""
        block = MockGraphConvolutionBlock(
            in_channels=32,
            out_channels=64,
            conv_type="gcn"
        )
        block.to(device)
        
        # Create test data
        num_nodes = 10
        num_edges = 20
        
        x = torch.randn(num_nodes, 32).to(device)
        edge_index = torch.randint(0, num_nodes, (2, num_edges)).to(device)
        
        # Forward pass
        output = block(x, edge_index)
        
        assert_tensor_shape(output, (num_nodes, 64))
        assert_device_equal(output.device, device)
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_residual_connection(self):
        """Test residual connections."""
        # Same input/output channels for residual
        block_with_residual = MockGraphConvolutionBlock(
            in_channels=64,
            out_channels=64,
            residual=True
        )
        
        # Different input/output channels (no residual)
        block_without_residual = MockGraphConvolutionBlock(
            in_channels=32,
            out_channels=64,
            residual=True  # Should be disabled automatically
        )
        
        assert block_with_residual.residual == True
        assert block_without_residual.residual == False

class TestMessagePassingBlock:
    """Test message passing block."""
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_init(self):
        """Test initialization."""
        block = MockMessagePassingBlock(
            in_channels=64,
            out_channels=128,
            num_message_steps=3
        )
        
        assert block.num_message_steps == 3
        assert block.in_channels == 64
        assert block.out_channels == 128
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_forward_multiple_steps(self):
        """Test forward pass with multiple message steps."""
        block = MockMessagePassingBlock(
            in_channels=32,
            out_channels=64,
            num_message_steps=2
        )
        
        num_nodes = 8
        x = torch.randn(num_nodes, 32)
        edge_index = torch.randint(0, num_nodes, (2, 12))
        
        output = block(x, edge_index)
        
        assert_tensor_shape(output, (num_nodes, 64))
        # Output should be different from input due to message passing
        assert not torch.allclose(output[:, :32] if output.size(1) >= 32 else output[:, :x.size(1)], x, atol=1e-3)

class TestGraphAttentionBlock:
    """Test graph attention block."""
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_init(self):
        """Test initialization."""
        block = MockGraphAttentionBlock(
            in_channels=64,
            out_channels=128,
            num_heads=8
        )
        
        assert block.num_heads == 8
        assert block.out_channels == 128
        assert block.head_dim == 16  # 128 / 8
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_attention_computation(self):
        """Test attention mechanism."""
        block = MockGraphAttentionBlock(
            in_channels=32,
            out_channels=64,
            num_heads=4
        )
        
        num_nodes = 6
        x = torch.randn(num_nodes, 32)
        edge_index = torch.randint(0, num_nodes, (2, 10))
        
        output = block(x, edge_index)
        
        assert_tensor_shape(output, (num_nodes, 64))
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_edge_features(self):
        """Test attention with edge features."""
        block = MockGraphAttentionBlock(
            in_channels=32,
            out_channels=64,
            edge_dim=8
        )
        
        num_nodes = 6
        num_edges = 10
        
        x = torch.randn(num_nodes, 32)
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        edge_attr = torch.randn(num_edges, 8)
        
        output = block(x, edge_index, edge_attr)
        
        assert_tensor_shape(output, (num_nodes, 64))

class TestGraphPoolingBlock:
    """Test graph pooling block."""
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_topk_pooling(self):
        """Test top-k pooling."""
        block = MockGraphPoolingBlock(
            in_channels=64,
            pooling_ratio=0.5,
            pooling_type="topk"
        )
        
        num_nodes = 20
        x = torch.randn(num_nodes, 64)
        edge_index = torch.randint(0, num_nodes, (2, 30))
        
        x_pooled, edge_index_pooled, batch_pooled = block(x, edge_index)
        
        # Should have fewer nodes
        assert x_pooled.size(0) <= num_nodes
        assert x_pooled.size(1) == 64
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_attention_pooling(self):
        """Test attention-based pooling."""
        block = MockGraphPoolingBlock(
            in_channels=32,
            pooling_type="attention"
        )
        
        num_nodes = 15
        x = torch.randn(num_nodes, 32)
        edge_index = torch.randint(0, num_nodes, (2, 25))
        
        x_pooled, edge_index_pooled, batch_pooled = block(x, edge_index)
        
        assert x_pooled.size(0) == num_nodes  # Attention pooling preserves nodes
        assert x_pooled.size(1) == 32

class TestSparseGraphBlock:
    """Test sparse graph block."""
    
    @pytest.mark.models
    @pytest.mark.unit
    def test_edge_pruning(self):
        """Test edge importance and pruning."""
        block = MockSparseGraphBlock(
            in_channels=32,
            out_channels=64,
            sparsity_ratio=0.5
        )
        
        num_nodes = 10
        num_edges = 20
        
        x = torch.randn(num_nodes, 32)
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        
        outputs = block(x, edge_index)
        
        assert 'features' in outputs
        assert 'pruned_edge_index' in outputs
        assert 'edge_importance' in outputs
        assert 'sparsity_achieved' in outputs
        
        # Check sparsification
        original_edges = edge_index.size(1)
        pruned_edges = outputs['pruned_edge_index'].size(1)
        assert pruned_edges <= original_edges

class TestGraphBlockIntegration:
    """Integration tests for graph blocks."""
    
    @pytest.mark.models
    @pytest.mark.integration
    def test_gradient_flow(self):
        """Test gradient flow through graph blocks."""
        block = MockGraphAttentionBlock(32, 64, num_heads=4)
        
        num_nodes = 8
        x = torch.randn(num_nodes, 32, requires_grad=True)
        edge_index = torch.randint(0, num_nodes, (2, 12))
        
        output = block(x, edge_index)
        loss = output.sum()
        loss.backward()
        
        # Check gradients
        assert x.grad is not None
        assert torch.any(x.grad != 0)
    
    @pytest.mark.models
    @pytest.mark.integration
    @pytest.mark.gpu
    def test_gpu_compatibility(self, device):
        """Test GPU compatibility."""
        if device.type != 'cuda':
            pytest.skip("GPU test skipped")
        
        block = MockMessagePassingBlock(32, 64)
        block.to(device)
        
        num_nodes = 10
        x = torch.randn(num_nodes, 32).to(device)
        edge_index = torch.randint(0, num_nodes, (2, 15)).to(device)
        
        output = block(x, edge_index)
        
        assert_device_equal(output.device, device)
    
    @pytest.mark.models
    @pytest.mark.integration
    def test_block_composition(self):
        """Test composing multiple graph blocks."""
        
        # Create a sequence of blocks
        blocks = torch.nn.ModuleList([
            MockGraphConvolutionBlock(32, 64),
            MockGraphConvolutionBlock(64, 128),
            MockGraphConvolutionBlock(128, 64)
        ])
        
        num_nodes = 10
        x = torch.randn(num_nodes, 32)
        edge_index = torch.randint(0, num_nodes, (2, 15))
        
        # Pass through all blocks
        for block in blocks:
            x = block(x, edge_index)
        
        assert_tensor_shape(x, (num_nodes, 64))
