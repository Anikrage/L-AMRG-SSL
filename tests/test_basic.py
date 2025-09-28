"""
Basic tests to verify test setup is working.
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_imports():
    """Test that basic imports work."""
    import torch
    import numpy as np
    assert True

def test_torch_basics():
    """Test basic PyTorch functionality."""
    x = torch.randn(2, 3)
    assert x.shape == (2, 3)
    
def test_numpy_basics():
    """Test basic NumPy functionality."""
    x = np.random.randn(2, 3)
    assert x.shape == (2, 3)

@pytest.mark.unit
def test_device_detection():
    """Test device detection."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert device.type in ['cuda', 'cpu']
    
@pytest.mark.unit 
def test_mock_data_generation():
    """Test mock data generation."""
    # Simple mock MRI volume
    volume = np.random.randn(4, 32, 32, 32).astype(np.float32)
    assert volume.shape == (4, 32, 32, 32)
    assert volume.dtype == np.float32
    
    # Convert to tensor
    tensor = torch.from_numpy(volume)
    assert tensor.shape == (4, 32, 32, 32)

class TestMockModel:
    """Test mock model functionality."""
    
    @pytest.mark.unit
    def test_mock_model_creation(self):
        """Test creating mock model."""
        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(4, 8, 3, padding=1)
                self.pool = torch.nn.AdaptiveAvgPool3d(1)
                self.fc = torch.nn.Linear(8, 4)
            
            def forward(self, x):
                x = self.conv(x)
                x = self.pool(x).flatten(1)
                return self.fc(x)
        
        model = SimpleModel()
        assert isinstance(model, torch.nn.Module)
    
    @pytest.mark.unit
    def test_mock_model_forward(self):
        """Test mock model forward pass."""
        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(4, 8, 3, padding=1)
                self.pool = torch.nn.AdaptiveAvgPool3d(1) 
                self.fc = torch.nn.Linear(8, 4)
            
            def forward(self, x):
                x = self.conv(x)
                x = self.pool(x).flatten(1)
                return self.fc(x)
        
        model = SimpleModel()
        x = torch.randn(2, 4, 16, 16, 16)
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (2, 4)

@pytest.mark.integration
def test_basic_training_loop():
    """Test basic training loop components."""
    # Simple model
    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(10, 1)
        
        def forward(self, x):
            return self.fc(x)
    
    model = SimpleModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.MSELoss()
    
    # Mock data
    x = torch.randn(5, 10)
    y = torch.randn(5, 1)
    
    # Forward pass
    pred = model(x)
    loss = criterion(pred, y)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    assert loss.item() > 0
    assert isinstance(loss.item(), float)
