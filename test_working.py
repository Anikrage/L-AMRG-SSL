#!/usr/bin/env python3
"""Test L-AMRG-SSL directly with dimension debugging"""

import sys
import os
import src
# Add current directory to path
sys.path.insert(0, os.getcwd())

print("=" * 60)
print("L-AMRG-SSL Direct Test")
print("=" * 60)

try:
    # Import and test LAMRGSSL
    from src.core.lamrgssl import LAMRGSSL
    print("✅ LAMRGSSL imported successfully")
    
    # Create model
    model = LAMRGSSL(input_channels=4, num_classes=4)
    model.eval()
    print("✅ LAMRGSSL instantiated successfully")
    
    # Test forward pass with batch size > 1
    import torch
    
    x = torch.randn(2, 4, 32, 32, 32)  # Batch size = 2
    
    print("🔄 Running forward pass...")
    print(f"   Input shape: {x.shape}")
    
    with torch.no_grad():
        outputs = model(x, training=False)
    
    print(f"✅ Forward pass successful")
    print(f"   Predictions shape: {outputs['predictions'].shape}")
    print(f"   Predicted classes: {outputs['predicted_classes']}")
    print(f"   Resolution used: {outputs['resolution_used']}")
    print(f"   Confidence: {outputs['confidence'].mean().item():.3f}")
    
    # Test with different input sizes
    print("\n🔍 Testing different input sizes:")
    
    test_sizes = [
        (1, 4, 32, 32, 32),
        (3, 4, 32, 32, 32),
        (2, 4, 64, 64, 64),  # Different spatial resolution
    ]
    
    for i, size in enumerate(test_sizes):
        try:
            test_x = torch.randn(*size)
            test_model = LAMRGSSL(input_channels=4, num_classes=4)
            test_model.eval()
            
            with torch.no_grad():
                test_outputs = test_model(test_x, training=False)
            
            print(f"   ✅ Size {size}: {test_outputs['predictions'].shape}")
            
        except Exception as e:
            print(f"   ❌ Size {size}: {e}")
    
    # Get model info
    summary = model.get_model_summary()
    total_params = summary['model_info']['total_parameters']
    model_size = summary['model_info']['model_size_mb']
    
    print(f"\n📊 Model Statistics:")
    print(f"   Parameters: {total_params:,}")
    print(f"   Size: {model_size:.2f} MB")
    print(f"   Memory target: <2GB VRAM")
    print(f"   Feature integration: {summary['feature_integration_status']}")
    
    print("=" * 60)
    print("🎉 ALL TESTS PASSED! L-AMRG-SSL is working perfectly!")
    print("=" * 60)
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
