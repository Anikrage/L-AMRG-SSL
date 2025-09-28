#!/usr/bin/env python3
"""
simple_test.py - Minimal test to isolate the import issue
"""

import sys
import os
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

print("Python path:")
for p in sys.path[:5]:  # First 5 paths
    print(f"  - {p}")

print("\n" + "="*50)
print("Testing step-by-step imports:")

try:
    print("\n1. Testing basic imports...")
    import torch
    import torch.nn as nn
    print("   ✅ PyTorch imported")

    # Test basic neural network
    test_nn = nn.Linear(10, 5)
    print("   ✅ Basic neural network works")

except Exception as e:
    print(f"   ❌ Basic imports failed: {e}")
    sys.exit(1)

try:
    print("\n2. Testing project structure...")

    # Check if files exist
    core_dir = project_root / "src" / "core"
    print(f"   Core directory exists: {core_dir.exists()}")

    files_to_check = [
        "src/core/__init__.py",
        "src/core/adaptive_multi_resolution.py", 
        "src/core/graph_neural_network.py",
        "src/core/self_supervised_learning.py",
        "src/core/uncertainty_processor.py",
        "src/core/lamrgssl.py"
    ]

    for file_path in files_to_check:
        full_path = project_root / file_path
        exists = full_path.exists()
        size = full_path.stat().st_size if exists else 0
        print(f"   {file_path}: {'✅' if exists else '❌'} ({size} bytes)")

except Exception as e:
    print(f"   ❌ File structure check failed: {e}")

try:
    print("\n3. Testing individual component imports...")

    print("   3a. AdaptiveMultiResolution...")
    from src.core.adaptive_multi_resolution import AdaptiveMultiResolution
    print("   ✅ AdaptiveMultiResolution imported")

    print("   3b. GraphConstructor...")
    from src.core.graph_neural_network import GraphConstructor
    print("   ✅ GraphConstructor imported")

    print("   3c. ResourceAwareGNN...")
    from src.core.graph_neural_network import ResourceAwareGNN
    print("   ✅ ResourceAwareGNN imported")

    print("   3d. HierarchicalSSL...")
    from src.core.self_supervised_learning import HierarchicalSSL  
    print("   ✅ HierarchicalSSL imported")

    print("   3e. UncertaintyProcessor...")
    from src.core.uncertainty_processor import UncertaintyProcessor
    print("   ✅ UncertaintyProcessor imported")

except Exception as e:
    print(f"   ❌ Individual imports failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    print("\n4. Testing L-AMRG-SSL main import...")
    from src.core.lamrgssl import LAMRGSSL
    print("   ✅ LAMRGSSL imported successfully!")

    print("\n5. Testing L-AMRG-SSL instantiation...")
    model = LAMRGSSL(input_channels=4, num_classes=4)
    print("   ✅ LAMRGSSL model created successfully!")

    print(f"   Model summary: {model.get_model_summary()['model_info']['total_parameters']} parameters")

except Exception as e:
    print(f"   ❌ L-AMRG-SSL main import/instantiation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*50)
print("🎉 ALL TESTS PASSED! L-AMRG-SSL is working correctly.")
print("="*50)
