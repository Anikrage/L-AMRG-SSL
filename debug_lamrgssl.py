#!/usr/bin/env python3
"""
debug_lamrgssl.py - Debug the L-AMRG-SSL import issue step by step
"""

import sys
import traceback
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

def test_individual_imports():
    print("Testing individual component imports...")

    try:
        print("1. Testing AdaptiveMultiResolution...")
        from src.core.adaptive_multi_resolution import AdaptiveMultiResolution
        print("   ✅ AdaptiveMultiResolution imported successfully")
    except Exception as e:
        print(f"   ❌ AdaptiveMultiResolution failed: {e}")
        traceback.print_exc()
        return False

    try:
        print("2. Testing ResourceAwareGNN...")
        from src.core.graph_neural_network import ResourceAwareGNN
        print("   ✅ ResourceAwareGNN imported successfully")
    except Exception as e:
        print(f"   ❌ ResourceAwareGNN failed: {e}")
        traceback.print_exc()
        return False

    try:
        print("3. Testing HierarchicalSSL...")
        from src.core.self_supervised_learning import HierarchicalSSL
        print("   ✅ HierarchicalSSL imported successfully")
    except Exception as e:
        print(f"   ❌ HierarchicalSSL failed: {e}")
        traceback.print_exc()
        return False

    try:
        print("4. Testing UncertaintyProcessor...")
        from src.core.uncertainty_processor import UncertaintyProcessor
        print("   ✅ UncertaintyProcessor imported successfully")
    except Exception as e:
        print(f"   ❌ UncertaintyProcessor failed: {e}")
        traceback.print_exc()
        return False

    return True

def test_main_import():
    print("\nTesting main L-AMRG-SSL import...")
    try:
        from src.core.lamrgssl import LAMRGSSL
        print("   ✅ LAMRGSSL imported successfully")
        return True
    except Exception as e:
        print(f"   ❌ LAMRGSSL failed: {e}")
        traceback.print_exc()
        return False

def test_instantiation():
    print("\nTesting L-AMRG-SSL instantiation...")
    try:
        from src.core.lamrgssl import LAMRGSSL
        model = LAMRGSSL(input_channels=4, num_classes=4)
        print("   ✅ LAMRGSSL instantiated successfully")
        return True
    except Exception as e:
        print(f"   ❌ LAMRGSSL instantiation failed: {e}")
        traceback.print_exc()
        return False

def main():
    print("L-AMRG-SSL Debug Script")
    print("=" * 50)

    # Test individual imports first
    if not test_individual_imports():
        print("\n❌ Individual component imports failed. Stopping.")
        return False

    # Test main import
    if not test_main_import():
        print("\n❌ Main import failed. Stopping.")
        return False

    # Test instantiation
    if not test_instantiation():
        print("\n❌ Instantiation failed.")
        return False

    print("\n🎉 All tests passed!")
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
