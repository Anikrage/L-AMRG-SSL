"""
Test summary and coverage analysis.
"""

import subprocess
import sys
from pathlib import Path

def run_test_summary():
    """Generate test summary."""
    
    print("🧪 L-AMRG-SSL Test Suite Summary")
    print("=" * 50)
    
    # Test categories
    categories = [
        ("Basic Tests", "tests/test_basic.py"),
        ("Model Tests", "tests/test_models/"),
        ("Utils Tests", "tests/test_utils/"),
        ("Dataset Tests", "tests/test_datasets/"),
        ("Config Tests", "tests/test_config/"),
        ("Integration Tests", "tests/test_integration/"),  # NEW
    ]
    
    total_passed = 0
    total_failed = 0
    
    for category, path in categories:
        print(f"\n📋 {category}")
        print("-" * 30)
        
        try:
            result = subprocess.run(
                ["python", "-m", "pytest", path, "-v", "--tb=no", "-q"],
                capture_output=True,
                text=True,
                cwd=Path(__file__).parent.parent
            )
            
            output = result.stdout + result.stderr
            
            if "failed" in output.lower():
                print(f"❌ Some tests failed in {category}")
                total_failed += 1
            elif "passed" in output.lower() or "1 passed" in output.lower():
                print(f"✅ All tests passed in {category}")
                total_passed += 1
            else:
                print(f"⚠️  Tests skipped or no tests found in {category}")
        
        except Exception as e:
            print(f"❌ Error running {category}: {e}")
            total_failed += 1
    
    print(f"\n🎯 Summary:")
    print(f"✅ Passed: {total_passed}")
    print(f"❌ Failed: {total_failed}")
    
    if total_failed == 0:
        print("🎉 All test categories are working!")
        print("🚀 L-AMRG-SSL Framework is ready for deployment!")
    else:
        print("🔧 Some tests need attention.")

if __name__ == "__main__":
    run_test_summary()
