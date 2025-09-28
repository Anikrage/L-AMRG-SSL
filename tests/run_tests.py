#!/usr/bin/env python3
"""
Test runner script for L-AMRG-SSL framework.
Provides convenient test execution with different configurations.
"""

import subprocess
import sys
import argparse
from pathlib import Path
import os

def run_tests(
    test_type: str = "all",
    verbose: bool = True,
    coverage: bool = False,
    gpu: bool = False,
    slow: bool = False,
    parallel: bool = False
):
    """Run tests with specified configuration."""
    
    # Change to project root directory
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)
    
    # Add project root to Python path
    env = os.environ.copy()
    pythonpath = env.get('PYTHONPATH', '')
    if pythonpath:
        env['PYTHONPATH'] = f"{project_root}:{pythonpath}"
    else:
        env['PYTHONPATH'] = str(project_root)
    
    # Base pytest command
    cmd = ["python", "-m", "pytest", "tests"]
    
    # Add verbosity
    if verbose:
        cmd.append("-v")
    
    # Add coverage
    if coverage:
        cmd.extend(["--cov=src", "--cov-report=html", "--cov-report=term"])
    
    # Add parallel execution (requires pytest-xdist)
    if parallel:
        cmd.extend(["-n", "auto"])
    
    # Select test types
    if test_type == "models":
        cmd.extend(["-m", "models"])
    elif test_type == "utils":
        cmd.extend(["-m", "utils"]) 
    elif test_type == "datasets":
        cmd.extend(["-m", "datasets"])
    elif test_type == "config":
        cmd.extend(["-m", "config"])
    elif test_type == "unit":
        cmd.extend(["-m", "unit"])
    elif test_type == "integration":
        cmd.extend(["-m", "integration"])
    elif test_type != "all":
        print(f"Unknown test type: {test_type}")
        sys.exit(1)
    
    # Handle GPU and slow tests
    markers = []
    if not gpu:
        markers.append("not gpu")
    if not slow:
        markers.append("not slow")
    
    if markers:
        cmd.extend(["-m", " and ".join(markers)])
    
    # Run tests
    print(f"Running command: {' '.join(cmd)}")
    print(f"Working directory: {project_root}")
    result = subprocess.run(cmd, env=env)
    
    return result.returncode

def main():
    """Main test runner."""
    
    parser = argparse.ArgumentParser(description="Run L-AMRG-SSL tests")
    
    parser.add_argument(
        "--type", "-t",
        choices=["all", "models", "utils", "datasets", "config", "unit", "integration"],
        default="all",
        help="Type of tests to run"
    )
    
    parser.add_argument(
        "--coverage", "-c",
        action="store_true",
        help="Generate coverage report"
    )
    
    parser.add_argument(
        "--gpu",
        action="store_true", 
        help="Include GPU tests"
    )
    
    parser.add_argument(
        "--slow", "-s",
        action="store_true",
        help="Include slow tests"
    )
    
    parser.add_argument(
        "--parallel", "-p",
        action="store_true",
        help="Run tests in parallel"
    )
    
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Reduce verbosity"
    )
    
    args = parser.parse_args()
    
    return run_tests(
        test_type=args.type,
        verbose=not args.quiet,
        coverage=args.coverage,
        gpu=args.gpu,
        slow=args.slow,
        parallel=args.parallel
    )

if __name__ == "__main__":
    sys.exit(main())
