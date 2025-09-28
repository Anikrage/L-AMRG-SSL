"""
Test Suite for L-AMRG-SSL Framework
Comprehensive testing for models, utils, config, and datasets.
"""

# Test configuration and utilities
from .conftest import *
from .test_utils import *

__version__ = "1.0.0"
__author__ = "Anik Halder"

# Test categories
TEST_CATEGORIES = {
    'models': 'Model component tests',
    'utils': 'Utility function tests', 
    'config': 'Configuration system tests',
    'datasets': 'Dataset and data loading tests'
}

# Test markers for pytest
PYTEST_MARKERS = [
    'unit: Unit tests',
    'integration: Integration tests',
    'gpu: Tests requiring GPU',
    'slow: Slow running tests',
    'models: Model tests',
    'utils: Utility tests',
    'config: Configuration tests',
    'datasets: Dataset tests'
]
