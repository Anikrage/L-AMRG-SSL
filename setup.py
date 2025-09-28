# Create comprehensive environment setup and initialization scripts

# 1. Create virtual environment setup script
setup_env_script = '''#!/bin/bash
# L-AMRG-SSL Environment Setup Script
# This script sets up the complete Python environment for the L-AMRG-SSL project

echo "🚀 Setting up L-AMRG-SSL Development Environment..."

# Check if Python 3.8+ is available
python_version=$(python3 --version 2>/dev/null | grep -Po '(?<=Python )[0-9]+\.[0-9]+')
if [[ -z "$python_version" ]]; then
    echo "❌ Python 3 not found. Please install Python 3.8 or higher."
    exit 1
fi

echo "✅ Found Python $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    if [ $? -ne 0 ]; then
        echo "❌ Failed to create virtual environment"
        exit 1
    fi
    echo "✅ Virtual environment created successfully"
else
    echo "📦 Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📈 Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA support
echo "🔥 Installing PyTorch with CUDA support..."
# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected, installing PyTorch with CUDA 12.1"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
else
    echo "⚠️  No NVIDIA GPU detected, installing CPU-only PyTorch"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# Install the project in development mode
echo "📋 Installing L-AMRG-SSL in development mode..."
pip install -e .

# Install development dependencies
echo "🛠️  Installing development dependencies..."
pip install -e ".[dev]"

# Set up pre-commit hooks
echo "🔒 Setting up pre-commit hooks..."
pre-commit install

# Verify installation
echo "🧪 Verifying installation..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU device: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

try:
    import monai
    print(f'MONAI version: {monai.__version__}')
except ImportError:
    print('MONAI not installed')

try:
    import torch_geometric
    print(f'PyTorch Geometric version: {torch_geometric.__version__}')
except ImportError:
    print('PyTorch Geometric not installed')
"

echo "✅ L-AMRG-SSL environment setup complete!"
echo "🎯 To activate the environment, run: source venv/bin/activate"
'''

# Write the setup script
with open('setup_environment.sh', 'w') as f:
    f.write(setup_env_script)

print("✅ Environment setup script created: setup_environment.sh")
