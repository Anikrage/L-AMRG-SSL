# Fix for PyTorch pynvml deprecation warning

# Step 1: Uninstall the deprecated pynvml package
pip uninstall pynvml

# Step 2: Install the official nvidia-ml-py package
pip install nvidia-ml-py

# Optional: If you still get issues, you can also try:
# pip install nvidia-ml-py>=11.525.150

# Step 3: Restart your Python environment/kernel after installation