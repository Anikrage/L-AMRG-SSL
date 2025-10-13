import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.lamrgssl import LAMRGSSL

def generate_demo_data(num_samples=20):
    """Generate synthetic MRI-like data for demo."""
    
    print("🧠 Generating synthetic brain MRI data...")
    
    images = []
    labels = []
    
    for i in range(num_samples):
        # Create synthetic 4-channel MRI volume
        volume = np.zeros((4, 64, 64, 64), dtype=np.float32)
        
        # Different tumor patterns for different classes
        tumor_type = i % 4  # 4 classes
        
        if tumor_type == 0:  # Glioma - irregular, heterogeneous
            center = (32, 32, 32)
            for c in range(4):
                x, y, z = np.meshgrid(
                    np.arange(64) - center[0],
                    np.arange(64) - center[1],
                    np.arange(64) - center[2],
                    indexing='ij'
                )
                # Irregular tumor pattern
                tumor_mask = (x**2 + y**2*1.5 + z**2*0.8) < (15 + np.random.normal(0, 3))**2
                volume[c][tumor_mask] = 0.8 + np.random.normal(0, 0.2, tumor_mask.sum())
                
        elif tumor_type == 1:  # Meningioma - well-defined, round
            center = (32, 32, 32)
            for c in range(4):
                x, y, z = np.meshgrid(
                    np.arange(64) - center[0],
                    np.arange(64) - center[1], 
                    np.arange(64) - center[2],
                    indexing='ij'
                )
                # Round, well-defined tumor
                tumor_mask = (x**2 + y**2 + z**2) < 12**2
                volume[c][tumor_mask] = 0.9 + np.random.normal(0, 0.1, tumor_mask.sum())
                
        elif tumor_type == 2:  # Pituitary - small, central
            center = (32, 32, 28)  # Slightly off-center
            for c in range(4):
                x, y, z = np.meshgrid(
                    np.arange(64) - center[0],
                    np.arange(64) - center[1],
                    np.arange(64) - center[2],
                    indexing='ij'
                )
                # Small central tumor
                tumor_mask = (x**2 + y**2 + z**2) < 8**2
                volume[c][tumor_mask] = 0.7 + np.random.normal(0, 0.15, tumor_mask.sum())
                
        else:  # Healthy - no tumor, just normal brain tissue variation
            for c in range(4):
                # Normal brain tissue patterns
                x, y, z = np.meshgrid(
                    np.linspace(-1, 1, 64),
                    np.linspace(-1, 1, 64),
                    np.linspace(-1, 1, 64),
                    indexing='ij'
                )
                volume[c] = 0.3 * np.exp(-(x**2 + y**2 + z**2)) + np.random.normal(0, 0.1, (64, 64, 64))
        
        # Add some noise and normalization
        volume += np.random.normal(0, 0.05, volume.shape)
        volume = np.maximum(volume, 0)  # Ensure non-negative
        
        images.append(volume)
        labels.append(tumor_type)
    
    return np.array(images), np.array(labels)

def run_demo():
    """Run the L-AMRG-SSL demo."""
    
    print("=" * 60)
    print("🧠 L-AMRG-SSL Framework Demo")
    print("=" * 60)
    
    # Generate demo data
    images, labels = generate_demo_data(num_samples=24)
    class_names = ['Glioma', 'Meningioma', 'Pituitary', 'Healthy']
    
    print(f"📊 Demo data: {images.shape} images, {len(set(labels))} classes")
    
    # Create model
    print("🏗️  Initializing L-AMRG-SSL model...")
    model = LAMRGSSL(input_channels=4, num_classes=4)
    model.eval()
    
    # Model summary
    summary = model.get_model_summary()
    print(f"📈 Model: {summary['model_info']['total_parameters']:,} parameters")
    print(f"💾 Size: {summary['model_info']['model_size_mb']:.1f} MB")
    
    # Run inference
    print("\n🔍 Running inference on demo data...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    predictions = []
    confidences = []
    
    with torch.no_grad():
        for i in range(0, len(images), 4):  # Process in batches of 4
            batch_images = images[i:i+4]
            
            # Convert to tensor
            batch_tensor = torch.tensor(batch_images, dtype=torch.float32).to(device)
            
            # Forward pass
            outputs = model(batch_tensor, training=False)
            
            predictions.extend(outputs['predicted_classes'].cpu().numpy())
            confidences.extend(outputs['confidence'].cpu().numpy())
    
    # Show results
    print(f"\n📋 Demo Results:")
    print("-" * 40)
    
    correct = 0
    for i in range(len(images)):
        true_label = class_names[labels[i]]
        pred_label = class_names[predictions[i]]
        confidence = confidences[i]
        
        status = "✅" if labels[i] == predictions[i] else "❌"
        correct += (labels[i] == predictions[i])
        
        print(f"Sample {i+1:2d}: {true_label:10s} → {pred_label:10s} ({confidence:.3f}) {status}")
    
    accuracy = correct / len(images)
    print(f"\n🎯 Demo Accuracy: {accuracy:.3f} ({correct}/{len(images)})")
    
    # Class distribution
    print(f"\n📊 Class Distribution:")
    for class_idx, class_name in enumerate(class_names):
        count = sum(1 for l in labels if l == class_idx)
        pred_count = sum(1 for p in predictions if p == class_idx)
        print(f"   {class_name:10s}: {count:2d} true, {pred_count:2d} predicted")
    
    print(f"\n🎉 Demo completed successfully!")
    print(f"🚀 Your L-AMRG-SSL framework is ready for real experiments!")

if __name__ == "__main__":
    run_demo()
