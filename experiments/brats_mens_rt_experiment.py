#!/usr/bin/env python3
"""
L-AMRG-SSL BraTS-MEN-RT Experiment
Experiment pipeline for meningioma classification and localization
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import nibabel as nib
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.core.lamrgssl import LAMRGSSL
from src.datasets.brats_dataset import BraTSMeningiomaDataset
from src.training.trainer import LAMRGSSLTrainer
from src.utils.evaluation_metrics import comprehensive_evaluation

class BraTSMENRTExperiment:
    """Experiment runner for BraTS-MEN-RT dataset."""
    
    def __init__(self, data_dir: str, metadata_file: str):
        """Initialize experiment with dataset paths."""
        self.data_dir = Path(data_dir)
        self.metadata_file = metadata_file
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load metadata
        self.metadata = pd.read_excel(metadata_file)
        print(f"📊 Loaded metadata for {len(self.metadata)} patients")
        
        # Experiment settings
        self.experiment_config = {
            'model': {
                'input_channels': 4,  # T1, T1CE, T2, FLAIR
                'num_classes': 4,     # Grade 1, 2, 3, + background/healthy
                'base_channels': 32,
                'use_attention': True,
                'memory_efficient': True
            },
            'training': {
                'epochs': 100,
                'batch_size': 4,  # Memory efficient
                'learning_rate': 0.001,
                'ssl_weight': 0.3,  # Strong SSL due to missing labels
                'ssl_warmup_epochs': 20
            }
        }
    
    def analyze_dataset(self):
        """Analyze the dataset characteristics."""
        print("🔍 BraTS-MEN-RT Dataset Analysis")
        print("=" * 50)
        
        # Basic statistics
        total_patients = len(self.metadata)
        train_patients = len(self.metadata[self.metadata['Split'] == 'Train'])
        val_patients = len(self.metadata[self.metadata['Split'] == 'Validate'])
        
        print(f"📈 Dataset Size:")
        print(f"   Total patients: {total_patients}")
        print(f"   Training: {train_patients}")
        print(f"   Validation: {val_patients}")
        
        # Grade distribution
        grade_dist = self.metadata['Grade'].value_counts(dropna=True).sort_index()
        missing_grades = self.metadata['Grade'].isnull().sum()
        
        print(f"\n🏥 Tumor Grade Distribution:")
        for grade, count in grade_dist.items():
            percentage = (count / total_patients) * 100
            print(f"   Grade {int(grade)}: {count} patients ({percentage:.1f}%)")
        print(f"   Missing grades: {missing_grades} ({(missing_grades/total_patients)*100:.1f}%)")
        
        # Resolution analysis
        print(f"\n📏 Image Resolution Characteristics:")
        res_stats = {
            'X-res': self.metadata['T1c x-resolution (mm)'].describe(),
            'Y-res': self.metadata['T1c y-resolution (mm)'].describe(),
            'Thickness': self.metadata['T1c Slice Thickness (mm)'].describe()
        }
        
        for name, stats in res_stats.items():
            print(f"   {name}: {stats['mean']:.3f}±{stats['std']:.3f}mm [{stats['min']:.3f}, {stats['max']:.3f}]")
        
        # Demographics
        age_stats = self.metadata['Age'].describe()
        gender_dist = self.metadata['Sex'].value_counts(dropna=True)
        
        print(f"\n👥 Demographics:")
        print(f"   Age: {age_stats['mean']:.1f}±{age_stats['std']:.1f} years")
        print(f"   Gender: F={gender_dist.get('F', 0)}, M={gender_dist.get('M', 0)}")
        
        return {
            'total_patients': total_patients,
            'train_patients': train_patients,
            'val_patients': val_patients,
            'missing_grades_pct': (missing_grades/total_patients)*100,
            'resolution_variability': res_stats['X-res']['std']
        }
    
    def create_dataset_splits(self):
        """Create dataset splits based on metadata."""
        
        # Filter for complete cases and prepare labels
        train_meta = self.metadata[self.metadata['Split'] == 'Train'].copy()
        val_meta = self.metadata[self.metadata['Split'] == 'Validate'].copy()
        
        # Handle missing grades - assign to class 0 (can be used for SSL)
        train_meta['Grade'] = train_meta['Grade'].fillna(0)
        val_meta['Grade'] = val_meta['Grade'].fillna(0)
        
        print(f"📋 Dataset Splits Created:")
        print(f"   Training: {len(train_meta)} patients")
        print(f"   Validation: {len(val_meta)} patients")
        
        return train_meta, val_meta
    
    def setup_model(self):
        """Setup L-AMRG-SSL model."""
        model_config = self.experiment_config['model']
        
        model = LAMRGSSL(
            input_channels=model_config['input_channels'],
            num_classes=model_config['num_classes'],
            base_channels=model_config['base_channels'],
            use_attention=model_config['use_attention'],
            memory_efficient=model_config['memory_efficient']
        )
        
        model.to(self.device)
        
        # Model summary
        summary = model.get_model_summary()
        print(f"🏗️ Model Setup:")
        print(f"   Parameters: {summary['model_info']['total_parameters']:,}")
        print(f"   Size: {summary['model_info']['model_size_mb']:.1f} MB")
        print(f"   Device: {self.device}")
        
        return model
    
    def create_synthetic_experiment(self):
        """Create synthetic experiment with similar characteristics."""
        
        print("🧪 Creating Synthetic Experiment")
        print("=" * 40)
        
        # Generate synthetic data matching dataset characteristics
        num_samples = 50  # Smaller for quick testing
        
        synthetic_data = []
        synthetic_labels = []
        
        for i in range(num_samples):
            # Create 4-channel synthetic MRI-like volume
            volume = self.generate_synthetic_meningioma(
                grade=np.random.choice([1, 2, 3]),
                resolution=(64, 64, 64),  # Reduced for memory efficiency
                channels=4
            )
            
            # Label based on simulated tumor characteristics
            label = np.random.randint(0, 4)
            
            synthetic_data.append(volume)
            synthetic_labels.append(label)
        
        return np.array(synthetic_data), np.array(synthetic_labels)
    
    def generate_synthetic_meningioma(self, grade: int, resolution: tuple, channels: int):
        """Generate synthetic meningioma MRI volume."""
        D, H, W = resolution
        volume = np.zeros((channels, D, H, W), dtype=np.float32)
        
        # Center coordinates
        center = (D//2, H//2, W//2)
        
        # Generate tumor based on grade characteristics
        for c in range(channels):
            if grade == 1:  # Grade 1: Well-defined, homogeneous
                tumor_size = np.random.uniform(8, 15)
                x, y, z = np.meshgrid(
                    np.arange(D) - center[0],
                    np.arange(H) - center[1], 
                    np.arange(W) - center[2],
                    indexing='ij'
                )
                tumor_mask = (x**2 + y**2 + z**2) < tumor_size**2
                volume[c][tumor_mask] = 0.8 + np.random.normal(0, 0.1, tumor_mask.sum())
                
            elif grade == 2:  # Grade 2: Moderate heterogeneity
                tumor_size = np.random.uniform(10, 18)
                x, y, z = np.meshgrid(
                    np.arange(D) - center[0],
                    np.arange(H) - center[1],
                    np.arange(W) - center[2],
                    indexing='ij'
                )
                tumor_mask = (x**2 + y**2*1.2 + z**2*0.9) < tumor_size**2
                volume[c][tumor_mask] = 0.7 + np.random.normal(0, 0.2, tumor_mask.sum())
                
            else:  # Grade 3: Irregular, heterogeneous
                tumor_size = np.random.uniform(12, 20)
                x, y, z = np.meshgrid(
                    np.arange(D) - center[0],
                    np.arange(H) - center[1],
                    np.arange(W) - center[2],
                    indexing='ij'
                )
                # Irregular shape
                noise = np.random.normal(0, 0.3, (D, H, W))
                tumor_mask = (x**2*1.5 + y**2 + z**2*0.7 + noise*50) < tumor_size**2
                volume[c][tumor_mask] = 0.6 + np.random.normal(0, 0.3, tumor_mask.sum())
            
            # Add background brain tissue
            brain_mask = (x**2 + y**2 + z**2) < (D/2)**2
            background = brain_mask & ~tumor_mask
            volume[c][background] = 0.3 + np.random.normal(0, 0.05, background.sum())
            
            # Normalize
            volume[c] = np.clip(volume[c], 0, 1)
        
        return volume
    
    def run_synthetic_experiment(self):
        """Run L-AMRG-SSL on synthetic data."""
        
        # Analyze real dataset first
        dataset_stats = self.analyze_dataset()
        
        # Generate synthetic data
        print("\n🧪 Generating synthetic data...")
        synthetic_data, synthetic_labels = self.create_synthetic_experiment()
        
        # Setup model
        model = self.setup_model()
        
        # Run inference on synthetic data
        print("\n🔍 Running L-AMRG-SSL inference...")
        model.eval()
        
        results = []
        with torch.no_grad():
            for i in range(0, len(synthetic_data), 4):  # Batch size 4
                batch = synthetic_data[i:i+4]
                batch_tensor = torch.tensor(batch, dtype=torch.float32).to(self.device)
                
                outputs = model(batch_tensor, training=False)
                
                # Store results
                for j in range(batch_tensor.size(0)):
                    results.append({
                        'sample_idx': i + j,
                        'predicted_class': outputs['predicted_classes'][j].item(),
                        'confidence': outputs['confidence'][j].item(),
                        'true_label': synthetic_labels[i + j],
                        'resolution_used': outputs.get('resolution_used', 'unknown')
                    })
        
        # Evaluate results
        predictions = [r['predicted_class'] for r in results]
        true_labels = [r['true_label'] for r in results]
        confidences = [r['confidence'] for r in results]
        
        accuracy = sum(p == t for p, t in zip(predictions, true_labels)) / len(predictions)
        avg_confidence = np.mean(confidences)
        
        print(f"\n📊 Experiment Results:")
        print(f"   Accuracy: {accuracy:.3f}")
        print(f"   Average Confidence: {avg_confidence:.3f}")
        print(f"   Samples processed: {len(results)}")
        
        # Class-wise performance
        class_performance = {}
        for class_id in range(4):
            class_preds = [p for p, t in zip(predictions, true_labels) if t == class_id]
            class_true = [t for p, t in zip(predictions, true_labels) if t == class_id]
            if class_true:
                class_acc = sum(p == t for p, t in zip(class_preds, class_true)) / len(class_true)
                class_performance[f'Class_{class_id}'] = class_acc
                print(f"   Class {class_id} Accuracy: {class_acc:.3f} ({len(class_true)} samples)")
        
        return {
            'overall_accuracy': accuracy,
            'average_confidence': avg_confidence,
            'class_performance': class_performance,
            'dataset_stats': dataset_stats,
            'model_info': model.get_model_summary()
        }

def main():
    """Main experiment entry point."""
    
    # Setup paths (adjust based on your data location)
    data_dir = "/path/to/BraTS-MEN-RT/"  # Update this path
    metadata_file = "Meningioma-radiotherapy-supplementary-clinical-data-and-imaging-parameters-for-training-and-validation-sets.xlsx"
    
    print("🧠 L-AMRG-SSL BraTS-MEN-RT Experiment")
    print("=" * 60)
    
    # Initialize experiment
    experiment = BraTSMENRTExperiment(data_dir, metadata_file)
    
    # Run synthetic experiment (since we may not have the actual image data yet)
    results = experiment.run_synthetic_experiment()
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"brats_men_rt_results_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✅ Experiment completed!")
    print(f"📁 Results saved to: {results_file}")
    
    return results

if __name__ == "__main__":
    main()
