#!/usr/bin/env python3
"""
L-AMRG-SSL Real BraTS-MEN-RT Experiment - FIXED VERSION
Uses actual existing src code structure and transforms
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import nibabel as nib
from typing import List, Dict, Tuple, Optional

# Add src to path properly
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import from your actual src code
from src.core.lamrgssl import LAMRGSSL
from src.datasets.transforms import Compose, ToTensor, Normalize  # Use your actual transforms
from src.utils.evaluation_metrics import comprehensive_evaluation

class BraTSMENRTDataset:
    """Real BraTS-MEN-RT dataset loader for NIfTI files."""
    
    def __init__(self, data_dir: str, metadata_df: pd.DataFrame, split: str = 'train', 
                 transform=None, target_size: Tuple[int, int, int] = (128, 128, 128)):
        """
        Initialize BraTS-MEN-RT dataset.
        
        Args:
            data_dir: Path to BraTS2024-MEN-RT-TrainingData directory
            metadata_df: DataFrame with patient metadata
            split: 'train' or 'validate'
            transform: Data transformations
            target_size: Target volume size (D, H, W)
        """
        self.data_dir = Path(data_dir)
        self.metadata_df = metadata_df
        self.split = split
        self.transform = transform
        self.target_size = target_size
        
        # Filter metadata by split
        self.samples = self.metadata_df[
            self.metadata_df['Split'].str.lower() == split.lower()
        ].copy()
        
        # Find data directory structure
        train_dir = self.data_dir / "BraTS-MEN-RT-Train-v2"
        if not train_dir.exists():
            # Try alternative structure
            train_dir = self.data_dir
        
        self.train_dir = train_dir
        
        # Verify samples exist
        self.valid_samples = []
        for _, row in self.samples.iterrows():
            patient_id = row['BraTS ID']
            patient_dir = self.train_dir / patient_id
            
            if patient_dir.exists():
                # Check for required files
                t1c_file = patient_dir / f"{patient_id}_t1c.nii.gz"
                gtv_file = patient_dir / f"{patient_id}_gtv.nii.gz"
                
                if t1c_file.exists() and gtv_file.exists():
                    self.valid_samples.append(row)
                else:
                    print(f"⚠️  Missing files for {patient_id}")
            else:
                print(f"⚠️  Directory not found: {patient_dir}")
        
        print(f"📊 Found {len(self.valid_samples)} valid {split} samples")
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        """Get a sample from the dataset."""
        row = self.valid_samples[idx]
        patient_id = row['BraTS ID']
        patient_dir = self.train_dir / patient_id
        
        # Load T1CE volume (contrast enhanced)
        t1c_path = patient_dir / f"{patient_id}_t1c.nii.gz"
        gtv_path = patient_dir / f"{patient_id}_gtv.nii.gz"
        
        # Load volumes
        try:
            t1c_nii = nib.load(str(t1c_path))
            gtv_nii = nib.load(str(gtv_path))
            
            t1c_volume = t1c_nii.get_fdata().astype(np.float32)
            gtv_volume = gtv_nii.get_fdata().astype(np.float32)
            
        except Exception as e:
            print(f"❌ Error loading {patient_id}: {e}")
            # Return dummy data if loading fails
            t1c_volume = np.zeros(self.target_size, dtype=np.float32)
            gtv_volume = np.zeros(self.target_size, dtype=np.float32)
        
        # For BraTS-MEN-RT, we typically have only T1CE, so replicate for 4 channels
        # This simulates T1, T1CE, T2, FLAIR structure
        volume_4ch = np.stack([
            t1c_volume,  # T1 (approximated)
            t1c_volume,  # T1CE (actual)
            t1c_volume * 0.8,  # T2 (approximated)
            t1c_volume * 0.6   # FLAIR (approximated)
        ], axis=0)  # Shape: (4, D, H, W)
        
        # Resize to target size if needed
        original_shape = volume_4ch.shape[1:]
        if original_shape != self.target_size:
            volume_4ch = self.resize_volume(volume_4ch, self.target_size)
            gtv_volume = self.resize_volume_single(gtv_volume, self.target_size)
        
        # Get label from metadata
        grade = row.get('Grade', np.nan)
        if pd.isna(grade):
            label = 0  # Unknown/missing grade
        else:
            label = int(grade) - 1  # Convert to 0-based (Grade 1->0, 2->1, 3->2)
            label = max(0, min(label, 2))  # Clamp to [0, 2]
        
        # Create sample dictionary
        sample = {
            'image': volume_4ch,
            'gtv': gtv_volume,
            'label': label,
            'grade': row.get('Grade', 0),
            'patient_id': patient_id,
            'age': row.get('Age', 0),
            'sex': row.get('Sex', 'U'),
            'resolution': (
                row.get('T1c x-resolution (mm)', 1.0),
                row.get('T1c y-resolution (mm)', 1.0), 
                row.get('T1c Slice Thickness (mm)', 1.0)
            )
        }
        
        # Apply transforms
        if self.transform:
            sample = self.transform(sample)
        
        return sample
    
    def resize_volume(self, volume: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
        """Resize 4-channel volume to target size."""
        import torch.nn.functional as F
        
        # Convert to tensor
        volume_tensor = torch.from_numpy(volume).unsqueeze(0)  # Add batch dim
        
        # Resize
        resized = F.interpolate(
            volume_tensor, 
            size=target_size, 
            mode='trilinear', 
            align_corners=False
        )
        
        return resized.squeeze(0).numpy()
    
    def resize_volume_single(self, volume: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
        """Resize single channel volume to target size."""
        import torch.nn.functional as F
        
        # Convert to tensor and add channel dim
        volume_tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
        
        # Resize
        resized = F.interpolate(
            volume_tensor, 
            size=target_size, 
            mode='trilinear', 
            align_corners=False
        )
        
        return resized.squeeze(0).squeeze(0).numpy()

class CustomToTensor:
    """Convert specific keys to tensors, compatible with your transforms."""
    
    def __init__(self, keys: List[str] = ['image', 'gtv']):
        self.keys = keys
    
    def __call__(self, sample: Dict[str, any]) -> Dict[str, any]:
        for key in self.keys:
            if key in sample:
                value = sample[key]
                if isinstance(value, np.ndarray):
                    sample[key] = torch.from_numpy(value).float()
        return sample

class RealBraTSMENRTExperiment:
    """Experiment runner for real BraTS-MEN-RT data."""
    
    def __init__(self, 
                 data_dir: str, 
                 metadata_file: str, 
                 target_size: Tuple[int, int, int] = (96, 96, 96)):
        """Initialize experiment with real data paths."""
        self.data_dir = Path(data_dir)
        self.metadata_file = metadata_file
        self.target_size = target_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load metadata
        try:
            self.metadata = pd.read_excel(metadata_file)
            print(f"📊 Loaded metadata for {len(self.metadata)} patients")
        except Exception as e:
            raise RuntimeError(f"Failed to load metadata: {e}")
        
        # Create timestamp for experiment
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = Path(f"results/brats_men_rt_{self.timestamp}")
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze_dataset(self):
        """Analyze the real dataset."""
        print("🔍 Real BraTS-MEN-RT Dataset Analysis")
        print("=" * 50)
        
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
        
        return {
            'total_patients': total_patients,
            'train_patients': train_patients,
            'val_patients': val_patients,
            'grade_distribution': grade_dist.to_dict(),
            'missing_grades_pct': (missing_grades/total_patients)*100
        }
    
    def setup_datasets(self):
        """Setup train and validation datasets with proper transforms."""
        
        # Define transforms using YOUR existing classes (no keys parameter for Normalize)
        transforms = Compose([
            CustomToTensor(keys=['image', 'gtv']),  # Custom tensor conversion
            Normalize(method='z_score', per_channel=True)  # Your existing Normalize class
        ])
        
        # Create datasets
        train_dataset = BraTSMENRTDataset(
            data_dir=self.data_dir,
            metadata_df=self.metadata,
            split='train',
            transform=transforms,
            target_size=self.target_size
        )
        
        val_dataset = BraTSMENRTDataset(
            data_dir=self.data_dir,
            metadata_df=self.metadata,
            split='validate',
            transform=transforms,
            target_size=self.target_size
        )
        
        return train_dataset, val_dataset
    
    def setup_model(self):
        """Setup L-AMRG-SSL model."""
        print("🏗️  Setting up L-AMRG-SSL model...")
        
        model = LAMRGSSL(
            input_channels=4,
            num_classes=3,  # Grades 1, 2, 3 (0-based: 0, 1, 2)
            base_channels=32
        )
        
        model.to(self.device)
        model.eval()  # Set to evaluation mode
        
        # Model summary
        try:
            summary = model.get_model_summary()
            print(f"📊 Model: {summary['model_info']['total_parameters']:,} parameters")
            print(f"💾 Size: {summary['model_info']['model_size_mb']:.1f} MB")
        except Exception as e:
            print(f"⚠️  Could not get model summary: {e}")
            summary = {'model_info': {'total_parameters': 0, 'model_size_mb': 0}}
        
        print(f"🔧 Device: {self.device}")
        
        return model, summary
    
    def run_inference_experiment(self):
        """Run inference experiment on real data."""
        print("🧠 L-AMRG-SSL Real BraTS-MEN-RT Experiment")
        print("=" * 60)
        
        # Analyze dataset
        dataset_stats = self.analyze_dataset()
        
        # Setup datasets
        print("\n📁 Setting up datasets...")
        train_dataset, val_dataset = self.setup_datasets()
        
        if len(train_dataset) == 0 and len(val_dataset) == 0:
            raise RuntimeError("No valid samples found! Check data paths.")
        
        # Use validation set if available, otherwise train set
        test_dataset = val_dataset if len(val_dataset) > 0 else train_dataset
        dataset_name = "validation" if len(val_dataset) > 0 else "training"
        
        print(f"📊 Using {dataset_name} set with {len(test_dataset)} samples")
        
        # Setup model
        model, model_summary = self.setup_model()
        
        # Run inference
        print(f"\n🔍 Running L-AMRG-SSL inference...")
        
        results = []
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for i in range(min(len(test_dataset), 15)):  # Limit for memory
                try:
                    print(f"   Processing sample {i+1}/{min(len(test_dataset), 15)}...")
                    
                    sample = test_dataset[i]
                    
                    # Get image and label
                    if isinstance(sample, dict):
                        image = sample['image']
                        label = sample['label']
                        patient_id = sample.get('patient_id', f'unknown_{i}')
                        grade = sample.get('grade', 0)
                        resolution = sample.get('resolution', (1.0, 1.0, 1.0))
                    else:
                        image, label = sample
                        patient_id = f'sample_{i}'
                        grade = label + 1
                        resolution = (1.0, 1.0, 1.0)
                    
                    # Ensure tensor format
                    if not torch.is_tensor(image):
                        image = torch.tensor(image, dtype=torch.float32)
                    if not torch.is_tensor(label):
                        label = torch.tensor(label, dtype=torch.long)
                    
                    # Add batch dimension and move to device
                    image_batch = image.unsqueeze(0).to(self.device)
                    
                    print(f"     Image shape: {image_batch.shape}")
                    
                    # Forward pass
                    outputs = model(image_batch, training=False)
                    
                    # Extract results
                    pred_class = outputs['predicted_classes'][0].cpu().item()
                    confidence = outputs['confidence'][0].cpu().item()
                    probabilities = outputs['predictions'][0].cpu()
                    
                    # Store results
                    result = {
                        'sample_idx': i,
                        'patient_id': patient_id,
                        'true_label': label.item(),
                        'true_grade': grade,
                        'predicted_class': pred_class,
                        'predicted_grade': pred_class + 1,
                        'confidence': confidence,
                        'resolution': resolution,
                        'resolution_used': outputs.get('resolution_used', 'unknown'),
                        'correct': pred_class == label.item()
                    }
                    
                    results.append(result)
                    all_predictions.append(pred_class)
                    all_labels.append(label.item())
                    all_probabilities.append(probabilities)
                    
                    status = "✅" if result['correct'] else "❌"
                    print(f"     Result: Grade {grade} → {pred_class+1} ({confidence:.3f}) {status}")
                
                except Exception as e:
                    print(f"❌ Error processing sample {i}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
        
        if len(results) == 0:
            raise RuntimeError("No samples processed successfully!")
        
        # Calculate metrics
        correct_predictions = sum(r['correct'] for r in results)
        total_predictions = len(results)
        overall_accuracy = correct_predictions / total_predictions
        avg_confidence = np.mean([r['confidence'] for r in results])
        
        print(f"\n📊 Experiment Results:")
        print(f"   Overall Accuracy: {overall_accuracy:.3f} ({correct_predictions}/{total_predictions})")
        print(f"   Average Confidence: {avg_confidence:.3f}")
        
        # Grade-wise performance
        print(f"\n🏥 Performance by Tumor Grade:")
        grade_performance = {}
        for result in results:
            true_grade = result['true_grade']
            if true_grade not in grade_performance:
                grade_performance[true_grade] = {'correct': 0, 'total': 0}
            
            grade_performance[true_grade]['total'] += 1
            if result['correct']:
                grade_performance[true_grade]['correct'] += 1
        
        for grade in sorted(grade_performance.keys()):
            if grade > 0:  # Skip unknown grades (0)
                perf = grade_performance[grade]
                grade_accuracy = perf['correct'] / perf['total'] if perf['total'] > 0 else 0
                print(f"   Grade {grade}: {grade_accuracy:.3f} ({perf['correct']}/{perf['total']})")
        
        # Create final results
        experiment_results = {
            'experiment_info': {
                'timestamp': self.timestamp,
                'device': str(self.device),
                'model': 'L-AMRG-SSL',
                'dataset': 'BraTS-MEN-RT (Real)',
                'target_size': self.target_size,
                'samples_processed': len(results)
            },
            'dataset_stats': dataset_stats,
            'model_info': model_summary,
            'performance_metrics': {
                'overall_accuracy': overall_accuracy,
                'average_confidence': avg_confidence,
                'total_samples': total_predictions,
                'correct_predictions': correct_predictions
            },
            'grade_performance': {
                f'grade_{grade}': {
                    'accuracy': perf['correct'] / perf['total'] if perf['total'] > 0 else 0,
                    'samples': perf['total']
                } for grade, perf in grade_performance.items() if grade > 0
            },
            'detailed_results': results
        }
        
        # Save results
        results_file = self.results_dir / "experiment_results.json"
        with open(results_file, 'w') as f:
            json.dump(experiment_results, f, indent=2, default=str)
        
        print(f"\n✅ Experiment completed successfully!")
        print(f"📁 Results saved to: {results_file}")
        
        return experiment_results

def main():
    """Main experiment entry point."""
    
    # Data paths - UPDATE THESE TO MATCH YOUR SYSTEM
    data_dir = "/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-TrainingData"
    metadata_file = "/media/rage/New Volume/AutumnThesis/L-AMRG-SSL/Meningioma radiotherapy supplementary clinical data and imaging parameters for training and validation sets.xlsx"
    
    # Verify paths exist
    if not Path(data_dir).exists():
        print(f"❌ Data directory not found: {data_dir}")
        print("Please update the data_dir path in the script")
        return
    
    if not Path(metadata_file).exists():
        print(f"❌ Metadata file not found: {metadata_file}")
        print("Please ensure the Excel file is in the current directory")
        return
    
    try:
        # Initialize and run experiment
        experiment = RealBraTSMENRTExperiment(
            data_dir=data_dir,
            metadata_file=metadata_file,
            target_size=(64, 64, 64)  # Smaller size for memory efficiency
        )
        
        results = experiment.run_inference_experiment()
        
        print(f"\n🎉 L-AMRG-SSL successfully processed real BraTS-MEN-RT data!")
        print(f"🧠 Multi-resolution meningioma analysis complete!")
        
    except Exception as e:
        print(f"❌ Experiment failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
