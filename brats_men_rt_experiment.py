#!/usr/bin/env python3
"""
L-AMRG-SSL Real BraTS-MEN-RT Experiment
Using actual NIfTI medical imaging data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import nibabel as nib
from pathlib import Path
import json
import glob
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt

class BraTSMeningiomaDataset:
    """Dataset loader for BraTS-MEN-RT meningioma data."""
    
    def __init__(self, data_dir, metadata_df, split='Train', target_size=(128, 128, 128)):
        """
        Initialize BraTS meningioma dataset.
        
        Args:
            data_dir: Path to BraTS data directory
            metadata_df: DataFrame with patient metadata
            split: 'Train' or 'Validate'
            target_size: Target volume size for resizing
        """
        self.data_dir = Path(data_dir)
        self.metadata_df = metadata_df
        self.split = split
        self.target_size = target_size
        
        # Filter metadata for this split
        self.split_data = metadata_df[metadata_df['Split'] == split].copy()
        self.patient_ids = self.split_data['BraTS ID'].tolist()
        
        print(f"📊 {split} Dataset: {len(self.patient_ids)} patients")
        
    def __len__(self):
        return len(self.patient_ids)
    
    def load_patient_data(self, patient_id):
        """Load MRI and segmentation data for a patient."""
        
        # Find patient directory
        patient_dirs = list(self.data_dir.rglob(f"*{patient_id}"))
        if not patient_dirs:
            raise FileNotFoundError(f"Patient directory not found for {patient_id}")
        
        patient_dir = patient_dirs[0]
        
        # Look for available modalities
        modality_files = {
            't1c': list(patient_dir.glob(f"*_t1c.nii.gz")),
            't1': list(patient_dir.glob(f"*_t1.nii.gz")),
            't2': list(patient_dir.glob(f"*_t2.nii.gz")),
            'flair': list(patient_dir.glob(f"*_flair.nii.gz")),
            'gtv': list(patient_dir.glob(f"*_gtv.nii.gz"))
        }
        
        # Load available modalities
        volumes = {}
        for modality, files in modality_files.items():
            if files:
                nii_img = nib.load(str(files[0]))
                volume = nii_img.get_fdata().astype(np.float32)
                volumes[modality] = volume
        
        return volumes
    
    def preprocess_volume(self, volume, target_size=None):
        """Preprocess a single volume."""
        if target_size is None:
            target_size = self.target_size
        
        # Normalize intensity (z-score normalization)
        if volume.std() > 0:
            volume = (volume - volume.mean()) / volume.std()
        
        # Clip outliers
        volume = np.clip(volume, -3, 3)
        
        # Normalize to [0, 1]
        volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)
        
        # Resize if needed
        if volume.shape != target_size:
            # Simple nearest neighbor resizing for this example
            # In production, you'd want more sophisticated resampling
            from scipy.ndimage import zoom
            
            zoom_factors = [t/s for t, s in zip(target_size, volume.shape)]
            volume = zoom(volume, zoom_factors, order=1)
        
        return volume
    
    def __getitem__(self, idx):
        """Get a patient's data."""
        patient_id = self.patient_ids[idx]
        
        try:
            # Load patient data
            volumes = self.load_patient_data(patient_id)
            
            # Get metadata
            patient_meta = self.split_data[self.split_data['BraTS ID'] == patient_id].iloc[0]
            
            # Prepare input channels
            input_channels = []
            available_modalities = []
            
            # Add available modalities in order of preference
            for modality in ['t1c', 't1', 't2', 'flair']:
                if modality in volumes:
                    processed_vol = self.preprocess_volume(volumes[modality])
                    input_channels.append(processed_vol)
                    available_modalities.append(modality)
            
            # If we have fewer than 4 channels, pad with zeros or duplicate
            while len(input_channels) < 4:
                if input_channels:
                    # Duplicate last available channel
                    input_channels.append(input_channels[-1].copy())
                else:
                    # Create zero channel
                    input_channels.append(np.zeros(self.target_size, dtype=np.float32))
            
            # Stack channels [C, D, H, W]
            image = np.stack(input_channels[:4], axis=0)
            
            # Process segmentation if available
            if 'gtv' in volumes:
                segmentation = self.preprocess_volume(volumes['gtv'])
                # Convert to binary
                segmentation = (segmentation > 0.5).astype(np.float32)
            else:
                segmentation = np.zeros(self.target_size, dtype=np.float32)
            
            # Get label (grade)
            grade = patient_meta.get('Grade', np.nan)
            if pd.isna(grade):
                # Use presence of tumor as binary classification
                label = 1 if 'gtv' in volumes and volumes['gtv'].max() > 0 else 0
            else:
                # Convert grade to class (Grade 1->0, Grade 2->1, Grade 3->2, No grade->3)
                label = int(grade - 1) if grade in [1, 2, 3] else 3
            
            return {
                'patient_id': patient_id,
                'image': torch.tensor(image, dtype=torch.float32),
                'segmentation': torch.tensor(segmentation, dtype=torch.float32),
                'label': torch.tensor(label, dtype=torch.long),
                'grade': grade,
                'available_modalities': available_modalities,
                'metadata': patient_meta.to_dict()
            }
            
        except Exception as e:
            print(f"Error loading patient {patient_id}: {e}")
            # Return dummy data to keep training stable
            return {
                'patient_id': patient_id,
                'image': torch.zeros(4, *self.target_size, dtype=torch.float32),
                'segmentation': torch.zeros(self.target_size, dtype=torch.float32),
                'label': torch.tensor(0, dtype=torch.long),
                'grade': np.nan,
                'available_modalities': [],
                'metadata': {}
            }

# Use the same SimpleLAMRGSSL from before
class SimpleLAMRGSSL(nn.Module):
    """Simplified L-AMRG-SSL model for real data."""
    
    def __init__(self, input_channels=4, num_classes=4, base_channels=32):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        
        # Multi-resolution encoder branches
        self.encoder_64 = nn.Sequential(
            nn.Conv3d(input_channels, base_channels, 3, padding=1),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels, base_channels*2, 3, stride=2, padding=1),
            nn.BatchNorm3d(base_channels*2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((8, 8, 8))
        )
        
        self.encoder_32 = nn.Sequential(
            nn.Conv3d(input_channels, base_channels, 3, padding=1),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((4, 4, 4))
        )
        
        # Feature fusion
        feature_dim = base_channels*2 * 8*8*8 + base_channels * 4*4*4
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # Segmentation head (optional)
        self.seg_head = nn.Sequential(
            nn.ConvTranspose3d(base_channels*2, base_channels, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x, return_features=False):
        batch_size = x.size(0)
        
        # Multi-resolution processing
        # Branch 1: Full resolution -> downsample to 64
        if x.shape[-1] > 64:
            x_64 = F.interpolate(x, size=(64, 64, 64), mode='trilinear', align_corners=False)
        else:
            x_64 = x
            
        features_64 = self.encoder_64(x_64)  # -> [B, 64, 8, 8, 8]
        
        # Branch 2: Downsample to 32
        x_32 = F.interpolate(x, size=(32, 32, 32), mode='trilinear', align_corners=False)
        features_32 = self.encoder_32(x_32)  # -> [B, 32, 4, 4, 4]
        
        # Flatten features
        features_64_flat = features_64.flatten(1)
        features_32_flat = features_32.flatten(1)
        
        # Fusion
        fused_features = torch.cat([features_64_flat, features_32_flat], dim=1)
        fused_features = self.fusion(fused_features)
        
        # Classification
        logits = self.classifier(fused_features)
        predictions = torch.softmax(logits, dim=1)
        predicted_classes = torch.argmax(predictions, dim=1)
        confidence = torch.max(predictions, dim=1)[0]
        
        outputs = {
            'predictions': predictions,
            'logits': logits,
            'predicted_classes': predicted_classes,
            'confidence': confidence,
            'features': fused_features
        }
        
        if return_features:
            outputs['raw_features_64'] = features_64
            outputs['raw_features_32'] = features_32
        
        return outputs

class RealBraTSExperiment:
    """Experiment with real BraTS-MEN-RT data."""
    
    def __init__(self, data_dir, metadata_file):
        """Initialize experiment with real data paths."""
        self.data_dir = Path(data_dir)
        self.metadata_file = metadata_file
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load metadata
        try:
            self.metadata = pd.read_excel(metadata_file)
            print(f"📊 Loaded metadata for {len(self.metadata)} patients")
        except Exception as e:
            print(f"❌ Error loading metadata: {e}")
            raise
    
    def explore_dataset_structure(self):
        """Explore the actual dataset structure."""
        print("🔍 Exploring Dataset Structure")
        print("=" * 50)
        
        # Find all patient directories
        patient_dirs = list(self.data_dir.rglob("BraTS-MEN-RT-*"))
        print(f"Found {len(patient_dirs)} patient directories")
        
        # Analyze file types and modalities
        modality_counts = {}
        file_types = set()
        
        for patient_dir in patient_dirs[:5]:  # Check first 5 patients
            print(f"\n📁 {patient_dir.name}:")
            files = list(patient_dir.glob("*.nii.gz"))
            
            for file in files:
                file_types.add(file.suffix)
                
                # Extract modality from filename
                filename = file.name.lower()
                if 't1c' in filename:
                    modality = 't1c'
                elif 't1' in filename and 't1c' not in filename:
                    modality = 't1'
                elif 't2' in filename:
                    modality = 't2'
                elif 'flair' in filename:
                    modality = 'flair'
                elif 'gtv' in filename or 'seg' in filename:
                    modality = 'segmentation'
                else:
                    modality = 'unknown'
                
                modality_counts[modality] = modality_counts.get(modality, 0) + 1
                print(f"   {file.name} -> {modality}")
                
                # Check file size and shape
                try:
                    nii_img = nib.load(str(file))
                    shape = nii_img.shape
                    print(f"      Shape: {shape}, Size: {file.stat().st_size / 1024 / 1024:.1f} MB")
                except Exception as e:
                    print(f"      Error reading: {e}")
        
        print(f"\n📊 Modality Summary:")
        for modality, count in sorted(modality_counts.items()):
            print(f"   {modality}: {count} files")
        
        return modality_counts, file_types
    
    def run_real_data_experiment(self, num_patients=10):
        """Run experiment on real BraTS data."""
        
        print("🧠 L-AMRG-SSL Real BraTS-MEN-RT Experiment")
        print("=" * 60)
        
        # Explore dataset structure
        modality_counts, file_types = self.explore_dataset_structure()
        
        # Create datasets
        print(f"\n📋 Creating Datasets...")
        
        train_dataset = BraTSMeningiomaDataset(
            data_dir=self.data_dir,
            metadata_df=self.metadata,
            split='Train',
            target_size=(64, 64, 64)  # Smaller for memory efficiency
        )
        
        val_dataset = BraTSMeningiomaDataset(
            data_dir=self.data_dir,
            metadata_df=self.metadata,
            split='Validate',
            target_size=(64, 64, 64)
        )
        
        print(f"   Training samples: {len(train_dataset)}")
        print(f"   Validation samples: {len(val_dataset)}")
        
        # Setup model
        print(f"\n🏗️  Setting up L-AMRG-SSL model...")
        model = SimpleLAMRGSSL(input_channels=4, num_classes=4, base_channels=32)
        model.to(self.device)
        model.eval()
        
        # Model summary
        total_params = sum(p.numel() for p in model.parameters())
        model_size_mb = total_params * 4 / (1024 * 1024)
        print(f"📊 Model: {total_params:,} parameters ({model_size_mb:.1f} MB)")
        print(f"🔧 Device: {self.device}")
        
        # Run inference on subset of data
        print(f"\n🔍 Running inference on real data...")
        
        results = []
        modality_usage = {}
        
        # Test on limited number of patients
        test_datasets = [
            ('train', train_dataset, min(num_patients//2, len(train_dataset))),
            ('val', val_dataset, min(num_patients//2, len(val_dataset)))
        ]
        
        with torch.no_grad():
            for split_name, dataset, num_samples in test_datasets:
                print(f"\n   Processing {split_name} data ({num_samples} samples)...")
                
                for i in range(num_samples):
                    try:
                        # Load sample
                        sample = dataset[i]
                        
                        # Move to device
                        image = sample['image'].unsqueeze(0).to(self.device)  # Add batch dimension
                        true_label = sample['label'].item()
                        patient_id = sample['patient_id']
                        available_modalities = sample['available_modalities']
                        
                        # Forward pass
                        outputs = model(image)
                        
                        predicted_class = outputs['predicted_classes'][0].item()
                        confidence = outputs['confidence'][0].item()
                        
                        # Track modality usage
                        modality_key = '_'.join(sorted(available_modalities)) if available_modalities else 'none'
                        modality_usage[modality_key] = modality_usage.get(modality_key, 0) + 1
                        
                        # Store results
                        results.append({
                            'split': split_name,
                            'patient_id': patient_id,
                            'true_label': true_label,
                            'true_grade': sample['grade'],
                            'predicted_class': predicted_class,
                            'confidence': confidence,
                            'available_modalities': available_modalities,
                            'input_shape': tuple(image.shape),
                            'correct': predicted_class == true_label
                        })
                        
                        print(f"      {patient_id}: Grade {sample['grade']} -> Class {predicted_class} (conf: {confidence:.3f}) {'✓' if predicted_class == true_label else '✗'}")
                        
                    except Exception as e:
                        print(f"      Error processing sample {i}: {e}")
                        continue
        
        # Calculate metrics
        if results:
            predictions = [r['predicted_class'] for r in results]
            true_labels = [r['true_label'] for r in results]
            confidences = [r['confidence'] for r in results]
            
            accuracy = accuracy_score(true_labels, predictions)
            precision, recall, f1, _ = precision_recall_fscore_support(true_labels, predictions, average='weighted')
            
            print(f"\n📊 Real Data Results:")
            print(f"   Samples processed: {len(results)}")
            print(f"   Accuracy: {accuracy:.3f}")
            print(f"   Precision: {precision:.3f}")
            print(f"   Recall: {recall:.3f}")
            print(f"   F1-Score: {f1:.3f}")
            print(f"   Average confidence: {np.mean(confidences):.3f}")
            
            # Modality analysis
            print(f"\n🔬 Modality Usage:")
            for modalities, count in sorted(modality_usage.items()):
                percentage = (count / len(results)) * 100
                print(f"   {modalities or 'none'}: {count} samples ({percentage:.1f}%)")
            
            # Per-split performance
            for split in ['train', 'val']:
                split_results = [r for r in results if r['split'] == split]
                if split_results:
                    split_acc = sum(r['correct'] for r in split_results) / len(split_results)
                    print(f"   {split.capitalize()} accuracy: {split_acc:.3f} ({len(split_results)} samples)")
        else:
            print("❌ No results to analyze!")
            return None
        
        # Create summary
        experiment_results = {
            'experiment_info': {
                'timestamp': datetime.now().isoformat(),
                'device': str(self.device),
                'data_dir': str(self.data_dir),
                'model': 'SimpleLAMRGSSL',
                'dataset': 'BraTS-MEN-RT (Real Data)'
            },
            'dataset_info': {
                'total_patients_metadata': len(self.metadata),
                'train_samples': len(train_dataset),
                'val_samples': len(val_dataset),
                'modality_counts': modality_counts,
                'file_types': list(file_types)
            },
            'model_info': {
                'total_parameters': total_params,
                'model_size_mb': model_size_mb
            },
            'performance_metrics': {
                'samples_processed': len(results),
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'average_confidence': np.mean(confidences)
            },
            'modality_usage': modality_usage
        }
        
        return experiment_results, results

def main():
    """Main experiment entry point."""
    
    # Setup paths
    data_dir = r"/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT"
    metadata_file = r"Meningioma radiotherapy supplementary clinical data and imaging parameters for training and validation sets.xlsx"
    
    # Check if paths exist
    if not Path(data_dir).exists():
        print(f"❌ Data directory not found: {data_dir}")
        return
    
    if not Path(metadata_file).exists():
        print(f"❌ Metadata file not found: {metadata_file}")
        return
    
    # Run experiment
    experiment = RealBraTSExperiment(data_dir, metadata_file)
    experiment_results, detailed_results = experiment.run_real_data_experiment(num_patients=20)
    
    if experiment_results:
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"real_brats_men_rt_results_{timestamp}.json"
        
        with open(results_file, 'w') as f:
            json.dump(experiment_results, f, indent=2, default=str)
        
        print(f"\n✅ Real data experiment completed!")
        print(f"📁 Results saved to: {results_file}")
        print(f"🧠 L-AMRG-SSL successfully processed real meningioma MRI data!")
    
    return experiment_results

if __name__ == "__main__":
    main()
