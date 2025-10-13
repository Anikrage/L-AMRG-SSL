"""

BraTS Dataset Implementation for L-AMRG-SSL

Specialized dataset classes for BraTS brain tumor data.

"""

import os
import torch
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
import logging
from pathlib import Path
import json
import pickle
from abc import ABC, abstractmethod
import warnings

# Import local utilities

from src.utils.data_preprocessing import BraTSPreprocessor

from .transforms import Compose, ToTensor

class BaseBraTSDataset(Dataset, ABC):

    """Base class for BraTS datasets."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        cache_preprocessed: bool = True,
        cache_dir: Optional[str] = None,
        preprocessor: Optional[BraTSPreprocessor] = None
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.cache_preprocessed = cache_preprocessed
        self.cache_dir = Path(cache_dir) if cache_dir else self.data_dir / "cache"
        self.logger = logging.getLogger(__name__)

        # Initialize preprocessor
        if preprocessor is None:
            self.preprocessor = BraTSPreprocessor(
                target_size=(128, 128, 128),
                modalities=["t1", "t1ce", "t2", "flair"]
            )
        else:
            self.preprocessor = preprocessor

        # Create cache directory
        if self.cache_preprocessed:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Initialize dataset
        self.samples = []
        self.labels = []
        self._load_dataset()

        self.logger.info(f"Initialized {self.__class__.__name__} with {len(self.samples)} samples")

    @abstractmethod
    def _load_dataset(self):
        """Load dataset samples and labels."""
        pass

    @abstractmethod
    def _load_sample(self, index: int) -> Dict[str, Any]:
        """Load a single sample."""
        pass

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Get a sample from the dataset."""
        try:
            # Load sample data
            sample = self._load_sample(index)
            
            # Apply transforms if provided
            if self.transform:
                sample = self.transform(sample)
                
            return sample
        except Exception as e:
            self.logger.error(f"Error loading sample {index}: {e}")
            # Return a dummy sample to prevent training crashes
            return self._get_dummy_sample()

    def _get_dummy_sample(self) -> Dict[str, Any]:
        """Create a dummy sample for error handling."""
        return {
            'image': torch.zeros(4, 128, 128, 128),
            'label': torch.tensor(0),
            'subject_id': 'dummy',
            'valid': False
        }

    def _get_cache_path(self, subject_id: str) -> Path:
        """Get cache file path for a subject."""
        return self.cache_dir / f"{subject_id}_{self.split}_preprocessed.pkl"

    def _save_to_cache(self, subject_id: str, data: Dict[str, Any]):
        """Save preprocessed data to cache."""
        if not self.cache_preprocessed:
            return
        
        cache_path = self._get_cache_path(subject_id)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            self.logger.warning(f"Failed to cache data for {subject_id}: {e}")

    def _load_from_cache(self, subject_id: str) -> Optional[Dict[str, Any]]:
        """Load preprocessed data from cache."""
        if not self.cache_preprocessed:
            return None
        
        cache_path = self._get_cache_path(subject_id)
        if not cache_path.exists():
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            self.logger.warning(f"Failed to load cached data for {subject_id}: {e}")
            return None


class BraTSDataset(BaseBraTSDataset):
    """Standard BraTS dataset for both classification and segmentation."""

    def __init__(
        self,
        data_dir: str,
        task: str = "classification",  # "classification" or "segmentation"
        split: str = "train",
        modalities: List[str] = None,
        **kwargs
    ):
        self.task = task
        self.modalities = modalities or ["t1", "t1ce", "t2", "flair"]
        super().__init__(data_dir, split, **kwargs)

    def _load_dataset(self):
        """Load BraTS dataset structure."""
        # Look for standard BraTS directory structure
        split_dir = self.data_dir / self.split
        if not split_dir.exists():
            # Fallback: use data_dir directly
            split_dir = self.data_dir

        # Find all subject directories
        subject_dirs = []
        for item in split_dir.iterdir():
            if item.is_dir() and any((item / f"{item.name}_{mod}.nii.gz").exists() 
                                   for mod in self.modalities):
                subject_dirs.append(item)

        if not subject_dirs:
            # Try alternative naming convention
            for item in split_dir.glob("**/"):
                if any(list(item.glob(f"*{mod}*.nii.gz")) for mod in self.modalities):
                    subject_dirs.append(item)

        # Process subjects
        for subject_dir in sorted(subject_dirs):
            subject_id = subject_dir.name
            
            # Check if all required modalities exist
            modality_files = {}
            valid_subject = True
            
            for modality in self.modalities:
                # Try different naming conventions
                possible_files = [
                    subject_dir / f"{subject_id}_{modality}.nii.gz",
                    subject_dir / f"{subject_id}_{modality}.nii",
                    *list(subject_dir.glob(f"*{modality}*.nii.gz")),
                    *list(subject_dir.glob(f"*{modality}*.nii"))
                ]
                
                found_file = None
                for possible_file in possible_files:
                    if possible_file.exists():
                        found_file = possible_file
                        break
                
                if found_file:
                    modality_files[modality] = found_file
                else:
                    self.logger.warning(f"Missing {modality} for subject {subject_id}")
                    valid_subject = False
                    break
            
            if valid_subject:
                # Create sample entry
                sample_info = {
                    'subject_id': subject_id,
                    'modality_files': modality_files,
                    'subject_dir': subject_dir
                }
                
                # Add segmentation file if available
                seg_files = [
                    subject_dir / f"{subject_id}_seg.nii.gz",
                    subject_dir / f"{subject_id}_seg.nii",
                    *list(subject_dir.glob("*seg*.nii.gz")),
                    *list(subject_dir.glob("*seg*.nii"))
                ]
                
                for seg_file in seg_files:
                    if seg_file.exists():
                        sample_info['segmentation_file'] = seg_file
                        break
                
                self.samples.append(sample_info)
                
                # Generate label based on task
                if self.task == "classification":
                    # For classification, generate labels from metadata or filename
                    label = self._extract_classification_label(subject_id, subject_dir)
                    self.labels.append(label)
                else:
                    # For segmentation, label will be loaded from segmentation file
                    self.labels.append(0)  # Placeholder

        if not self.samples:
            raise ValueError(f"No valid BraTS samples found in {self.data_dir}")

    def _extract_classification_label(self, subject_id: str, subject_dir: Path) -> int:
        """Extract classification label from metadata or directory structure."""
        # Try to load from metadata file
        metadata_files = [
            subject_dir / "metadata.json",
            subject_dir / f"{subject_id}.json",
            self.data_dir / "labels.json"
        ]
        
        for metadata_file in metadata_files:
            if metadata_file.exists():
                try:
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                    
                    # Look for label information
                    if isinstance(metadata, dict):
                        if subject_id in metadata:
                            return int(metadata[subject_id])
                        elif 'label' in metadata:
                            return int(metadata['label'])
                        elif 'tumor_type' in metadata:
                            return self._tumor_type_to_label(metadata['tumor_type'])
                            
                except Exception as e:
                    self.logger.warning(f"Failed to load metadata from {metadata_file}: {e}")
        
        # Fallback: extract from directory/filename patterns
        subject_lower = subject_id.lower()
        if 'glioma' in subject_lower or 'gbm' in subject_lower:
            return 0  # Glioma
        elif 'meningioma' in subject_lower:
            return 1  # Meningioma
        elif 'pituitary' in subject_lower:
            return 2  # Pituitary
        else:
            return 3  # Healthy/Other

    def _tumor_type_to_label(self, tumor_type: str) -> int:
        """Convert tumor type string to label."""
        tumor_type_lower = tumor_type.lower()
        type_mapping = {
            'glioma': 0, 'gbm': 0, 'glioblastoma': 0,
            'meningioma': 1,
            'pituitary': 2, 'pituitary_adenoma': 2,
            'healthy': 3, 'normal': 3, 'no_tumor': 3
        }
        return type_mapping.get(tumor_type_lower, 3)

    def _load_sample(self, index: int) -> Dict[str, Any]:
        """Load a single BraTS sample."""
        sample_info = self.samples[index]
        subject_id = sample_info['subject_id']

        # Try to load from cache first
        cached_data = self._load_from_cache(subject_id)
        if cached_data is not None:
            sample = cached_data.copy()
            if self.task == "classification":
                sample['label'] = self.labels[index]
            return sample

        # FIXED: Initialize sample_spacing with safe default before use
        sample_spacing = (1.0, 1.0, 1.0)  # Default spacing in mm

        # Load modality files
        modality_volumes = {}
        for modality, file_path in sample_info['modality_files'].items():
            try:
                img = nib.load(str(file_path))
                volume = img.get_fdata()
                
                # Try to extract spacing from header (only from first modality)
                if len(modality_volumes) == 0:  # First modality
                    try:
                        spacing = img.header.get_zooms()[:3]
                        if spacing and len(spacing) == 3 and all(float(s) > 0 for s in spacing):
                            sample_spacing = tuple(float(s) for s in spacing)
                    except Exception as e:
                        self.logger.warning(f"Could not extract spacing from {file_path}: {e}")
                        # Keep default spacing
                
                modality_volumes[modality] = volume
                
            except Exception as e:
                self.logger.error(f"Failed to load {modality} for {subject_id}: {e}")
                raise

        # Preprocess volumes
        try:
            preprocessed = self.preprocessor.preprocess_volume(
                modality_volumes, spacing=sample_spacing
            )

            # Create sample dictionary
            sample = {
                'image': preprocessed['volume'],  # [C, D, H, W]
                'subject_id': subject_id,
                'original_shape': preprocessed['original_shape'],
                'valid': True
            }

            # Add segmentation for segmentation task
            if self.task == "segmentation" and 'segmentation_file' in sample_info:
                try:
                    seg_img = nib.load(str(sample_info['segmentation_file']))
                    segmentation = seg_img.get_fdata()
                    
                    # Preprocess segmentation with same spacing
                    seg_preprocessed = self.preprocessor.preprocess_segmentation(
                        segmentation, spacing=sample_spacing
                    )
                    sample['segmentation'] = seg_preprocessed['segmentation']
                except Exception as e:
                    self.logger.warning(f"Failed to load segmentation for {subject_id}: {e}")
                    # Create dummy segmentation
                    sample['segmentation'] = torch.zeros_like(sample['image'][0], dtype=torch.long)

            # Add classification label
            if self.task == "classification":
                sample['label'] = self.labels[index]

            # Cache the preprocessed data
            self._save_to_cache(subject_id, sample)
            
            return sample

        except Exception as e:
            self.logger.error(f"Failed to preprocess {subject_id}: {e}")
            raise


class BraTSClassificationDataset(BraTSDataset):
    """BraTS dataset specialized for tumor classification."""

    def __init__(self, data_dir: str, **kwargs):
        kwargs['task'] = 'classification'
        super().__init__(data_dir, **kwargs)
        
        # Class names for brain tumor classification
        self.class_names = ['glioma', 'meningioma', 'pituitary', 'healthy']
        self.num_classes = len(self.class_names)

    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights for balanced training."""
        if not self.labels:
            return torch.ones(self.num_classes)
        
        class_counts = torch.bincount(torch.tensor(self.labels), minlength=self.num_classes)
        total_samples = len(self.labels)
        
        # Inverse frequency weighting
        class_weights = total_samples / (self.num_classes * class_counts.float())
        
        # Handle zero counts
        class_weights[class_counts == 0] = 0.0
        
        return class_weights

    def get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution statistics."""
        class_counts = torch.bincount(torch.tensor(self.labels), minlength=self.num_classes)
        return {
            self.class_names[i]: count.item() 
            for i, count in enumerate(class_counts)
        }


class BraTSSegmentationDataset(BraTSDataset):
    """BraTS dataset specialized for tumor segmentation."""

    def __init__(self, data_dir: str, **kwargs):
        kwargs['task'] = 'segmentation'
        super().__init__(data_dir, **kwargs)
        
        # Segmentation class labels
        self.seg_classes = {
            0: 'background',
            1: 'necrotic_core',
            2: 'peritumoral_edema', 
            3: 'enhancing_tumor'
        }
        self.num_classes = len(self.seg_classes)

    def _load_sample(self, index: int) -> Dict[str, Any]:
        """Load sample with segmentation mask."""
        sample = super()._load_sample(index)
        
        # Ensure segmentation is present
        if 'segmentation' not in sample:
            # Create dummy segmentation if not available
            self.logger.warning(f"No segmentation found for {sample['subject_id']}")
            sample['segmentation'] = torch.zeros_like(sample['image'][0:1])
        
        return sample


class BraTSMultiModalDataset(BaseBraTSDataset):
    """Multi-modal BraTS dataset with flexible modality selection."""

    def __init__(
        self,
        data_dir: str,
        modality_combinations: List[List[str]] = None,
        **kwargs
    ):
        self.modality_combinations = modality_combinations or [
            ["t1", "t1ce", "t2", "flair"],  # All modalities
            ["t1", "t1ce"],  # Post-contrast
            ["t2", "flair"],  # T2-weighted
        ]
        super().__init__(data_dir, **kwargs)

    def _load_dataset(self):
        """Load multi-modal dataset variations."""
        # Use base BraTS dataset loading
        base_dataset = BraTSDataset(
            str(self.data_dir),
            split=self.split,
            preprocessor=self.preprocessor
        )

        # Create samples for each modality combination
        for combination in self.modality_combinations:
            for base_sample in base_dataset.samples:
                # Check if all modalities in combination are available
                if all(mod in base_sample['modality_files'] for mod in combination):
                    sample_info = base_sample.copy()
                    sample_info['selected_modalities'] = combination
                    sample_info['combination_id'] = '_'.join(combination)
                    self.samples.append(sample_info)
                    self.labels.append(0)  # Placeholder

    def _load_sample(self, index: int) -> Dict[str, Any]:
        """Load sample with specific modality combination."""
        sample_info = self.samples[index]
        selected_modalities = sample_info['selected_modalities']
        subject_id = sample_info['subject_id']

        # Initialize spacing with safe default
        sample_spacing = (1.0, 1.0, 1.0)

        # Load only selected modalities
        modality_volumes = {}
        for modality in selected_modalities:
            file_path = sample_info['modality_files'][modality]
            img = nib.load(str(file_path))
            volume = img.get_fdata()
            
            # Extract spacing from first modality
            if len(modality_volumes) == 0:
                try:
                    spacing = img.header.get_zooms()[:3]
                    if spacing and len(spacing) == 3 and all(float(s) > 0 for s in spacing):
                        sample_spacing = tuple(float(s) for s in spacing)
                except:
                    pass  # Keep default spacing
            
            modality_volumes[modality] = volume

        # Preprocess
        preprocessed = self.preprocessor.preprocess_volume(
            modality_volumes, spacing=sample_spacing
        )

        sample = {
            'image': preprocessed['volume'],
            'subject_id': f"{subject_id}_{sample_info['combination_id']}",
            'modalities': selected_modalities,
            'num_modalities': len(selected_modalities),
            'original_shape': preprocessed['original_shape'],
            'valid': True
        }

        return sample


# Utility functions

def create_brats_dataset(
    data_dir: str,
    task: str = "classification",
    split: str = "train",
    **kwargs
) -> BaseBraTSDataset:
    """Create BraTS dataset based on task type."""
    if task == "classification":
        return BraTSClassificationDataset(data_dir, split=split, **kwargs)
    elif task == "segmentation":
        return BraTSSegmentationDataset(data_dir, split=split, **kwargs)
    elif task == "multimodal":
        return BraTSMultiModalDataset(data_dir, split=split, **kwargs)
    else:
        return BraTSDataset(data_dir, task=task, split=split, **kwargs)


def get_brats_splits(
    data_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Dict[str, List[str]]:
    """Create train/val/test splits from BraTS data directory."""
    data_path = Path(data_dir)
    
    # Find all subject directories
    subject_dirs = []
    for item in data_path.iterdir():
        if item.is_dir():
            # Check if it looks like a BraTS subject directory
            if any(list(item.glob("*.nii.gz"))):
                subject_dirs.append(item.name)
    
    # Sort for reproducibility
    subject_dirs.sort()
    
    # Create splits
    np.random.seed(random_seed)
    shuffled_subjects = np.random.permutation(subject_dirs)
    
    n_total = len(shuffled_subjects)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    splits = {
        'train': shuffled_subjects[:n_train].tolist(),
        'val': shuffled_subjects[n_train:n_train + n_val].tolist(),
        'test': shuffled_subjects[n_train + n_val:].tolist()
    }
    
    return splits


def save_brats_splits(
    splits: Dict[str, List[str]],
    output_file: str
):
    """Save BraTS splits to JSON file."""
    with open(output_file, 'w') as f:
        json.dump(splits, f, indent=2)


def load_brats_splits(splits_file: str) -> Dict[str, List[str]]:
    """Load BraTS splits from JSON file."""
    with open(splits_file, 'r') as f:
        return json.load(f)