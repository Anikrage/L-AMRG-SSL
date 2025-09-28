"""
Dataset Factory for L-AMRG-SSL Framework
Centralized dataset creation and management.
"""

import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from typing import Dict, List, Tuple, Optional, Union, Any, Callable, Type
import logging
from pathlib import Path
import numpy as np

from .brats_dataset import (
    BraTSDataset, BraTSClassificationDataset, 
    BraTSSegmentationDataset, BraTSMultiModalDataset
)
from .transforms import MedicalTransforms, Compose, Transform

class DatasetFactory:
    """Factory for creating medical imaging datasets."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._registered_datasets = {}
        self._register_builtin_datasets()
    
    def _register_builtin_datasets(self):
        """Register built-in dataset types."""
        
        self.register_dataset("brats", BraTSDataset)
        self.register_dataset("brats_classification", BraTSClassificationDataset)
        self.register_dataset("brats_segmentation", BraTSSegmentationDataset)
        self.register_dataset("brats_multimodal", BraTSMultiModalDataset)
    
    def register_dataset(self, name: str, dataset_class: Type[Dataset]):
        """Register a new dataset type."""
        self._registered_datasets[name] = dataset_class
        self.logger.info(f"Registered dataset: {name}")
    
    def create_dataset(
        self,
        dataset_name: str,
        data_dir: str,
        split: str = "train",
        transform: Optional[Union[Compose, str]] = None,
        **kwargs
    ) -> Dataset:
        """
        Create a dataset instance.
        
        Args:
            dataset_name: Name of the dataset type
            data_dir: Path to data directory
            split: Dataset split ('train', 'val', 'test')
            transform: Transform to apply (Compose object or preset name)
            **kwargs: Additional dataset-specific arguments
            
        Returns:
            Dataset instance
        """
        
        if dataset_name not in self._registered_datasets:
            available = list(self._registered_datasets.keys())
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
        
        dataset_class = self._registered_datasets[dataset_name]
        
        # Handle transform presets
        if isinstance(transform, str):
            transform = self._get_preset_transform(transform, split)
        elif transform is None and split in ["train", "val", "test"]:
            # Use default transforms for medical imaging
            transform = self._get_default_transform(split)
        
        # Create dataset
        dataset = dataset_class(
            data_dir=data_dir,
            split=split,
            transform=transform,
            **kwargs
        )
        
        self.logger.info(f"Created {dataset_name} dataset with {len(dataset)} samples")
        return dataset
    
    def create_multi_dataset(
        self,
        dataset_configs: List[Dict[str, Any]],
        combine_method: str = "concat"
    ) -> Dataset:
        """
        Create a combined dataset from multiple sources.
        
        Args:
            dataset_configs: List of dataset configuration dictionaries
            combine_method: How to combine datasets ('concat', 'interleave')
            
        Returns:
            Combined dataset
        """
        
        datasets = []
        
        for config in dataset_configs:
            dataset_name = config.pop('dataset_name')
            dataset = self.create_dataset(dataset_name, **config)
            datasets.append(dataset)
        
        if combine_method == "concat":
            combined_dataset = ConcatDataset(datasets)
        elif combine_method == "interleave":
            combined_dataset = InterleaveDataset(datasets)
        else:
            raise ValueError(f"Unknown combine method: {combine_method}")
        
        return combined_dataset
    
    def create_dataloader(
        self,
        dataset: Dataset,
        batch_size: int = 8,
        shuffle: bool = None,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = False,
        **kwargs
    ) -> DataLoader:
        """
        Create a DataLoader for a dataset.
        
        Args:
            dataset: Dataset instance
            batch_size: Batch size
            shuffle: Whether to shuffle (auto-determined if None)
            num_workers: Number of worker processes
            pin_memory: Whether to pin memory
            drop_last: Whether to drop last incomplete batch
            **kwargs: Additional DataLoader arguments
            
        Returns:
            DataLoader instance
        """
        
        # Auto-determine shuffle based on dataset type
        if shuffle is None:
            # Assume training datasets should be shuffled
            shuffle = hasattr(dataset, 'split') and dataset.split == 'train'
        
        # Handle collate function for medical imaging
        if 'collate_fn' not in kwargs:
            kwargs['collate_fn'] = medical_collate_fn
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            **kwargs
        )
        
        return dataloader
    
    def create_train_val_test_loaders(
        self,
        dataset_name: str,
        data_dir: str,
        batch_size: int = 8,
        val_batch_size: Optional[int] = None,
        test_batch_size: Optional[int] = None,
        num_workers: int = 4,
        **dataset_kwargs
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create train, validation, and test dataloaders.
        
        Args:
            dataset_name: Name of the dataset
            data_dir: Path to data directory
            batch_size: Training batch size
            val_batch_size: Validation batch size (defaults to batch_size)
            test_batch_size: Test batch size (defaults to batch_size)
            num_workers: Number of worker processes
            **dataset_kwargs: Additional dataset arguments
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        
        if val_batch_size is None:
            val_batch_size = batch_size
        if test_batch_size is None:
            test_batch_size = batch_size
        
        # Create datasets
        train_dataset = self.create_dataset(
            dataset_name, data_dir, split="train", **dataset_kwargs
        )
        val_dataset = self.create_dataset(
            dataset_name, data_dir, split="val", **dataset_kwargs
        )
        test_dataset = self.create_dataset(
            dataset_name, data_dir, split="test", **dataset_kwargs
        )
        
        # Create dataloaders
        train_loader = self.create_dataloader(
            train_dataset, batch_size, shuffle=True, num_workers=num_workers
        )
        val_loader = self.create_dataloader(
            val_dataset, val_batch_size, shuffle=False, num_workers=num_workers
        )
        test_loader = self.create_dataloader(
            test_dataset, test_batch_size, shuffle=False, num_workers=num_workers
        )
        
        return train_loader, val_loader, test_loader
    
    def _get_preset_transform(self, preset_name: str, split: str) -> Compose:
        """Get preset transform by name."""
        
        preset_transforms = {
            "basic": MedicalTransforms.get_validation_transforms,
            "augmented": MedicalTransforms.get_training_transforms,
            "minimal": lambda: Compose([]),
        }
        
        if preset_name not in preset_transforms:
            available = list(preset_transforms.keys())
            raise ValueError(f"Unknown transform preset: {preset_name}. Available: {available}")
        
        if preset_name == "augmented" and split == "train":
            return preset_transforms[preset_name](augment=True)
        else:
            return preset_transforms[preset_name]()
    
    def _get_default_transform(self, split: str) -> Compose:
        """Get default transform for split."""
        
        if split == "train":
            return MedicalTransforms.get_training_transforms()
        else:
            return MedicalTransforms.get_validation_transforms()
    
    def get_dataset_info(self, dataset: Dataset) -> Dict[str, Any]:
        """Get information about a dataset."""
        
        info = {
            'type': type(dataset).__name__,
            'size': len(dataset),
            'split': getattr(dataset, 'split', 'unknown')
        }
        
        # Add dataset-specific information
        if hasattr(dataset, 'class_names'):
            info['class_names'] = dataset.class_names
            info['num_classes'] = dataset.num_classes
        
        if hasattr(dataset, 'modalities'):
            info['modalities'] = dataset.modalities
        
        if hasattr(dataset, 'get_class_distribution'):
            info['class_distribution'] = dataset.get_class_distribution()
        
        return info

class InterleaveDataset(Dataset):
    """Dataset that interleaves samples from multiple datasets."""
    
    def __init__(self, datasets: List[Dataset]):
        self.datasets = datasets
        self.cumulative_sizes = self._get_cumulative_sizes()
        
    def _get_cumulative_sizes(self) -> List[int]:
        """Calculate cumulative sizes for indexing."""
        return [0] + [sum(len(d) for d in self.datasets[:i+1]) for i in range(len(self.datasets))]
    
    def __len__(self) -> int:
        return sum(len(d) for d in self.datasets)
    
    def __getitem__(self, index: int):
        # Interleave by cycling through datasets
        dataset_idx = index % len(self.datasets)
        sample_idx = index // len(self.datasets)
        
        if sample_idx >= len(self.datasets[dataset_idx]):
            # Fallback to sequential indexing if interleaving exceeds dataset size
            dataset_idx = 0
            for i, size in enumerate(self.cumulative_sizes[1:]):
                if index < size:
                    dataset_idx = i
                    sample_idx = index - self.cumulative_sizes[i]
                    break
        
        return self.datasets[dataset_idx][sample_idx]

def medical_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for medical imaging batches.
    
    Args:
        batch: List of sample dictionaries
        
    Returns:
        Batched sample dictionary
    """
    
    # Filter out invalid samples
    valid_samples = [sample for sample in batch if sample.get('valid', True)]
    
    if not valid_samples:
        # Return dummy batch if all samples are invalid
        return {
            'image': torch.zeros(1, 4, 128, 128, 128),
            'label': torch.tensor([0]),
            'valid': torch.tensor([False])
        }
    
    # Collate valid samples
    collated = {}
    
    for key in valid_samples[0].keys():
        if key in ['subject_id', 'modalities']:
            # Keep as list for string/list values
            collated[key] = [sample[key] for sample in valid_samples]
        elif key == 'valid':
            # Convert to tensor
            collated[key] = torch.tensor([sample.get(key, True) for sample in valid_samples])
        else:
            # Try to stack tensors
            try:
                values = [sample[key] for sample in valid_samples if key in sample]
                if values and torch.is_tensor(values[0]):
                    collated[key] = torch.stack(values)
                elif values:
                    collated[key] = torch.tensor(values)
            except Exception as e:
                # Keep as list if stacking fails
                collated[key] = [sample[key] for sample in valid_samples if key in sample]
    
    return collated

# Global factory instance
_dataset_factory = DatasetFactory()

def create_dataset(
    dataset_name: str,
    data_dir: str,
    split: str = "train",
    transform: Optional[Union[Compose, str]] = None,
    **kwargs
) -> Dataset:
    """Create dataset using global factory."""
    return _dataset_factory.create_dataset(dataset_name, data_dir, split, transform, **kwargs)

def get_available_datasets() -> List[str]:
    """Get list of available dataset types."""
    return list(_dataset_factory._registered_datasets.keys())

def register_dataset(name: str, dataset_class: Type[Dataset]):
    """Register a custom dataset type."""
    _dataset_factory.register_dataset(name, dataset_class)

def create_brats_loaders(
    data_dir: str,
    task: str = "classification",
    batch_size: int = 8,
    target_size: Tuple[int, int, int] = (128, 128, 128),
    num_workers: int = 4,
    augment_train: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Convenience function to create BraTS dataloaders.
    
    Args:
        data_dir: Path to BraTS data directory
        task: Task type ('classification', 'segmentation')
        batch_size: Batch size
        target_size: Target volume size
        num_workers: Number of worker processes
        augment_train: Whether to augment training data
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    dataset_name = f"brats_{task}"
    
    # Create transforms
    train_transform = MedicalTransforms.get_training_transforms(
        target_size=target_size, augment=augment_train
    )
    val_transform = MedicalTransforms.get_validation_transforms(target_size=target_size)
    
    return _dataset_factory.create_train_val_test_loaders(
        dataset_name=dataset_name,
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        transform={'train': train_transform, 'val': val_transform, 'test': val_transform}
    )

def get_dataset_stats(dataset: Dataset) -> Dict[str, Any]:
    """Get comprehensive dataset statistics."""
    
    stats = _dataset_factory.get_dataset_info(dataset)
    
    # Sample a few items to get additional statistics
    if len(dataset) > 0:
        try:
            sample = dataset[0]
            
            if 'image' in sample:
                image = sample['image']
                if torch.is_tensor(image):
                    stats['image_shape'] = list(image.shape)
                    stats['image_dtype'] = str(image.dtype)
                    stats['image_min'] = float(image.min())
                    stats['image_max'] = float(image.max())
                    stats['image_mean'] = float(image.mean())
        
        except Exception as e:
            logging.warning(f"Failed to get sample statistics: {e}")
    
    return stats
