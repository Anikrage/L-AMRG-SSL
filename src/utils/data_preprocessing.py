"""
Data Preprocessing Utilities for L-AMRG-SSL
Medical imaging preprocessing pipeline with BraTS optimization.
"""

import torch
import numpy as np
import nibabel as nib
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
import warnings
from abc import ABC, abstractmethod

# Optional dependencies for medical image processing
try:
    import SimpleITK as sitk
    SITK_AVAILABLE = True
except ImportError:
    SITK_AVAILABLE = False
    warnings.warn("SimpleITK not available. Some preprocessing features will be limited.")

try:
    from scipy import ndimage
    from skimage import filters, exposure, morphology
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    warnings.warn("SciPy/scikit-image not available. Some preprocessing features will be limited.")

class MedicalImagePreprocessor(ABC):
    """Abstract base class for medical image preprocessing."""
    
    def __init__(
        self,
        target_size: Tuple[int, int, int] = (128, 128, 128),
        target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        normalize: bool = True,
        clip_percentiles: Tuple[float, float] = (1.0, 99.0)
    ):
        self.target_size = target_size
        self.target_spacing = target_spacing
        self.normalize = normalize
        self.clip_percentiles = clip_percentiles
        self.logger = logging.getLogger(__name__)
    
    @abstractmethod
    def preprocess_volume(self, volume: np.ndarray, **kwargs) -> Dict[str, np.ndarray]:
        """Preprocess a single volume."""
        pass
    
    def normalize_intensity(
        self,
        volume: np.ndarray,
        method: str = "z_score",
        mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Normalize intensity values.
        
        Args:
            volume: Input volume [H, W, D]
            method: Normalization method ('z_score', 'min_max', 'percentile')
            mask: Optional mask for computing statistics
            
        Returns:
            Normalized volume
        """
        
        if mask is not None:
            masked_values = volume[mask > 0]
        else:
            masked_values = volume[volume > 0]  # Exclude background
        
        if len(masked_values) == 0:
            self.logger.warning("No non-zero values found for normalization")
            return volume
        
        if method == "z_score":
            mean_val = np.mean(masked_values)
            std_val = np.std(masked_values)
            if std_val > 0:
                normalized = (volume - mean_val) / std_val
            else:
                normalized = volume - mean_val
                
        elif method == "min_max":
            min_val = np.min(masked_values)
            max_val = np.max(masked_values)
            if max_val > min_val:
                normalized = (volume - min_val) / (max_val - min_val)
            else:
                normalized = np.zeros_like(volume)
                
        elif method == "percentile":
            p_low, p_high = self.clip_percentiles
            low_val = np.percentile(masked_values, p_low)
            high_val = np.percentile(masked_values, p_high)
            
            # Clip values
            normalized = np.clip(volume, low_val, high_val)
            
            # Normalize to [0, 1]
            if high_val > low_val:
                normalized = (normalized - low_val) / (high_val - low_val)
            
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return normalized.astype(np.float32)
    
    def resample_volume(
        self,
        volume: np.ndarray,
        original_spacing: Tuple[float, float, float],
        target_spacing: Optional[Tuple[float, float, float]] = None,
        target_size: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """
        Resample volume to target spacing or size.
        
        Args:
            volume: Input volume [H, W, D]
            original_spacing: Original voxel spacing
            target_spacing: Target voxel spacing
            target_size: Target size (overrides spacing if provided)
            
        Returns:
            Resampled volume
        """
        
        if target_size is not None:
            # Direct resize to target size
            zoom_factors = np.array(target_size) / np.array(volume.shape)
        else:
            # Resize based on spacing
            if target_spacing is None:
                target_spacing = self.target_spacing
            zoom_factors = np.array(original_spacing) / np.array(target_spacing)
        
        if SCIPY_AVAILABLE:
            resampled = ndimage.zoom(volume, zoom_factors, order=1)
        else:
            # Fallback: simple linear interpolation using torch
            volume_tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).float()
            resampled_tensor = torch.nn.functional.interpolate(
                volume_tensor, size=target_size or self.target_size,
                mode='trilinear', align_corners=False
            )
            resampled = resampled_tensor.squeeze().numpy()
        
        return resampled.astype(np.float32)
    
    def skull_strip(self, volume: np.ndarray, method: str = "threshold") -> Tuple[np.ndarray, np.ndarray]:
        """
        Simple skull stripping.
        
        Args:
            volume: Input volume [H, W, D]
            method: Skull stripping method
            
        Returns:
            Skull-stripped volume and brain mask
        """
        
        if method == "threshold":
            # Simple threshold-based skull stripping
            threshold = np.percentile(volume[volume > 0], 10)
            brain_mask = volume > threshold
            
            if SCIPY_AVAILABLE:
                # Clean up mask with morphological operations
                brain_mask = morphology.binary_closing(brain_mask, morphology.ball(3))
                brain_mask = morphology.binary_fill_holes(brain_mask)
                
                # Keep largest connected component
                labeled_mask = morphology.label(brain_mask)
                if labeled_mask.max() > 0:
                    component_sizes = np.bincount(labeled_mask.ravel())
                    largest_component = np.argmax(component_sizes[1:]) + 1
                    brain_mask = labeled_mask == largest_component
            
            stripped_volume = volume * brain_mask
            
        else:
            # Fallback: return original
            stripped_volume = volume
            brain_mask = np.ones_like(volume, dtype=bool)
        
        return stripped_volume, brain_mask.astype(np.float32)

class BraTSPreprocessor(MedicalImagePreprocessor):
    """Specialized preprocessor for BraTS dataset."""
    
    def __init__(
        self,
        target_size: Tuple[int, int, int] = (128, 128, 128),
        modalities: List[str] = ["t1", "t1ce", "t2", "flair"],
        crop_to_brain: bool = True,
        **kwargs
    ):
        super().__init__(target_size=target_size, **kwargs)
        
        self.modalities = modalities
        self.crop_to_brain = crop_to_brain
        
    def preprocess_volume(
        self,
        volume: Union[np.ndarray, Dict[str, np.ndarray]],
        spacing: Optional[Tuple[float, float, float]] = None,
        **kwargs
    ) -> Dict[str, np.ndarray]:
        """
        Preprocess BraTS volume(s).
        
        Args:
            volume: Single volume or dict of modalities
            spacing: Voxel spacing information
            
        Returns:
            Dictionary with preprocessed data
        """
        
        if isinstance(volume, dict):
            # Multi-modal volume
            processed_modalities = {}
            combined_mask = None
            
            for modality, vol in volume.items():
                if modality in self.modalities:
                    # Preprocess individual modality
                    processed_vol, brain_mask = self._preprocess_single_modality(vol, spacing)
                    processed_modalities[modality] = processed_vol
                    
                    # Combine brain masks
                    if combined_mask is None:
                        combined_mask = brain_mask
                    else:
                        combined_mask = np.logical_or(combined_mask, brain_mask)
            
            # Apply combined mask to all modalities if brain cropping is enabled
            if self.crop_to_brain and combined_mask is not None:
                for modality in processed_modalities:
                    processed_modalities[modality] *= combined_mask
            
            # Stack modalities
            modality_stack = np.stack([
                processed_modalities[mod] for mod in self.modalities 
                if mod in processed_modalities
            ], axis=0)
            
            return {
                'volume': modality_stack,
                'individual_modalities': processed_modalities,
                'brain_mask': combined_mask,
                'original_shape': list(volume.values())[0].shape
            }
        
        else:
            # Single volume
            processed_vol, brain_mask = self._preprocess_single_modality(volume, spacing)
            
            return {
                'volume': processed_vol[np.newaxis, ...],  # Add channel dimension
                'brain_mask': brain_mask,
                'original_shape': volume.shape
            }
    
    def _preprocess_single_modality(
        self,
        volume: np.ndarray,
        spacing: Optional[Tuple[float, float, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess a single modality volume."""
        
        # Skull stripping
        if self.crop_to_brain:
            volume, brain_mask = self.skull_strip(volume)
        else:
            brain_mask = np.ones_like(volume, dtype=np.float32)
        
        # Bias field correction (placeholder - would need proper implementation)
        volume = self._apply_bias_correction(volume)
        
        # Intensity normalization
        if self.normalize:
            volume = self.normalize_intensity(volume, method="percentile", mask=brain_mask)
        
        # Resampling
        if spacing is not None:
            volume = self.resample_volume(volume, spacing, target_size=self.target_size)
            brain_mask = self.resample_volume(brain_mask, spacing, target_size=self.target_size)
        else:
            # Direct resize
            volume = self.resample_volume(volume, (1.0, 1.0, 1.0), target_size=self.target_size)
            brain_mask = self.resample_volume(brain_mask, (1.0, 1.0, 1.0), target_size=self.target_size)
        
        return volume, brain_mask
    
    def _apply_bias_correction(self, volume: np.ndarray) -> np.ndarray:
        """Apply bias field correction (simplified version)."""
        
        if SCIPY_AVAILABLE:
            # Simple bias field estimation using smoothing
            smoothed = filters.gaussian(volume, sigma=20)
            bias_corrected = volume / (smoothed + 1e-8)
            return bias_corrected * np.mean(volume[volume > 0])
        else:
            return volume

class NormalizationTransforms:
    """Collection of normalization transforms for medical images."""
    
    @staticmethod
    def z_score_normalize(volume: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Z-score normalization."""
        if mask is not None:
            values = volume[mask > 0]
        else:
            values = volume[volume > 0]
        
        if len(values) == 0:
            return volume
        
        mean_val = np.mean(values)
        std_val = np.std(values)
        
        if std_val > 0:
            return (volume - mean_val) / std_val
        else:
            return volume - mean_val
    
    @staticmethod
    def min_max_normalize(volume: np.ndarray, target_range: Tuple[float, float] = (0, 1)) -> np.ndarray:
        """Min-max normalization."""
        vol_min = np.min(volume)
        vol_max = np.max(volume)
        
        if vol_max > vol_min:
            normalized = (volume - vol_min) / (vol_max - vol_min)
            return normalized * (target_range[1] - target_range[0]) + target_range[0]
        else:
            return np.full_like(volume, target_range[0])
    
    @staticmethod
    def percentile_normalize(
        volume: np.ndarray,
        percentiles: Tuple[float, float] = (1, 99),
        target_range: Tuple[float, float] = (0, 1)
    ) -> np.ndarray:
        """Percentile-based normalization."""
        p_low, p_high = percentiles
        low_val = np.percentile(volume, p_low)
        high_val = np.percentile(volume, p_high)
        
        clipped = np.clip(volume, low_val, high_val)
        
        if high_val > low_val:
            normalized = (clipped - low_val) / (high_val - low_val)
            return normalized * (target_range[1] - target_range[0]) + target_range[0]
        else:
            return np.full_like(volume, target_range[0])
    
    @staticmethod
    def histogram_equalization(volume: np.ndarray, num_bins: int = 256) -> np.ndarray:
        """Histogram equalization for contrast enhancement."""
        if SCIPY_AVAILABLE:
            return exposure.equalize_hist(volume, nbins=num_bins)
        else:
            # Simple histogram equalization
            hist, bins = np.histogram(volume.flatten(), num_bins, density=True)
            cdf = hist.cumsum()
            cdf = cdf / cdf[-1]  # Normalize
            
            # Interpolate
            volume_equalized = np.interp(volume.flatten(), bins[:-1], cdf)
            return volume_equalized.reshape(volume.shape)

class AugmentationPipeline:
    """Augmentation pipeline for medical images."""
    
    def __init__(
        self,
        spatial_transforms: bool = True,
        intensity_transforms: bool = True,
        noise_transforms: bool = True,
        probability: float = 0.5
    ):
        self.spatial_transforms = spatial_transforms
        self.intensity_transforms = intensity_transforms  
        self.noise_transforms = noise_transforms
        self.probability = probability
    
    def __call__(self, volume: np.ndarray, **kwargs) -> Dict[str, np.ndarray]:
        """Apply augmentation pipeline."""
        
        augmented = volume.copy()
        applied_transforms = []
        
        # Spatial transforms
        if self.spatial_transforms and np.random.random() < self.probability:
            augmented, spatial_info = self._apply_spatial_transforms(augmented)
            applied_transforms.append(spatial_info)
        
        # Intensity transforms
        if self.intensity_transforms and np.random.random() < self.probability:
            augmented, intensity_info = self._apply_intensity_transforms(augmented)
            applied_transforms.append(intensity_info)
        
        # Noise transforms
        if self.noise_transforms and np.random.random() < self.probability:
            augmented, noise_info = self._apply_noise_transforms(augmented)
            applied_transforms.append(noise_info)
        
        return {
            'augmented_volume': augmented,
            'original_volume': volume,
            'applied_transforms': applied_transforms
        }
    
    def _apply_spatial_transforms(self, volume: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Apply spatial augmentations."""
        
        transform_info = {'type': 'spatial', 'operations': []}
        
        # Random rotation (small angles)
        if np.random.random() < 0.5:
            angle = np.random.uniform(-15, 15)
            if SCIPY_AVAILABLE:
                # Rotate around random axis
                axes = np.random.choice([0, 1, 2], 2, replace=False)
                volume = ndimage.rotate(volume, angle, axes=axes, reshape=False, order=1)
                transform_info['operations'].append(f'rotation_{angle:.1f}_deg')
        
        # Random scaling
        if np.random.random() < 0.3:
            scale_factor = np.random.uniform(0.9, 1.1)
            if SCIPY_AVAILABLE:
                volume = ndimage.zoom(volume, scale_factor, order=1)
                transform_info['operations'].append(f'scaling_{scale_factor:.2f}')
        
        # Random translation
        if np.random.random() < 0.3:
            shift = np.random.randint(-5, 6, 3)
            if SCIPY_AVAILABLE:
                volume = ndimage.shift(volume, shift, order=1)
                transform_info['operations'].append(f'translation_{shift}')
        
        return volume, transform_info
    
    def _apply_intensity_transforms(self, volume: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Apply intensity augmentations."""
        
        transform_info = {'type': 'intensity', 'operations': []}
        
        # Brightness adjustment
        if np.random.random() < 0.5:
            brightness_factor = np.random.uniform(0.8, 1.2)
            volume = volume * brightness_factor
            transform_info['operations'].append(f'brightness_{brightness_factor:.2f}')
        
        # Contrast adjustment
        if np.random.random() < 0.5:
            contrast_factor = np.random.uniform(0.8, 1.2)
            mean_val = np.mean(volume)
            volume = (volume - mean_val) * contrast_factor + mean_val
            transform_info['operations'].append(f'contrast_{contrast_factor:.2f}')
        
        # Gamma correction
        if np.random.random() < 0.3:
            gamma = np.random.uniform(0.8, 1.2)
            volume = np.sign(volume) * np.power(np.abs(volume), gamma)
            transform_info['operations'].append(f'gamma_{gamma:.2f}')
        
        return volume, transform_info
    
    def _apply_noise_transforms(self, volume: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Apply noise augmentations."""
        
        transform_info = {'type': 'noise', 'operations': []}
        
        # Gaussian noise
        if np.random.random() < 0.3:
            noise_std = np.random.uniform(0.01, 0.1) * np.std(volume)
            noise = np.random.normal(0, noise_std, volume.shape)
            volume = volume + noise
            transform_info['operations'].append(f'gaussian_noise_{noise_std:.3f}')
        
        # Random dropout (set random voxels to 0)
        if np.random.random() < 0.2:
            dropout_prob = np.random.uniform(0.01, 0.05)
            dropout_mask = np.random.random(volume.shape) < dropout_prob
            volume[dropout_mask] = 0
            transform_info['operations'].append(f'dropout_{dropout_prob:.3f}')
        
        return volume, transform_info

# Utility functions
def preprocess_mri_volume(
    volume_path: str,
    preprocessor: Optional[MedicalImagePreprocessor] = None,
    output_format: str = "numpy"
) -> Union[np.ndarray, torch.Tensor]:
    """
    Preprocess a single MRI volume.
    
    Args:
        volume_path: Path to the MRI volume
        preprocessor: Preprocessor instance
        output_format: Output format ('numpy' or 'torch')
        
    Returns:
        Preprocessed volume
    """
    
    if preprocessor is None:
        preprocessor = BraTSPreprocessor()
    
    # Load volume
    if Path(volume_path).suffix in ['.nii', '.nii.gz']:
        img = nib.load(volume_path)
        volume = img.get_fdata()
        spacing = img.header.get_zooms()[:3]
    else:
        raise ValueError(f"Unsupported file format: {Path(volume_path).suffix}")
    
    # Preprocess
    result = preprocessor.preprocess_volume(volume, spacing=spacing)
    processed_volume = result['volume']
    
    # Convert output format
    if output_format == "torch":
        return torch.from_numpy(processed_volume).float()
    else:
        return processed_volume

def normalize_intensity(
    volume: Union[np.ndarray, torch.Tensor],
    method: str = "z_score",
    **kwargs
) -> Union[np.ndarray, torch.Tensor]:
    """Normalize intensity values."""
    
    is_torch = torch.is_tensor(volume)
    
    if is_torch:
        volume_np = volume.cpu().numpy()
    else:
        volume_np = volume
    
    if method == "z_score":
        normalized = NormalizationTransforms.z_score_normalize(volume_np, **kwargs)
    elif method == "min_max":
        normalized = NormalizationTransforms.min_max_normalize(volume_np, **kwargs)
    elif method == "percentile":
        normalized = NormalizationTransforms.percentile_normalize(volume_np, **kwargs)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    if is_torch:
        return torch.from_numpy(normalized).to(volume.device)
    else:
        return normalized

def resample_image(
    image: np.ndarray,
    target_shape: Tuple[int, int, int],
    method: str = "trilinear"
) -> np.ndarray:
    """Resample image to target shape."""
    
    if SCIPY_AVAILABLE and method == "scipy":
        zoom_factors = np.array(target_shape) / np.array(image.shape)
        return ndimage.zoom(image, zoom_factors, order=1)
    else:
        # Use PyTorch for resampling
        image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float()
        resampled_tensor = torch.nn.functional.interpolate(
            image_tensor, size=target_shape, mode='trilinear', align_corners=False
        )
        return resampled_tensor.squeeze().numpy()

def apply_bias_correction(volume: np.ndarray, method: str = "simple") -> np.ndarray:
    """Apply bias field correction."""
    
    if method == "simple" and SCIPY_AVAILABLE:
        # Simple bias field correction using gaussian smoothing
        smoothed = filters.gaussian(volume, sigma=20)
        corrected = volume / (smoothed + 1e-8)
        return corrected * np.mean(volume[volume > 0])
    else:
        return volume

# Batch processing utilities
class BatchPreprocessor:
    """Batch processing for multiple volumes."""
    
    def __init__(self, preprocessor: MedicalImagePreprocessor, num_workers: int = 4):
        self.preprocessor = preprocessor
        self.num_workers = num_workers
    
    def process_batch(
        self,
        volume_paths: List[str],
        output_dir: Optional[str] = None
    ) -> List[Dict[str, np.ndarray]]:
        """Process a batch of volumes."""
        
        results = []
        
        for path in volume_paths:
            try:
                result = preprocess_mri_volume(path, self.preprocessor)
                results.append({
                    'volume': result,
                    'path': path,
                    'status': 'success'
                })
                
                if output_dir:
                    output_path = Path(output_dir) / f"{Path(path).stem}_preprocessed.npy"
                    np.save(output_path, result)
                    
            except Exception as e:
                results.append({
                    'volume': None,
                    'path': path,
                    'status': 'error',
                    'error': str(e)
                })
                
                logging.error(f"Failed to process {path}: {e}")
        
        return results
