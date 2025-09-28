"""
Medical Image Transforms for L-AMRG-SSL
Specialized transforms for 3D medical imaging data.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
import logging
import random
import math
from abc import ABC, abstractmethod

# Optional dependencies
try:
    from scipy import ndimage
    from skimage import transform, filters, exposure
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logging.warning("SciPy/scikit-image not available. Some transforms will be limited.")

class Transform(ABC):
    """Abstract base class for transforms."""
    
    @abstractmethod
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        pass

class Compose(Transform):
    """Compose multiple transforms together."""
    
    def __init__(self, transforms: List[Transform]):
        self.transforms = transforms
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        for transform in self.transforms:
            sample = transform(sample)
        return sample
    
    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n    {0}'.format(t)
        format_string += '\n)'
        return format_string

class ToTensor(Transform):
    """Convert numpy arrays to PyTorch tensors."""
    
    def __init__(self, keys: List[str] = None):
        self.keys = keys or ['image', 'segmentation', 'label']
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        for key in self.keys:
            if key in sample:
                value = sample[key]
                if isinstance(value, np.ndarray):
                    sample[key] = torch.from_numpy(value).float()
                elif isinstance(value, (int, float)):
                    sample[key] = torch.tensor(value).long() if key == 'label' else torch.tensor(value).float()
        
        return sample

class Normalize(Transform):
    """Normalize image intensities."""
    
    def __init__(
        self, 
        method: str = "z_score", 
        per_channel: bool = True,
        clip_percentiles: Optional[Tuple[float, float]] = None
    ):
        self.method = method
        self.per_channel = per_channel
        self.clip_percentiles = clip_percentiles
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if 'image' in sample:
            image = sample['image']
            
            if torch.is_tensor(image):
                image = image.numpy()
            
            if self.per_channel and image.ndim >= 4:  # [C, D, H, W]
                for c in range(image.shape[0]):
                    image[c] = self._normalize_volume(image[c])
            else:
                image = self._normalize_volume(image)
            
            sample['image'] = torch.from_numpy(image).float() if not torch.is_tensor(sample['image']) else torch.from_numpy(image).to(sample['image'].dtype)
        
        return sample
    
    def _normalize_volume(self, volume: np.ndarray) -> np.ndarray:
        """Normalize a single volume."""
        
        # Get non-zero values for statistics
        non_zero_mask = volume > 0
        if not np.any(non_zero_mask):
            return volume
        
        non_zero_values = volume[non_zero_mask]
        
        # Apply clipping if specified
        if self.clip_percentiles:
            low_pct, high_pct = self.clip_percentiles
            low_val = np.percentile(non_zero_values, low_pct)
            high_val = np.percentile(non_zero_values, high_pct)
            volume = np.clip(volume, low_val, high_val)
            non_zero_values = volume[non_zero_mask]
        
        # Apply normalization
        if self.method == "z_score":
            mean_val = np.mean(non_zero_values)
            std_val = np.std(non_zero_values)
            if std_val > 0:
                volume = (volume - mean_val) / std_val
        
        elif self.method == "min_max":
            min_val = np.min(non_zero_values)
            max_val = np.max(non_zero_values)
            if max_val > min_val:
                volume = (volume - min_val) / (max_val - min_val)
        
        elif self.method == "percentile":
            p1, p99 = np.percentile(non_zero_values, [1, 99])
            if p99 > p1:
                volume = np.clip(volume, p1, p99)
                volume = (volume - p1) / (p99 - p1)
        
        return volume

class Resize3D(Transform):
    """Resize 3D volumes to target size."""
    
    def __init__(self, target_size: Tuple[int, int, int], mode: str = 'trilinear'):
        self.target_size = target_size
        self.mode = mode
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        # Resize image
        if 'image' in sample:
            image = sample['image']
            if torch.is_tensor(image):
                if image.dim() == 4:  # [C, D, H, W]
                    image = torch.nn.functional.interpolate(
                        image.unsqueeze(0), size=self.target_size, 
                        mode=self.mode, align_corners=False
                    ).squeeze(0)
                elif image.dim() == 3:  # [D, H, W]
                    image = torch.nn.functional.interpolate(
                        image.unsqueeze(0).unsqueeze(0), size=self.target_size,
                        mode=self.mode, align_corners=False
                    ).squeeze(0).squeeze(0)
            else:
                # Use scipy for numpy arrays
                if SCIPY_AVAILABLE:
                    zoom_factors = np.array(self.target_size) / np.array(image.shape[-3:])
                    if image.ndim == 4:  # [C, D, H, W]
                        zoom_factors = [1] + list(zoom_factors)
                    image = ndimage.zoom(image, zoom_factors, order=1)
            
            sample['image'] = image
        
        # Resize segmentation with nearest neighbor
        if 'segmentation' in sample:
            seg = sample['segmentation']
            if torch.is_tensor(seg):
                if seg.dim() == 4:  # [C, D, H, W]
                    seg = torch.nn.functional.interpolate(
                        seg.unsqueeze(0), size=self.target_size,
                        mode='nearest'
                    ).squeeze(0)
                elif seg.dim() == 3:  # [D, H, W]
                    seg = torch.nn.functional.interpolate(
                        seg.unsqueeze(0).unsqueeze(0), size=self.target_size,
                        mode='nearest'
                    ).squeeze(0).squeeze(0)
            else:
                if SCIPY_AVAILABLE:
                    zoom_factors = np.array(self.target_size) / np.array(seg.shape[-3:])
                    if seg.ndim == 4:
                        zoom_factors = [1] + list(zoom_factors)
                    seg = ndimage.zoom(seg, zoom_factors, order=0)
            
            sample['segmentation'] = seg
        
        return sample

class RandomRotation3D(Transform):
    """Random 3D rotation augmentation."""
    
    def __init__(
        self, 
        angle_range: Tuple[float, float] = (-15, 15),
        axes: List[Tuple[int, int]] = None,
        probability: float = 0.5
    ):
        self.angle_range = angle_range
        self.axes = axes or [(0, 1), (0, 2), (1, 2)]  # xy, xz, yz planes
        self.probability = probability
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if random.random() < self.probability:
            # Choose random axis and angle
            axis_pair = random.choice(self.axes)
            angle = random.uniform(*self.angle_range)
            
            # Rotate image
            if 'image' in sample:
                image = sample['image']
                if torch.is_tensor(image):
                    image = image.numpy()
                
                if SCIPY_AVAILABLE:
                    if image.ndim == 4:  # [C, D, H, W]
                        for c in range(image.shape[0]):
                            image[c] = ndimage.rotate(
                                image[c], angle, axes=axis_pair, 
                                reshape=False, order=1
                            )
                    else:  # [D, H, W]
                        image = ndimage.rotate(
                            image, angle, axes=axis_pair,
                            reshape=False, order=1
                        )
                
                sample['image'] = torch.from_numpy(image) if torch.is_tensor(sample['image']) else image
            
            # Rotate segmentation
            if 'segmentation' in sample:
                seg = sample['segmentation']
                if torch.is_tensor(seg):
                    seg = seg.numpy()
                
                if SCIPY_AVAILABLE:
                    if seg.ndim == 4:  # [C, D, H, W]
                        for c in range(seg.shape[0]):
                            seg[c] = ndimage.rotate(
                                seg[c], angle, axes=axis_pair,
                                reshape=False, order=0
                            )
                    else:  # [D, H, W]
                        seg = ndimage.rotate(
                            seg, angle, axes=axis_pair,
                            reshape=False, order=0
                        )
                
                sample['segmentation'] = torch.from_numpy(seg) if torch.is_tensor(sample['segmentation']) else seg
        
        return sample

class RandomFlip3D(Transform):
    """Random 3D flipping augmentation."""
    
    def __init__(self, axes: List[int] = None, probability: float = 0.5):
        self.axes = axes or [0, 1, 2]  # Depth, Height, Width
        self.probability = probability
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        for axis in self.axes:
            if random.random() < self.probability:
                # Flip image
                if 'image' in sample:
                    image = sample['image']
                    if torch.is_tensor(image):
                        # Adjust axis for tensor dimensions [C, D, H, W]
                        flip_axis = axis + 1 if image.dim() == 4 else axis
                        image = torch.flip(image, [flip_axis])
                    else:
                        # Adjust axis for numpy dimensions
                        flip_axis = axis + 1 if image.ndim == 4 else axis
                        image = np.flip(image, axis=flip_axis)
                    
                    sample['image'] = image
                
                # Flip segmentation
                if 'segmentation' in sample:
                    seg = sample['segmentation']
                    if torch.is_tensor(seg):
                        flip_axis = axis + 1 if seg.dim() == 4 else axis
                        seg = torch.flip(seg, [flip_axis])
                    else:
                        flip_axis = axis + 1 if seg.ndim == 4 else axis
                        seg = np.flip(seg, axis=flip_axis)
                    
                    sample['segmentation'] = seg
        
        return sample

class IntensityJitter(Transform):
    """Random intensity jittering."""
    
    def __init__(
        self, 
        brightness_range: Tuple[float, float] = (-0.2, 0.2),
        contrast_range: Tuple[float, float] = (0.8, 1.2),
        probability: float = 0.3
    ):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.probability = probability
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if 'image' in sample and random.random() < self.probability:
            image = sample['image']
            
            # Apply brightness jittering
            if random.random() < 0.5:
                brightness_factor = random.uniform(*self.brightness_range)
                image = image + brightness_factor
            
            # Apply contrast jittering
            if random.random() < 0.5:
                contrast_factor = random.uniform(*self.contrast_range)
                if torch.is_tensor(image):
                    mean_val = image.mean()
                else:
                    mean_val = np.mean(image)
                image = (image - mean_val) * contrast_factor + mean_val
            
            sample['image'] = image
        
        return sample

class RandomNoise(Transform):
    """Add random Gaussian noise."""
    
    def __init__(self, noise_std_range: Tuple[float, float] = (0.0, 0.1), probability: float = 0.3):
        self.noise_std_range = noise_std_range
        self.probability = probability
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if 'image' in sample and random.random() < self.probability:
            image = sample['image']
            
            # Generate noise
            noise_std = random.uniform(*self.noise_std_range)
            
            if torch.is_tensor(image):
                noise = torch.randn_like(image) * noise_std
            else:
                noise = np.random.normal(0, noise_std, image.shape)
            
            sample['image'] = image + noise
        
        return sample

class ElasticDeformation(Transform):
    """Elastic deformation augmentation."""
    
    def __init__(
        self, 
        alpha: float = 10, 
        sigma: float = 3, 
        probability: float = 0.2
    ):
        self.alpha = alpha
        self.sigma = sigma
        self.probability = probability
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if not SCIPY_AVAILABLE or random.random() >= self.probability:
            return sample
        
        if 'image' in sample:
            image = sample['image']
            
            # Convert to numpy if needed
            was_tensor = torch.is_tensor(image)
            if was_tensor:
                image = image.numpy()
            
            # Apply elastic deformation
            if image.ndim == 4:  # [C, D, H, W]
                shape = image.shape[1:]
                
                # Generate displacement field
                dx = ndimage.gaussian_filter(
                    np.random.randn(*shape) * self.alpha, self.sigma, mode='constant', cval=0
                )
                dy = ndimage.gaussian_filter(
                    np.random.randn(*shape) * self.alpha, self.sigma, mode='constant', cval=0
                )
                dz = ndimage.gaussian_filter(
                    np.random.randn(*shape) * self.alpha, self.sigma, mode='constant', cval=0
                )
                
                # Create coordinate grids
                z, y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), 
                                     np.arange(shape[2]), indexing='ij')
                
                # Apply displacement
                indices = np.reshape(z + dz, (-1, 1)), np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
                
                # Interpolate each channel
                for c in range(image.shape[0]):
                    image[c] = ndimage.map_coordinates(
                        image[c], indices, order=1, mode='reflect'
                    ).reshape(shape)
            
            # Convert back to tensor if needed
            if was_tensor:
                image = torch.from_numpy(image)
            
            sample['image'] = image
            
            # Apply same deformation to segmentation
            if 'segmentation' in sample:
                seg = sample['segmentation']
                was_tensor_seg = torch.is_tensor(seg)
                if was_tensor_seg:
                    seg = seg.numpy()
                
                if seg.ndim == 4:
                    for c in range(seg.shape[0]):
                        seg[c] = ndimage.map_coordinates(
                            seg[c], indices, order=0, mode='constant'
                        ).reshape(shape)
                elif seg.ndim == 3:
                    seg = ndimage.map_coordinates(
                        seg, indices, order=0, mode='constant'
                    ).reshape(shape)
                
                if was_tensor_seg:
                    seg = torch.from_numpy(seg)
                
                sample['segmentation'] = seg
        
        return sample

class BiasFieldCorrection(Transform):
    """Simple bias field correction."""
    
    def __init__(self, probability: float = 0.2):
        self.probability = probability
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if not SCIPY_AVAILABLE or 'image' not in sample or random.random() >= self.probability:
            return sample
        
        image = sample['image']
        was_tensor = torch.is_tensor(image)
        if was_tensor:
            image = image.numpy()
        
        # Apply simple bias field correction using smoothing
        if image.ndim == 4:  # [C, D, H, W]
            for c in range(image.shape[0]):
                smoothed = filters.gaussian(image[c], sigma=20)
                image[c] = image[c] / (smoothed + 1e-8) * np.mean(image[c][image[c] > 0])
        elif image.ndim == 3:  # [D, H, W]
            smoothed = filters.gaussian(image, sigma=20)
            image = image / (smoothed + 1e-8) * np.mean(image[image > 0])
        
        if was_tensor:
            image = torch.from_numpy(image)
        
        sample['image'] = image
        return sample

class CropToNonZero(Transform):
    """Crop volume to non-zero bounding box."""
    
    def __init__(self, margin: int = 5):
        self.margin = margin
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if 'image' not in sample:
            return sample
        
        image = sample['image']
        was_tensor = torch.is_tensor(image)
        if was_tensor:
            image = image.numpy()
        
        # Find non-zero bounding box
        if image.ndim == 4:  # [C, D, H, W]
            nonzero_mask = np.any(image > 0, axis=0)
        else:  # [D, H, W]
            nonzero_mask = image > 0
        
        # Find bounding box coordinates
        coords = np.array(np.where(nonzero_mask))
        if coords.size == 0:
            return sample  # All zeros, skip cropping
        
        min_coords = coords.min(axis=1)
        max_coords = coords.max(axis=1)
        
        # Add margin
        shape = nonzero_mask.shape
        min_coords = np.maximum(min_coords - self.margin, 0)
        max_coords = np.minimum(max_coords + self.margin, np.array(shape) - 1)
        
        # Crop image
        if image.ndim == 4:  # [C, D, H, W]
            cropped_image = image[:, 
                min_coords[0]:max_coords[0]+1,
                min_coords[1]:max_coords[1]+1, 
                min_coords[2]:max_coords[2]+1
            ]
        else:  # [D, H, W]
            cropped_image = image[
                min_coords[0]:max_coords[0]+1,
                min_coords[1]:max_coords[1]+1,
                min_coords[2]:max_coords[2]+1
            ]
        
        if was_tensor:
            cropped_image = torch.from_numpy(cropped_image)
        
        sample['image'] = cropped_image
        
        # Crop segmentation if present
        if 'segmentation' in sample:
            seg = sample['segmentation']
            was_tensor_seg = torch.is_tensor(seg)
            if was_tensor_seg:
                seg = seg.numpy()
            
            if seg.ndim == 4:  # [C, D, H, W]
                cropped_seg = seg[:,
                    min_coords[0]:max_coords[0]+1,
                    min_coords[1]:max_coords[1]+1,
                    min_coords[2]:max_coords[2]+1
                ]
            else:  # [D, H, W]
                cropped_seg = seg[
                    min_coords[0]:max_coords[0]+1,
                    min_coords[1]:max_coords[1]+1,
                    min_coords[2]:max_coords[2]+1
                ]
            
            if was_tensor_seg:
                cropped_seg = torch.from_numpy(cropped_seg)
            
            sample['segmentation'] = cropped_seg
        
        # Store crop information
        sample['crop_coords'] = {
            'min': min_coords,
            'max': max_coords,
            'original_shape': shape
        }
        
        return sample

class PadToSize(Transform):
    """Pad volume to target size."""
    
    def __init__(self, target_size: Tuple[int, int, int], mode: str = 'constant'):
        self.target_size = target_size
        self.mode = mode
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if 'image' not in sample:
            return sample
        
        image = sample['image']
        
        # Get current size
        if torch.is_tensor(image):
            current_size = image.shape[-3:]
        else:
            current_size = image.shape[-3:]
        
        # Calculate padding
        pads = []
        for i in range(3):
            total_pad = max(0, self.target_size[i] - current_size[i])
            pad_before = total_pad // 2
            pad_after = total_pad - pad_before
            pads.extend([pad_before, pad_after])
        
        # Reverse order for torch padding (pad last dimension first)
        pads = pads[::-1]
        
        # Pad image
        if torch.is_tensor(image):
            image = torch.nn.functional.pad(image, pads, mode=self.mode)
        else:
            # Convert to torch for padding, then back
            image_tensor = torch.from_numpy(image)
            padded = torch.nn.functional.pad(image_tensor, pads, mode=self.mode)
            image = padded.numpy()
        
        sample['image'] = image
        
        # Pad segmentation
        if 'segmentation' in sample:
            seg = sample['segmentation']
            if torch.is_tensor(seg):
                seg = torch.nn.functional.pad(seg, pads, mode='constant', value=0)
            else:
                seg_tensor = torch.from_numpy(seg)
                padded_seg = torch.nn.functional.pad(seg_tensor, pads, mode='constant', value=0)
                seg = padded_seg.numpy()
            
            sample['segmentation'] = seg
        
        return sample

class RandomCrop3D(Transform):
    """Random 3D cropping."""
    
    def __init__(self, crop_size: Tuple[int, int, int]):
        self.crop_size = crop_size
    
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if 'image' not in sample:
            return sample
        
        image = sample['image']
        
        # Get current size
        if torch.is_tensor(image):
            current_size = image.shape[-3:]
        else:
            current_size = image.shape[-3:]
        
        # Calculate random crop coordinates
        crop_coords = []
        for i in range(3):
            if current_size[i] <= self.crop_size[i]:
                crop_coords.append((0, current_size[i]))
            else:
                start = random.randint(0, current_size[i] - self.crop_size[i])
                crop_coords.append((start, start + self.crop_size[i]))
        
        # Crop image
        if torch.is_tensor(image):
            if image.dim() == 4:  # [C, D, H, W]
                cropped_image = image[
                    :,
                    crop_coords[0][0]:crop_coords[0][1],
                    crop_coords[1][0]:crop_coords[1][1], 
                    crop_coords[2][0]:crop_coords[2][1]
                ]
            else:  # [D, H, W]
                cropped_image = image[
                    crop_coords[0][0]:crop_coords[0][1],
                    crop_coords[1][0]:crop_coords[1][1],
                    crop_coords[2][0]:crop_coords[2][1]
                ]
        else:
            if image.ndim == 4:  # [C, D, H, W]
                cropped_image = image[
                    :,
                    crop_coords[0][0]:crop_coords[0][1],
                    crop_coords[1][0]:crop_coords[1][1],
                    crop_coords[2][0]:crop_coords[2][1]
                ]
            else:  # [D, H, W]
                cropped_image = image[
                    crop_coords[0][0]:crop_coords[0][1],
                    crop_coords[1][0]:crop_coords[1][1],
                    crop_coords[2][0]:crop_coords[2][1]
                ]
        
        sample['image'] = cropped_image
        
        # Crop segmentation
        if 'segmentation' in sample:
            seg = sample['segmentation']
            if torch.is_tensor(seg):
                if seg.dim() == 4:  # [C, D, H, W]
                    cropped_seg = seg[
                        :,
                        crop_coords[0][0]:crop_coords[0][1],
                        crop_coords[1][0]:crop_coords[1][1],
                        crop_coords[2][0]:crop_coords[2][1]
                    ]
                else:  # [D, H, W]
                    cropped_seg = seg[
                        crop_coords[0][0]:crop_coords[0][1],
                        crop_coords[1][0]:crop_coords[1][1],
                        crop_coords[2][0]:crop_coords[2][1]
                    ]
            else:
                if seg.ndim == 4:  # [C, D, H, W]
                    cropped_seg = seg[
                        :,
                        crop_coords[0][0]:crop_coords[0][1],
                        crop_coords[1][0]:crop_coords[1][1],
                        crop_coords[2][0]:crop_coords[2][1]
                    ]
                else:  # [D, H, W]
                    cropped_seg = seg[
                        crop_coords[0][0]:crop_coords[0][1],
                        crop_coords[1][0]:crop_coords[1][1],
                        crop_coords[2][0]:crop_coords[2][1]
                    ]
            
            sample['segmentation'] = cropped_seg
        
        return sample

class MedicalTransforms:
    """Collection of commonly used medical imaging transform combinations."""
    
    @staticmethod
    def get_training_transforms(
        target_size: Tuple[int, int, int] = (128, 128, 128),
        augment: bool = True
    ) -> Compose:
        """Get training transforms."""
        
        transforms = [
            CropToNonZero(margin=5),
            Resize3D(target_size),
            Normalize(method="percentile", clip_percentiles=(1, 99))
        ]
        
        if augment:
            transforms.extend([
                RandomFlip3D(probability=0.5),
                RandomRotation3D(angle_range=(-10, 10), probability=0.3),
                IntensityJitter(probability=0.3),
                RandomNoise(probability=0.2),
                ElasticDeformation(probability=0.1)
            ])
        
        transforms.append(ToTensor())
        
        return Compose(transforms)
    
    @staticmethod
    def get_validation_transforms(
        target_size: Tuple[int, int, int] = (128, 128, 128)
    ) -> Compose:
        """Get validation transforms (no augmentation)."""
        
        return Compose([
            CropToNonZero(margin=5),
            Resize3D(target_size),
            Normalize(method="percentile", clip_percentiles=(1, 99)),
            ToTensor()
        ])
    
    @staticmethod
    def get_test_transforms(
        target_size: Tuple[int, int, int] = (128, 128, 128)
    ) -> Compose:
        """Get test transforms."""
        
        return MedicalTransforms.get_validation_transforms(target_size)
