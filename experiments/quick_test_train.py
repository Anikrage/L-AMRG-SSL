#!/usr/bin/env python3
"""
Quick Test Training Script for L-AMRG-SSL Framework

This script provides a simplified approach to test the L-AMRG-SSL framework
with your BraTS 2024 MEN-RT dataset.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import logging
import nibabel as nib
import numpy as np
from pathlib import Path
from typing import Dict, Any

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / 'src'))

class SimpleBraTSDataset(Dataset):
    """Simplified BraTS dataset loader for quick testing"""
    
    def __init__(self, data_dir: str, max_samples: int = 20):
        self.data_dir = Path(data_dir)
        self.samples = []
        
        # Find all patient directories
        patient_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        logger.info(f"Found {len(patient_dirs)} patient directories")
        
        for patient_dir in patient_dirs[:max_samples]:
            # Look for T1c image and GTV mask
            t1c_file = patient_dir / f"{patient_dir.name}_t1c.nii.gz"
            gtv_file = patient_dir / f"{patient_dir.name}_gtv.nii.gz"
            
            if t1c_file.exists():
                sample = {
                    'patient_id': patient_dir.name,
                    't1c_path': t1c_file,
                    'gtv_path': gtv_file if gtv_file.exists() else None
                }
                self.samples.append(sample)
        
        logger.info(f"Loaded {len(self.samples)} valid samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        try:
            # Load T1c image
            t1c_img = nib.load(sample['t1c_path'])
            t1c_data = t1c_img.get_fdata()
            
            # Simple preprocessing
            t1c_data = self.preprocess_image(t1c_data)
            
            # Load GTV mask if available
            if sample['gtv_path'] and sample['gtv_path'].exists():
                gtv_img = nib.load(sample['gtv_path'])
                gtv_data = gtv_img.get_fdata()
                gtv_data = self.preprocess_mask(gtv_data)
            else:
                # Create dummy mask for validation data
                gtv_data = np.zeros_like(t1c_data)
            
            return {
                'image': torch.FloatTensor(t1c_data).unsqueeze(0),  # Add channel dim
                'mask': torch.LongTensor(gtv_data),
                'patient_id': sample['patient_id']
            }
            
        except Exception as e:
            logger.error(f"Error loading sample {idx}: {e}")
            # Return dummy data
            return {
                'image': torch.randn(1, 64, 64, 64),
                'mask': torch.randint(0, 2, (64, 64, 64)),
                'patient_id': f'dummy_{idx}'
            }
    
    def preprocess_image(self, img_data):
        """Simple image preprocessing"""
        # Resize to 64x64x64 for quick testing
        from scipy import ndimage
        img_data = ndimage.zoom(img_data, (64/img_data.shape[0], 64/img_data.shape[1], 64/img_data.shape[2]))
        
        # Normalize
        img_data = (img_data - np.mean(img_data)) / (np.std(img_data) + 1e-8)
        
        # Clip extreme values
        img_data = np.clip(img_data, -5, 5)
        
        return img_data.astype(np.float32)
    
    def preprocess_mask(self, mask_data):
        """Simple mask preprocessing"""
        from scipy import ndimage
        mask_data = ndimage.zoom(mask_data, (64/mask_data.shape[0], 64/mask_data.shape[1], 64/mask_data.shape[2]), order=0)
        mask_data = (mask_data > 0).astype(np.int64)
        return mask_data

class SimpleUNet3D(nn.Module):
    """Simplified 3D U-Net for quick testing"""
    
    def __init__(self, in_channels=1, num_classes=2):
        super().__init__()
        
        # Encoder
        self.enc1 = self.conv_block(in_channels, 32)
        self.enc2 = self.conv_block(32, 64)
        self.enc3 = self.conv_block(64, 128)
        
        # Decoder
        self.dec2 = self.conv_block(128 + 64, 64)
        self.dec1 = self.conv_block(64 + 32, 32)
        
        # Output
        self.output = nn.Conv3d(32, num_classes, kernel_size=1)
        
        self.pool = nn.MaxPool3d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
    
    def conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        # Decoder
        d2 = self.dec2(torch.cat([self.upsample(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.upsample(d2), e1], dim=1))
        
        # Output
        output = self.output(d1)
        
        return {'logits': output}

def calculate_dice_score(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 2) -> float:
    """Calculate average Dice score across all classes (excluding background if desired)."""
    dice_total = 0.0
    eps = 1e-8

    for class_id in range(1, num_classes):  # Skip background (0) for medical use-case
        pred_inds = (pred == class_id).float()
        target_inds = (target == class_id).float()

        intersection = (pred_inds * target_inds).sum()
        union = pred_inds.sum() + target_inds.sum()
        dice = (2.0 * intersection + eps) / (union + eps)
        dice_total += dice

    return dice_total / (num_classes - 1)

def train_epoch(model, dataloader, optimizer, criterion, device, num_classes=2):
    model.train()
    total_loss = 0
    total_dice = 0
    total_acc = 0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        images = batch['image'].to(device, non_blocking=True)
        masks = batch['mask'].to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        logits = outputs['logits']

        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        # Metrics
        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)
            dice = calculate_dice_score(preds, masks, num_classes)
            acc = calculate_accuracy(preds, masks)

        total_loss += loss.item()
        total_dice += dice
        total_acc += acc
        num_batches += 1

        if batch_idx % 5 == 0:
            logger.info(f'Batch {batch_idx}: Loss={loss.item():.4f}, Dice={dice:.4f}, Acc={acc:.4f}')

    return (
        total_loss / num_batches,
        total_dice / num_batches,
        total_acc / num_batches
    )
def calculate_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Calculates voxel-wise accuracy between predicted and target segmentation.

    Args:
        pred (torch.Tensor): Predicted labels (B, D, H, W) or (D, H, W)
        target (torch.Tensor): Ground truth labels (same shape as pred)

    Returns:
        float: Accuracy (between 0 and 1)
    """
    correct = (pred == target).sum().item()
    total = target.numel()
    return correct / total

def validate_epoch(model, dataloader, criterion, device, num_classes=2):
    model.eval()
    total_loss = 0
    total_dice = 0
    total_acc = 0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device, non_blocking=True)
            masks = batch['mask'].to(device, non_blocking=True)

            outputs = model(images)
            logits = outputs['logits']

            loss = criterion(logits, masks)
            preds = torch.argmax(logits, dim=1)

            dice = calculate_dice_score(preds, masks, num_classes)
            acc = calculate_accuracy(preds, masks)

            total_loss += loss.item()
            total_dice += dice
            total_acc += acc
            num_batches += 1

    return (
        total_loss / num_batches,
        total_dice / num_batches,
        total_acc / num_batches
    )

def main():
    """Main training function"""
    
    # Configuration
    TRAIN_DATA_DIR = "/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2"  # Update this path
    BATCH_SIZE = 2
    NUM_EPOCHS = 3
    LEARNING_RATE = 1e-4
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    logger.info(f"Using device: {DEVICE}")
    
    # Check if data directory exists
    if not os.path.exists(TRAIN_DATA_DIR):
        logger.error(f"Data directory not found: {TRAIN_DATA_DIR}")
        logger.info("Please update TRAIN_DATA_DIR with your actual dataset path")
        return
    
    # Create datasets and dataloaders
    logger.info("Loading dataset...")
    dataset = SimpleBraTSDataset(TRAIN_DATA_DIR, max_samples=30)
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create model
    logger.info("Creating model...")
    model = SimpleUNet3D(in_channels=1, num_classes=2).to(DEVICE)
    
    # Create optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    logger.info("Starting training...")
    best_val_dice = 0
    
    for epoch in range(NUM_EPOCHS):
        logger.info(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

        # Train
        train_loss, train_dice, train_acc = train_epoch(model, train_loader, optimizer, criterion, DEVICE)

        # Validate
        val_loss, val_dice, val_acc = validate_epoch(model, val_loader, criterion, DEVICE)

        logger.info(f"Epoch {epoch + 1} Results:")
        logger.info(f"  Train Loss: {train_loss:.4f}, Dice: {train_dice:.4f}, Acc: {train_acc:.4f}")
        logger.info(f"  Val Loss:   {val_loss:.4f}, Dice: {val_dice:.4f}, Acc: {val_acc:.4f}")

        # Save best model
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), 'best_model.pth')
            logger.info(f"  New best model saved! Val Dice: {val_dice:.4f}")

    logger.info(f"\nTraining completed! Best validation Dice: {best_val_dice:.4f}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise