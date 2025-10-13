#!/usr/bin/env python3
"""
Test Training Script for L-AMRG-SSL with BraTS 2024 MEN-RT Dataset

This script demonstrates how to set up and run a test training session 
using your BraTS 2024 MEN-RT dataset with the L-AMRG-SSL framework.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
import time
from pathlib import Path
import numpy as np


sys.path.insert(0, './src')


# Import L-AMRG-SSL components
from core.lamrgssl import LAMRGSSL
from datasets.dataset_factory import DatasetFactory
from datasets.transforms import MedicalTransforms
from config.data_config import DataConfig, BraTSConfig
from config.model_config import ModelConfig
from config.settings import GlobalSettings
from utils.evaluation_metrics import SegmentationMetrics
from utils.visualization import MRIVisualizer
from src.config.model_config import get_default_config, get_brats_optimized_config
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

import nibabel as nib
import numpy as np
from torch.utils.data import Dataset

class SimpleBraTSDataset(Dataset):
    """Simplified BraTS MEN-RT dataset loader."""
    def __init__(self, data_dir: str, max_samples: int = 100):
        self.data_dir = Path(data_dir)
        self.samples = []
        for d in self.data_dir.iterdir():
            if not d.is_dir(): continue
            t1c = d / f"{d.name}_t1c.nii.gz"
            gtv = d / f"{d.name}_gtv.nii.gz"
            if t1c.exists():
                self.samples.append((t1c, gtv if gtv.exists() else None))
        if not self.samples:
            raise RuntimeError("No valid BraTS samples found")
        if len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t1c_path, gtv_path = self.samples[idx]
        img = nib.load(t1c_path).get_fdata()
        img = (img - img.mean()) / (img.std() + 1e-8)
        img = np.clip(img, -5, 5)
        img = torch.FloatTensor(img).unsqueeze(0)  # [1,H,W,D]

        if gtv_path:
            mask = nib.load(gtv_path).get_fdata()
            mask = (mask > 0).astype(np.int64)
            mask = torch.LongTensor(mask)
        else:
            mask = torch.zeros_like(img, dtype=torch.long).squeeze(0)

        return {'image': img, 'mask': mask}
    
class TrainingConfig:
    """Simple training configuration"""
    def __init__(self):
        # Dataset paths - UPDATE WITH YOUR FULL PATHS
        # Absolute paths:
        self.train_data_dir = "/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2"
        self.val_data_dir = "/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-ValidationData/BraTS-MEN-RT-Val-v1"

        # Training hyperparameters
        self.batch_size = 2
        self.num_epochs = 5
        self.learning_rate = 1e-4
        self.weight_decay = 1e-5
        
        # Model parameters - UPDATED FOR MEN-RT DATASET
        self.input_channels = 1  # Only T1c for MEN-RT (not 4 like standard BraTS)
        self.num_classes = 2     # Background + GTV (not 4 like standard BraTS)
        
        # Hardware
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_workers = 2
        
        # Checkpointing
        self.save_dir = "results/test_training"
        self.save_every = 2
    """Simple training configuration"""
    def __init__(self):
        # Absolute paths:
        self.train_data_dir = "/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2"
        self.val_data_dir = "/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-ValidationData/BraTS-MEN-RT-Val-v1"

        # Training hyperparameters
        self.batch_size = 2  # Small batch size for memory efficiency
        self.num_epochs = 5  # Short test run
        self.learning_rate = 1e-4
        self.weight_decay = 1e-5
        
        # Model parameters
        self.input_channels = 1  # Only T1c for MEN-RT
        self.num_classes = 2     # Background + GTV
        
        # Hardware
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_workers = 2
        
        # Checkpointing
        self.save_dir = "results/test_training"
        self.save_every = 2  # Save every 2 epochs


def create_dataloaders(config):
    logger.info("Creating data loaders...")
    try:
        train_ds = SimpleBraTSDataset(config.train_data_dir, max_samples=100)
        val_ds = SimpleBraTSDataset(config.val_data_dir, max_samples=50)
    except Exception as e:
        logger.error(f"Error creating datasets: {e}")
        logger.info("Using dummy data for testing...")
        train_ds = create_dummy_dataset(50, config)
        val_ds = create_dummy_dataset(10, config)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.num_workers,
                              pin_memory=(config.device.type=='cuda'))
    val_loader   = DataLoader(val_ds,   batch_size=config.batch_size,
                              shuffle=False, num_workers=config.num_workers,
                              pin_memory=(config.device.type=='cuda'))
    logger.info(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
    return train_loader, val_loader


def create_dummy_dataset(num_samples, config):
    """Create dummy dataset for testing when real data is not available"""
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples, config):
            self.num_samples = num_samples
            self.config = config
            
        def __len__(self):
            return self.num_samples
            
        def __getitem__(self, idx):
            # Create dummy 3D volume
            image = torch.randn(config.input_channels, 128, 128, 128)
            # Create dummy segmentation mask
            mask = torch.randint(0, config.num_classes, (128, 128, 128))
            
            return {
                'image': image,
                'mask': mask,
                'subject_id': f'dummy_{idx:03d}'
            }
    
    return DummyDataset(num_samples, config)

from config.model_config import get_brats_optimized_config

def sanitize(src: dict, allowed: list):
    return {k: v for k, v in src.items() if k in allowed}

def create_model(config):
    logger.info("Creating L-AMRG-SSL model...")

    # 1. Load dataclass config
    model_dc = get_brats_optimized_config()
    model_dc.input_channels = config.input_channels
    model_dc.num_classes    = config.num_classes

    # 2. Convert AMR, GNN
    amr_cfg = model_dc.amr_config.__dict__
    gnn_cfg = model_dc.gnn_config.__dict__

    # 3. Sanitize SSL configs by whitelisting
    allowed_global = ['feature_dim', 'projection_dim', 'temperature', 'num_negatives']
    # Map dataclass global_contrastive keys to constructor args
    raw_gc = {
        'feature_dim': model_dc.ssl_config.global_contrastive.get('projection_dim', model_dc.ssl_config.global_contrastive.get('projection_dim')),
        'projection_dim': model_dc.ssl_config.global_contrastive['projection_dim'],
        'temperature': model_dc.ssl_config.global_contrastive['temperature'],
        'num_negatives': model_dc.ssl_config.global_contrastive['num_negatives']
    }
    gc_cfg = sanitize(raw_gc, allowed_global)

    allowed_local = ['feature_dim', 'projection_dim', 'patch_size', 'temperature', 'overlap']
    raw_lc = {
        'feature_dim': model_dc.graph_config.hidden_dim,  # use graph_dim
        'projection_dim': model_dc.ssl_config.local_contrastive['projection_dim'],
        'patch_size': model_dc.ssl_config.local_contrastive['patch_size'],
        'temperature': model_dc.ssl_config.local_contrastive['temperature'],
        'overlap': model_dc.ssl_config.local_contrastive['overlap']
    }
    lc_cfg = sanitize(raw_lc, allowed_local)

    ssl_cfg = {
        'global_contrastive': gc_cfg,
        'local_contrastive': lc_cfg,
        'synthetic_data_config': model_dc.ssl_config.synthetic_data_config
    }

    # 4. Convert Uncertainty & weights
    unc_cfg = model_dc.uncertainty_config.__dict__
    loss_w = getattr(model_dc, 'loss_weights', {})

    # 5. Assemble final config dict
    model_config = {
        'input_channels': config.input_channels,
        'num_classes':    config.num_classes,
        'amr_config':     amr_cfg,
        'gnn_config':     gnn_cfg,
        'ssl_config':     ssl_cfg,
        'uncertainty_config': unc_cfg,
        'phase_weights':  model_dc.phase_weights,
        'loss_weights':   loss_w
    }

    # 6. Instantiate model
    model = LAMRGSSL(
        input_channels=config.input_channels,
        num_classes=config.num_classes,
        config=model_config
    ).to(config.device)

    logger.info(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    return model


def train_epoch(model, train_loader, optimizer, criterion, config, epoch):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    num_batches = 0
    
    for batch_idx, batch in enumerate(train_loader):
        # Move data to device
        images = batch['image'].to(config.device)
        masks = batch['mask'].to(config.device).long()
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        try:
            outputs = model(images)
            loss = criterion(outputs['logits'], masks)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 10 == 0:
                logger.info(f'Epoch {epoch}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')
                
        except Exception as e:
            logger.error(f"Error in training batch {batch_idx}: {e}")
            continue
    
    avg_loss = running_loss / max(num_batches, 1)
    return avg_loss


def validate_epoch(model, val_loader, criterion, config):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    num_batches = 0
    
    # Initialize metrics
    metrics = SegmentationMetrics(num_classes=config.num_classes)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            try:
                # Move data to device
                images = batch['image'].to(config.device)
                masks = batch['mask'].to(config.device).long()
                
                # Forward pass
                outputs = model(images)
                loss = criterion(outputs['logits'], masks)
                
                running_loss += loss.item()
                num_batches += 1
                
                # Compute predictions
                predictions = torch.argmax(outputs['logits'], dim=1)
                
                # Update metrics
                metrics.update(
                    predictions.cpu().numpy(),
                    masks.cpu().numpy()
                )
                
            except Exception as e:
                logger.error(f"Error in validation batch {batch_idx}: {e}")
                continue
    
    avg_loss = running_loss / max(num_batches, 1)
    metric_results = metrics.compute()
    
    return avg_loss, metric_results


def main():
    """Main training loop"""
    logger.info("Starting L-AMRG-SSL test training...")
    
    # Create configuration
    config = TrainingConfig()
    logger.info(f"Using device: {config.device}")
    
    # Create save directory
    os.makedirs(config.save_dir, exist_ok=True)

    # Create data loaders
    train_loader, val_loader = create_dataloaders(config)
    
    # Create model
    model = create_model(config)
    
    # Create optimizer and loss function
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(config.num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{config.num_epochs}")
        
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, criterion, config, epoch + 1)
        logger.info(f"Training Loss: {train_loss:.4f}")
        
        # Validation
        val_loss, val_metrics = validate_epoch(model, val_loader, criterion, config)
        logger.info(f"Validation Loss: {val_loss:.4f}")
        logger.info(f"Validation Dice: {val_metrics['mean_dice']:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % config.save_every == 0 or val_loss < best_val_loss:
            checkpoint_path = os.path.join(config.save_dir, f"checkpoint_epoch_{epoch + 1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_metrics': val_metrics
            }, checkpoint_path)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_checkpoint_path = os.path.join(config.save_dir, "best_model.pth")
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_metrics': val_metrics
                }, best_checkpoint_path)
                logger.info(f"New best model saved with validation loss: {val_loss:.4f}")
    
    logger.info("Training completed!")
    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Results saved in: {config.save_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise