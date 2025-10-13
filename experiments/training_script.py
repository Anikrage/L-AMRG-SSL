#!/usr/bin/env python3
"""
BraTS 2024 MEN-RT Training Script for L-AMRG-SSL Framework

This script trains the L-AMRG-SSL model on BraTS 2024 MEN-RT dataset for meningioma tumor segmentation.
"""

import os
import sys
import logging
import argparse
import time
from pathlib import Path
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# Fixed path setup
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

# Fixed imports (no more 'src.' prefix)
from core.lamrgssl import LAMRGSSL
from datasets.dataset_factory import DatasetFactory
from datasets.transforms import MedicalTransforms
from config.data_config import DataConfig, BraTSConfig
from config.model_config import ModelConfig
from config.settings import GlobalSettings
from utils.evaluation_metrics import SegmentationMetrics
from utils.visualization import MRIVisualizer, TrainingVisualizer
from utils.data_preprocessing import BraTSPreprocessor


class BraTSTrainer:
    """Trainer class for L-AMRG-SSL on BraTS 2024 MEN-RT dataset"""
    
    def __init__(self, config: dict):
        self.config = config
        self.setup_environment()
        self.setup_logging()
        self.setup_directories()
        
        # Initialize settings
        self.global_settings = GlobalSettings()
        self.data_config = self.create_data_config()
        self.model_config = ModelConfig()
        
        # Initialize device
        self.device = torch.device(self.global_settings.device)
        self.logger.info(f"Using device: {self.device}")
        
        # Initialize metrics and visualizers
        self.metrics = SegmentationMetrics(num_classes=2)  # Binary segmentation: background, tumor
        self.visualizer = MRIVisualizer()
        self.training_viz = TrainingVisualizer()
        
        # Training state
        self.epoch = 0
        self.best_dice = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_dice_scores = []
        
    def setup_environment(self):
        """Set up training environment"""
        # Set random seeds for reproducibility
        torch.manual_seed(42)
        np.random.seed(42)
        
        # CUDA settings
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            
    def setup_logging(self):
        """Set up logging configuration"""
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        logging.basicConfig(
            level=logging.INFO,
            format=log_format,
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def setup_directories(self):
        """Create necessary directories"""
        self.experiment_name = f"brats_men_rt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output_dir = Path("results") / self.experiment_name
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.log_dir = self.output_dir / "logs"
        self.viz_dir = self.output_dir / "visualizations"
        
        for directory in [self.output_dir, self.checkpoint_dir, self.log_dir, self.viz_dir]:
            directory.mkdir(parents=True, exist_ok=True)
            
    def create_data_config(self) -> BraTSConfig:
        """Create BraTS data configuration for MEN-RT dataset"""
        config = BraTSConfig()
        config.name = "brats_men_rt"
        config.description = "BraTS 2024 MEN-RT Meningioma Radiotherapy Dataset"
        config.brats_year = "2024"
        config.task = "segmentation"
        config.modalities = ["t1c"]  # Only T1c contrast-enhanced available
        config.input_channels = 1  # Single modality
        config.num_classes = 2  # Background, GTV tumor
        config.image_size = (128, 128, 128)  # Reduced for memory efficiency
        config.normalize = True
        config.normalization_method = "z_score"
        
        # Augmentation for training
        config.augmentation_config = {
            "spatial_transforms": {
                "rotation": {"range": [-10, 10], "probability": 0.5},
                "scaling": {"range": [0.9, 1.1], "probability": 0.5},
                "translation": {"range": [-5, 5], "probability": 0.3},
                "elastic_deformation": {"alpha": 50, "sigma": 5, "probability": 0.2}
            },
            "intensity_transforms": {
                "gaussian_noise": {"std": 0.05, "probability": 0.3},
                "brightness": {"range": [-0.1, 0.1], "probability": 0.3},
                "contrast": {"range": [0.9, 1.1], "probability": 0.3},
                "gamma": {"range": [0.9, 1.1], "probability": 0.2}
            }
        }
        
        return config
        
    def create_model(self) -> LAMRGSSL:
        """Create L-AMRG-SSL model"""
        model_config = {
            # AMR Configuration
            "amr_config": {
                "resolution_levels": {"coarse": 32, "medium": 64, "fine": 128},
                "confidence_thresholds": {"tau1": 0.4, "tau2": 0.7},
                "early_termination": True,
                "encoder_config": {
                    "base_channels": 32,
                    "expansion_factor": 4,  # Reduced for memory efficiency
                    "dropout_rate": 0.1
                }
            },
            # GNN Configuration
            "gnn_config": {
                "node_features": 256,
                "edge_features": 64,
                "num_layers": 3,  # Reduced layers
                "sparsity_ratio": 0.8,  # High sparsity for efficiency
                "k_neighbors": 8,
                "graph_pooling": "attention",
                "adaptive_k" : 16,
                "k_range": [4, 8, 16]
            },
            # SSL Configuration (disabled for supervised segmentation)
            "ssl_config": {
                "enabled": False,
                "global_contrast": False,
                "local_contrast": False
            },
            # Uncertainty Configuration
            "uncertainty_config": {
                "enabled": True,
                "method": "monte_carlo",
                "num_samples": 4,  # Reduced for speed
                "dropout_rate": 0.1
            }
        }
        
        model = LAMRGSSL(
            input_channels=1,  # T1c only
            num_classes=2,     # Binary segmentation
            config=model_config
        )
        
        return model.to(self.device)
        
    def create_dataloaders(self):
        """Create training and validation dataloaders"""
        train_data_dir = self.config['train_data_dir']
        val_data_dir = self.config['val_data_dir']
        
        self.logger.info(f"Loading training data from: {train_data_dir}")
        self.logger.info(f"Loading validation data from: {val_data_dir}")
        
        # Create dataset factory
        factory = DatasetFactory()
        
        # Preprocessor for BraTS MEN-RT data
        preprocessor = BraTSPreprocessor(
            target_size=self.data_config.image_size,
            modalities=["t1c"],
            crop_to_brain=True
        )
        
        # Create training dataset
        train_dataset = factory.create_dataset(
            dataset_name="brats_segmentation",
            data_dir=train_data_dir,
            split="train",
            preprocessor=preprocessor
        )
        
        # Create validation dataset
        val_dataset = factory.create_dataset(
            dataset_name="brats_segmentation", 
            data_dir=val_data_dir,
            split="val",
            preprocessor=preprocessor
        )
        
        # Create dataloaders
        self.train_loader = factory.create_dataloader(
            dataset=train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = factory.create_dataloader(
            dataset=val_dataset,
            batch_size=self.config['val_batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            drop_last=False
        )
        
        self.logger.info(f"Training samples: {len(train_dataset)}")
        self.logger.info(f"Validation samples: {len(val_dataset)}")
        
    def create_optimizer_scheduler(self, model):
        """Create optimizer and learning rate scheduler"""
        # AdamW optimizer with weight decay
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
            betas=(0.9, 0.999)
        )
        
        # Cosine annealing scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config['epochs'],
            eta_min=self.config['learning_rate'] * 0.01
        )
        
    def create_loss_function(self):
        """Create loss function for segmentation"""
        # Combined Dice + CrossEntropy loss
        self.dice_loss = DiceLoss(num_classes=2)
        self.ce_loss = nn.CrossEntropyLoss()
        
        def combined_loss(pred, target):
            dice = self.dice_loss(pred, target)
            ce = self.ce_loss(pred, target)
            return 0.5 * dice + 0.5 * ce
            
        self.criterion = combined_loss
        
    def train_epoch(self, model, epoch):
        """Train for one epoch"""
        model.train()
        epoch_loss = 0.0
        num_batches = len(self.train_loader)
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move data to device
            images = batch['image'].to(self.device, dtype=torch.float32)
            targets = batch.get('segmentation', batch.get('label')).to(self.device, dtype=torch.long)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Model prediction
            outputs = model(images)
            
            # Handle multi-output model
            if isinstance(outputs, dict):
                predictions = outputs.get('segmentation', outputs.get('prediction'))
                if predictions is None:
                    predictions = outputs[list(outputs.keys())[0]]  # Use first output
            else:
                predictions = outputs
                
            # Calculate loss
            loss = self.criterion(predictions, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Optimizer step
            self.optimizer.step()
            
            epoch_loss += loss.item()
            
            # Log progress
            if batch_idx % 10 == 0:
                self.logger.info(
                    f'Epoch {epoch}, Batch {batch_idx}/{num_batches}, '
                    f'Loss: {loss.item():.4f}, '
                    f'LR: {self.optimizer.param_groups[0]["lr"]:.6f}'
                )
                
        avg_loss = epoch_loss / num_batches
        self.train_losses.append(avg_loss)
        return avg_loss
        
    def validate_epoch(self, model, epoch):
        """Validate for one epoch"""
        model.eval()
        epoch_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device, dtype=torch.float32)
                targets = batch.get('segmentation', batch.get('label')).to(self.device, dtype=torch.long)
                
                # Forward pass
                outputs = model(images)
                
                # Handle multi-output model
                if isinstance(outputs, dict):
                    predictions = outputs.get('segmentation', outputs.get('prediction'))
                    if predictions is None:
                        predictions = outputs[list(outputs.keys())[0]]
                else:
                    predictions = outputs
                    
                # Calculate loss
                loss = self.criterion(predictions, targets)
                epoch_loss += loss.item()
                
                # Convert predictions to class indices
                pred_classes = torch.argmax(predictions, dim=1)
                
                # Store predictions and targets for metrics
                all_predictions.extend(pred_classes.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                
        # Calculate metrics
        avg_loss = epoch_loss / len(self.val_loader)
        dice_score = self.metrics.compute_dice_score(
            np.array(all_predictions), 
            np.array(all_targets), 
            class_idx=1  # Tumor class
        )
        
        self.val_losses.append(avg_loss)
        self.val_dice_scores.append(dice_score)
        
        return avg_loss, dice_score
        
    def save_checkpoint(self, model, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_dice': self.best_dice,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_dice_scores': self.val_dice_scores,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            self.logger.info(f"New best model saved with Dice score: {self.best_dice:.4f}")
            
    def train(self):
        """Main training loop"""
        self.logger.info("Starting L-AMRG-SSL training on BraTS 2024 MEN-RT dataset")
        
        # Create model
        model = self.create_model()
        self.logger.info(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Create dataloaders
        self.create_dataloaders()
        
        # Create optimizer and scheduler
        self.create_optimizer_scheduler(model)
        
        # Create loss function
        self.create_loss_function()
        
        # Setup tensorboard logging
        writer = SummaryWriter(log_dir=self.log_dir)
        
        # Training loop
        for epoch in range(1, self.config['epochs'] + 1):
            self.epoch = epoch
            start_time = time.time()
            
            # Train
            train_loss = self.train_epoch(model, epoch)
            
            # Validate
            val_loss, val_dice = self.validate_epoch(model, epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Check if best model
            is_best = val_dice > self.best_dice
            if is_best:
                self.best_dice = val_dice
                
            # Save checkpoint
            if epoch % self.config['save_frequency'] == 0 or is_best:
                self.save_checkpoint(model, epoch, is_best)
                
            # Log metrics
            epoch_time = time.time() - start_time
            self.logger.info(
                f'Epoch {epoch}/{self.config["epochs"]} - '
                f'Train Loss: {train_loss:.4f}, '
                f'Val Loss: {val_loss:.4f}, '
                f'Val Dice: {val_dice:.4f}, '
                f'Time: {epoch_time:.2f}s'
            )
            
            # Tensorboard logging
            writer.add_scalar('Loss/Train', train_loss, epoch)
            writer.add_scalar('Loss/Validation', val_loss, epoch)
            writer.add_scalar('Dice/Validation', val_dice, epoch)
            writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
        writer.close()
        
        # Save final model
        self.save_checkpoint(model, self.config['epochs'])
        self.logger.info(f"Training completed! Best Dice score: {self.best_dice:.4f}")
        
        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_dice_scores': self.val_dice_scores,
            'best_dice': self.best_dice
        }
        
        with open(self.output_dir / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)


class DiceLoss(nn.Module):
    """Dice loss for segmentation"""
    
    def __init__(self, num_classes, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        
    def forward(self, pred, target):
        # Convert predictions to probabilities
        pred = torch.softmax(pred, dim=1)
        
        # One-hot encode targets
        target_one_hot = torch.zeros_like(pred)
        target_one_hot.scatter_(1, target.unsqueeze(1), 1)
        
        # Calculate Dice coefficient
        intersection = (pred * target_one_hot).sum()
        union = pred.sum() + target_one_hot.sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='L-AMRG-SSL BraTS 2024 MEN-RT Training')
    
    # Data paths
    parser.add_argument('--train_data_dir', type=str,
                       default='/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2',
                       help='Path to training data directory')
    parser.add_argument('--val_data_dir', type=str,
                       default='/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-ValidationData/BraTS-MEN-RT-Val-v1',
                       help='Path to validation data directory')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Training batch size')
    parser.add_argument('--val_batch_size', type=int, default=8, help='Validation batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--save_frequency', type=int, default=10, help='Checkpoint save frequency')
    
    # GPU settings
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU ID to use')
    parser.add_argument('--mixed_precision', action='store_true', help='Use mixed precision training')
    
    return parser.parse_args()


def main():
    """Main training function"""
    args = parse_arguments()
    
    # Set GPU
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        
    # Create config dictionary
    config = {
        'train_data_dir': args.train_data_dir,
        'val_data_dir': args.val_data_dir,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'val_batch_size': args.val_batch_size,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'save_frequency': args.save_frequency,
        'mixed_precision': args.mixed_precision
    }
    
    # Create trainer and start training
    trainer = BraTSTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()