#!/usr/bin/env python3
"""
L-AMRG-SSL Experiment Runner
Main script to run experiments with different configurations.
"""

import os
import sys
import torch
import argparse
import yaml
import json
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.core.lamrgssl import LAMRGSSL
from src.datasets.brats_dataset import create_brats_dataset
from src.utils.evaluation_metrics import comprehensive_evaluation
from src.training.trainer import LAMRGSSLTrainer

class ExperimentRunner:
    """Run L-AMRG-SSL experiments with different configurations."""
    
    def __init__(self, config_path: str, output_dir: str = "results"):
        """Initialize experiment runner."""
        self.config = self.load_config(config_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create timestamped experiment folder
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = self.output_dir / f"experiment_{timestamp}"
        self.experiment_dir.mkdir(exist_ok=True)
        
        # Save config to experiment dir
        with open(self.experiment_dir / "config.yaml", "w") as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        print(f"🧪 Experiment directory: {self.experiment_dir}")
    
    def load_config(self, config_path: str) -> dict:
        """Load experiment configuration."""
        with open(config_path, 'r') as f:
            if config_path.endswith('.yaml') or config_path.endswith('.yml'):
                return yaml.safe_load(f)
            else:
                return json.load(f)
    
    def setup_model(self) -> LAMRGSSL:
        """Setup L-AMRG-SSL model from config."""
        model_config = self.config.get('model', {})
        
        model = LAMRGSSL(
            input_channels=model_config.get('input_channels', 4),
            num_classes=model_config.get('num_classes', 4),
            base_channels=model_config.get('base_channels', 32),
            use_attention=model_config.get('use_attention', True),
            memory_efficient=model_config.get('memory_efficient', True)
        )
        
        return model
    
    def setup_datasets(self) -> dict:
        """Setup datasets from config."""
        data_config = self.config.get('data', {})
        
        datasets = {}
        for split in ['train', 'val', 'test']:
            if data_config.get(f'{split}_data_path'):
                datasets[split] = create_brats_dataset(
                    data_dir=data_config[f'{split}_data_path'],
                    task=data_config.get('task', 'classification'),
                    split=split,
                    transform_config=data_config.get('transforms', {})
                )
        
        return datasets
    
    def run_experiment(self):
        """Run the complete experiment."""
        print("=" * 60)
        print("🧠 L-AMRG-SSL Experiment Starting")
        print("=" * 60)
        
        # Setup
        model = self.setup_model()
        datasets = self.setup_datasets()
        
        # Model info
        summary = model.get_model_summary()
        print(f"📊 Model: {summary['model_info']['total_parameters']:,} parameters")
        print(f"💾 Size: {summary['model_info']['model_size_mb']:.1f} MB")
        
        # Training
        if 'train' in datasets and self.config.get('training', {}).get('enabled', True):
            print("\n🚀 Starting Training...")
            trainer = LAMRGSSLTrainer(
                model=model,
                train_dataset=datasets['train'],
                val_dataset=datasets.get('val'),
                config=self.config.get('training', {}),
                experiment_dir=self.experiment_dir
            )
            
            training_results = trainer.train()
            print(f"✅ Training completed. Best accuracy: {training_results['best_accuracy']:.3f}")
        
        # Evaluation
        if 'test' in datasets or 'val' in datasets:
            print("\n📈 Running Evaluation...")
            test_dataset = datasets.get('test', datasets.get('val'))
            
            model.eval()
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)
            
            all_predictions = []
            all_targets = []
            all_probabilities = []
            
            with torch.no_grad():
                for batch_idx, batch in enumerate(test_dataset):
                    if isinstance(batch, dict):
                        images = batch['image']
                        targets = batch['label']
                    else:
                        images, targets = batch
                    
                    if not torch.is_tensor(images):
                        images = torch.tensor(images)
                    if not torch.is_tensor(targets):
                        targets = torch.tensor(targets)
                    
                    images = images.to(device)
                    if images.dim() == 4:  # Add batch dimension
                        images = images.unsqueeze(0)
                    
                    outputs = model(images, training=False)
                    
                    all_predictions.append(outputs['predicted_classes'].cpu())
                    all_probabilities.append(outputs['predictions'].cpu())
                    all_targets.append(targets.cpu() if torch.is_tensor(targets) else torch.tensor(targets))
                    
                    if batch_idx >= 100:  # Limit for demo
                        break
            
            # Comprehensive evaluation
            predictions = torch.cat(all_predictions)
            targets = torch.cat(all_targets)
            probabilities = torch.cat(all_probabilities)
            
            evaluation_results = comprehensive_evaluation(
                predictions=predictions,
                targets=targets,
                probabilities=probabilities,
                task_type="classification",
                class_names=['glioma', 'meningioma', 'pituitary', 'healthy']
            )
            
            # Save results
            results_file = self.experiment_dir / "evaluation_results.json"
            with open(results_file, 'w') as f:
                json.dump(evaluation_results, f, indent=2, default=str)
            
            print(f"📊 Evaluation Results:")
            print(f"   Accuracy: {evaluation_results['metrics']['accuracy']:.3f}")
            print(f"   F1 Score: {evaluation_results['metrics']['f1_score']:.3f}")
            
        print(f"\n✅ Experiment completed! Results saved to: {self.experiment_dir}")
        return self.experiment_dir

def main():
    """Main experiment entry point."""
    parser = argparse.ArgumentParser(description="Run L-AMRG-SSL experiments")
    parser.add_argument("--config", "-c", required=True, help="Path to experiment config file")
    parser.add_argument("--output", "-o", default="results", help="Output directory")
    parser.add_argument("--gpu", action="store_true", help="Force GPU usage")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Force GPU if requested
    if args.gpu and not torch.cuda.is_available():
        print("⚠️  GPU requested but not available!")
    
    # Run experiment
    runner = ExperimentRunner(args.config, args.output)
    experiment_dir = runner.run_experiment()
    
    print(f"🎉 Experiment completed successfully!")
    print(f"📁 Results: {experiment_dir}")

if __name__ == "__main__":
    main()
