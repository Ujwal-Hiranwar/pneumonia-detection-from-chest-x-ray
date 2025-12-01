"""
Main script to run Phase 2: Model Training
"""

import sys
from pathlib import Path
import torch
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.dataset import get_dataloaders
from src.models_classification import DenseNet121Classifier
from src.trainer import ModelTrainer
from src.yolo_trainer import YOLOv8Trainer
from src.utils import set_seed

def train_classification_model(config_path='config.yaml'):
    """Train DenseNet121 classification model"""
    
    print("\n" + "=" * 70)
    print(" " * 15 + "PHASE 2: CLASSIFICATION TRAINING")
    print(" " * 20 + "DenseNet121 + Attention")
    print("=" * 70 + "\n")
    
    # Set seed
    set_seed(42)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get dataloaders
    print("Loading datasets...")
    train_loader, val_loader, test_loader = get_dataloaders(
        config_path=config_path,
        batch_size=config['training']['batch_size'],
        num_workers=4
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}\n")
    
    # Create model
    print("Creating model...")
    model = DenseNet121Classifier(
        num_classes=config['models']['densenet121']['num_classes'],
        pretrained=config['models']['densenet121']['pretrained'],
        attention_type=config['attention']['type']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # Create trainer
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config_path=config_path
    )
    
    # Train model
    history = trainer.train(
        epochs=config['training']['epochs'],
        save_dir='models/densenet121'
    )
    
    return trainer, history

def train_yolo_model(config_path='config.yaml'):
    """Train a new YOLOv8 localization model."""
    
    print("\n" + "=" * 70)
    print(" " * 15 + "PHASE 2: NEW LOCALIZATION TRAINING")
    print(" " * 25 + "YOLOv8")
    print("=" * 70 + "\n")
    
    set_seed(42)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    yolo_trainer = YOLOv8Trainer(config_path=config_path)
    data_yaml = yolo_trainer.prepare_yolo_data_yaml()
    
    results = yolo_trainer.train(
        epochs=config['training']['yolo']['epochs'],
        img_size=config['training']['yolo']['img_size'],
        batch_size=config['training']['yolo']['batch_size'],
        data_yaml=data_yaml
    )
    
    return yolo_trainer, results

def main():
    """Main training pipeline"""
    
    print("\n" + "=" * 70)
    print(" " * 10 + "PNEUMONIA DETECTION - PHASE 2: MODEL TRAINING")
    print("=" * 70)
    
    # Check if preprocessing is complete
    processed_path = Path('data/processed')
    if not processed_path.exists():
        print("\n⚠️  ERROR: Processed data not found!")
        print("Please run Phase 1 preprocessing first:")
        print("  python main_preprocessing.py\n")
        return
    
    # User choice
    print("\nSelect training mode:")
    print("  1. Train Classification Model (DenseNet121)")
    print("  2. Train Localization Model (YOLOv8)")
    print("  3. Train Both Models")

    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == '1':
        # Train classification only
        trainer, history = train_classification_model()
        plot_training_history(history)
        
    elif choice == '2':
        # Train YOLO only
        yolo_trainer, results = train_yolo_model()

    elif choice == '3':
        # Train both models
        print("\n" + "=" * 70)
        print("TRAINING BOTH MODELS")
        print("=" * 70)
        
        # First train classification
        trainer, history = train_classification_model()
        plot_training_history(history)
        
        # Then train localization
        yolo_trainer, results = train_yolo_model()


        
    else:
        print("Invalid choice!")
        return
    
    print("\n" + "=" * 70)
    print(" " * 20 + "PHASE 2 COMPLETE!")
    print("=" * 70)
    print("\n✅ Training completed successfully!")
    print("\nNext steps:")
    print("  1. Check trained models in: models/")
    print("  2. Review training visualizations in: outputs/visualizations/")
    print("  3. Proceed to Phase 3: Model Evaluation & Deployment")

def plot_training_history(history):
    """Plot training history"""
    import matplotlib.pyplot as plt
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], label='Train Loss', marker='o')
    axes[0, 0].plot(epochs, history['val_loss'], label='Val Loss', marker='s')
    axes[0, 0].set_title('Loss vs Epochs', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, history['train_acc'], label='Train Acc', marker='o')
    axes[0, 1].plot(epochs, history['val_acc'], label='Val Acc', marker='s')
    axes[0, 1].set_title('Accuracy vs Epochs', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Learning rate
    axes[1, 0].plot(epochs, history['lr'], marker='o', color='green')
    axes[1, 0].set_title('Learning Rate vs Epochs', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(alpha=0.3)
    
    # Summary
    axes[1, 1].axis('off')
    summary_text = f"""
    Training Summary
    
    Best Val Accuracy: {max(history['val_acc']):.2f}%
    Final Train Loss: {history['train_loss'][-1]:.4f}
    Final Val Loss: {history['val_loss'][-1]:.4f}
    Total Epochs: {len(epochs)}
    """
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('outputs/visualizations/training_history.png', dpi=150, bbox_inches='tight')
    print("Training history plot saved to: outputs/visualizations/training_history.png")
    plt.close()


if __name__ == "__main__":
    main()
