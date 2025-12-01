import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import yaml
import matplotlib.pyplot as plt
import seaborn as sns

from src.metrics import MetricsCalculator
from src.models_classification import DenseNet121Classifier

class ModelEvaluator:
    """
    Comprehensive model evaluation for classification and localization
    """
    def __init__(self, model, test_loader, device='cuda', config_path='config.yaml'):
        """
        Args:
            model: Trained PyTorch model
            test_loader: Test data loader
            device: Device to run evaluation on
            config_path: Path to config file
        """
        self.model = model
        self.test_loader = test_loader
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.metrics_calculator = MetricsCalculator(
            num_classes=2,
            class_names=['Normal', 'Pneumonia']
        )
    
    def evaluate(self, save_results=True):
        """
        Evaluate model on test set
        
        Returns:
            Dictionary containing evaluation metrics
        """
        print("\n" + "=" * 60)
        print("MODEL EVALUATION ON TEST SET")
        print("=" * 60)
        
        all_predictions = []
        all_labels = []
        all_probs = []
        all_filenames = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc='Evaluating'):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                filenames = batch['filename']
                
                # Forward pass
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                # Store results
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_filenames.extend(filenames)
        
        # Update metrics calculator
        self.metrics_calculator.update(
            preds=all_predictions,
            labels=all_labels,
            probs=all_probs
        )
        
        # Compute metrics
        metrics = self.metrics_calculator.compute()
        
        # Print metrics
        self.metrics_calculator.print_metrics(metrics)
        
        # Generate visualizations
        self.metrics_calculator.plot_confusion_matrix()
        self.metrics_calculator.plot_roc_curve()
        
        # Save results
        if save_results:
            results_df = pd.DataFrame({
                'filename': all_filenames,
                'true_label': all_labels,
                'predicted_label': all_predictions,
                'confidence_normal': [p[0] for p in all_probs],
                'confidence_pneumonia': [p[1] for p in all_probs]
            })
            results_df.to_csv('outputs/test_predictions.csv', index=False)
            print(f"\n✅ Results saved to: outputs/test_predictions.csv")
        
        return metrics
    
    def evaluate_with_tta(self, n_augmentations=5):
        """
        Evaluate with Test-Time Augmentation
        
        Args:
            n_augmentations: Number of augmented versions per image
        """
        print("\n" + "=" * 60)
        print("EVALUATION WITH TEST-TIME AUGMENTATION")
        print("=" * 60)
        
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        
        # Define TTA transforms
        tta_transforms = [
            A.Compose([
                A.HorizontalFlip(p=1.0),
                A.Normalize(mean=self.config['preprocessing']['normalize_mean'],
                          std=self.config['preprocessing']['normalize_std']),
                ToTensorV2()
            ]),
            A.Compose([
                A.Rotate(limit=10, p=1.0),
                A.Normalize(mean=self.config['preprocessing']['normalize_mean'],
                          std=self.config['preprocessing']['normalize_std']),
                ToTensorV2()
            ]),
            A.Compose([
                A.RandomBrightnessContrast(p=1.0),
                A.Normalize(mean=self.config['preprocessing']['normalize_mean'],
                          std=self.config['preprocessing']['normalize_std']),
                ToTensorV2()
            ]),
        ]
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc='TTA Evaluation'):
                images = batch['image']
                labels = batch['label'].to(self.device)
                
                # Original predictions
                orig_images = images.to(self.device)
                orig_outputs = self.model(orig_images)
                
                # TTA predictions
                tta_outputs = [orig_outputs]
                
                for transform in tta_transforms[:n_augmentations-1]:
                    aug_images = []
                    for img in images:
                        # Convert to numpy for augmentation
                        img_np = img.permute(1, 2, 0).numpy()
                        img_np = (img_np * np.array(self.config['preprocessing']['normalize_std']) + 
                                 np.array(self.config['preprocessing']['normalize_mean']))
                        img_np = (img_np * 255).astype(np.uint8)
                        
                        # Apply transform
                        augmented = transform(image=img_np)
                        aug_images.append(augmented['image'])
                    
                    aug_batch = torch.stack(aug_images).to(self.device)
                    aug_outputs = self.model(aug_batch)
                    tta_outputs.append(aug_outputs)
                
                # Average predictions
                avg_outputs = torch.mean(torch.stack(tta_outputs), dim=0)
                _, predicted = avg_outputs.max(1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate accuracy
        accuracy = (np.array(all_predictions) == np.array(all_labels)).mean() * 100
        print(f"\n✅ TTA Accuracy: {accuracy:.2f}%")
        
        return accuracy
    
    def load_model(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"✅ Model loaded from: {checkpoint_path}")
